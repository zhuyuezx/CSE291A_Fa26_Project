"""Screen cheap, deferred device matching on matched CPU training waves.

Admission only queues a request. An idle device chooses a bounded-window job
using learned capability opportunity costs. Each request still runs entirely
on one device. This is a development simulator, not the live router.
"""

import argparse
from collections import deque
from dataclasses import dataclass
import heapq
from pathlib import Path
import random
from statistics import median

from dispatch_screen import WORKERS, RATES, SEEDS, arrivals, load_measurements, service_tables
from fit_queue_prior import read_pool
from online_experiment import write_json
from simulate import Request, replay, summarize


WINDOW = 8
MAX_OVERTAKES = 4
SLO = 25.


@dataclass
class Pending:
    index: int
    request: Request
    overtakes: int = 0


def select(waiting, idle, predicted, now, tail_weight, reserve_weight, long_weight=0.):
    """One bounded-window pass; no model inference or future simulation."""
    window = list(waiting)[:WINDOW]
    options = window[:1] if window[0].overtakes >= MAX_OVERTAKES else window
    # Opportunity cost of occupying worker w when other waiting jobs need it.
    specialists = {}
    for worker in idle:
        specialists[worker] = []
        for job in window:
            own = predicted[worker][job.request.workload]
            other = min(predicted[w][job.request.workload] for w in WORKERS if w != worker)
            specialists[worker].append(max(0., other - own))
    best = None
    chosen = None
    for job in options:
        for worker in idle:
            response = now - job.request.arrival_s + predicted[worker][job.request.workload]
            opportunity = max((value for other, value in zip(window, specialists[worker])
                               if other is not job), default=0.)
            # All coefficients are selected on development traces, not at dispatch.
            score = (response + tail_weight * max(0., response - SLO)
                     + reserve_weight * opportunity
                     - long_weight * min(predicted[w][job.request.workload] for w in WORKERS))
            key = (score, job.index, worker)
            if best is None or key < best:
                best, chosen = key, (job, worker)
    return chosen


def run(trace, realized, predicted, tail_weight, reserve_weight, long_weight=0.):
    events = [(request.arrival_s, 1, index, "") for index, request in enumerate(trace)]
    heapq.heapify(events)
    waiting, idle, rows = deque(), list(WORKERS), {}
    while events:
        now = events[0][0]
        while events and events[0][0] == now:
            _, kind, index, worker = heapq.heappop(events)
            if kind == 0:
                idle.append(worker)
            else:
                waiting.append(Pending(index, trace[index]))
        idle.sort()
        while idle and waiting:
            job, worker = select(waiting, idle, predicted, now, tail_weight, reserve_weight, long_weight)
            for earlier in waiting:
                if earlier is job:
                    break
                earlier.overtakes += 1
                if earlier.overtakes > MAX_OVERTAKES:
                    raise AssertionError("Overtake limit exceeded")
            waiting.remove(job)
            idle.remove(worker)
            finish = now + realized[job.index][worker]
            rows[job.index] = {"arrival_s": job.request.arrival_s,
                               "e2e_s": finish - job.request.arrival_s,
                               "endpoint": worker}
            heapq.heappush(events, (finish, 0, job.index, worker))
    return summarize([rows[i] for i in range(len(trace))], SLO)


def screen(measurements, data):
    samples, folds, hardware = load_measurements(measurements)
    metadata = read_pool(data, "train")
    candidates = [(tail, reserve, long) for tail in (0., 1.)
                  for reserve in (0., 2., 5.) for long in (0., .5, 1., 2.)]
    records = []
    for fold, held in enumerate(folds):
        predicted, measured = service_tables(samples, held, metadata, hardware)
        for seed in SEEDS:
            order = sorted(held)
            random.Random(seed).shuffle(order)
            actual = [measured[key] for key in order]
            for rate in RATES:
                for bursty in (False, True):
                    trace = [Request(t, key) for t, key in zip(arrivals(len(order), rate, bursty), order)]
                    baseline = summarize(replay(trace, actual, predicted, "ect"), SLO)
                    results = {f"tail={tail:g},reserve={reserve:g},long={long:g}":
                               run(trace, actual, predicted, tail, reserve, long)
                               for tail, reserve, long in candidates}
                    records.append({"fold": fold, "seed": seed, "rate": rate,
                                    "pattern": "bursty" if bursty else "steady",
                                    "ect": baseline, "candidates": results})
    rank = {}
    for tail, reserve, long in candidates:
        name = f"tail={tail:g},reserve={reserve:g},long={long:g}"
        deltas = [100. * (row["candidates"][name]["p95_e2e_s"] /
                           row["ect"]["p95_e2e_s"] - 1) for row in records]
        rank[name] = {"median_p95_change_pct": round(median(deltas), 2),
                      "worse_cells": sum(delta > 0 for delta in deltas),
                      "median_slo_change_pct_points": round(100 * median(
                          row["candidates"][name]["deadline_fraction"] -
                          row["ect"]["deadline_fraction"] for row in records), 2)}
    return {"fold_sizes": list(map(len, folds)), "runs": records, "ranking": rank}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("measurements", "data", "out"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    args = parser.parse_args()
    result = screen(args.measurements, args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(sorted(result["ranking"].items(), key=lambda item: item[1]["median_p95_change_pct"])[:5])


if __name__ == "__main__":
    main()
