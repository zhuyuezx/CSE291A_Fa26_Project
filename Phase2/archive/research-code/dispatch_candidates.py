"""Screen bounded queue scheduling against the fixed-fleet baselines."""

import argparse
from collections import deque
from dataclasses import dataclass
import heapq
from math import ceil
from pathlib import Path
import random
from statistics import mean

from dispatch_screen import (RATES, SEEDS, WORKERS, arrivals, load_measurements,
                             median_paired_p95_changes, service_tables)
from fit_queue_prior import read_pool
from online_experiment import write_json
from simulate import Request, replay, summarize


WINDOW, OVERTAKES = 8, 4
RULES = ("shortest", "window-mean", "window-tail")


@dataclass
class Pending:
    index: int
    request: Request
    overtakes: int = 0


def select_job(window, idle, availability, service, now, rule):
    """Evaluate placements before execution using only known waiting jobs."""
    options = window[:1] if window[0].overtakes >= OVERTAKES else window
    best_score, selected = None, None
    for job in options:
        for worker in idle:
            first_finish = now + service[worker][job.request.workload]
            if rule == "shortest" or len(window) == 1:
                score = (service[worker][job.request.workload], job.index)
            else:
                projected = availability.copy()
                projected[worker] = first_finish
                response = [first_finish - job.request.arrival_s]
                for other in window:
                    if other is job:
                        continue
                    following = min(projected, key=projected.get)
                    projected[following] += service[following][other.request.workload]
                    response.append(projected[following] - other.request.arrival_s)
                loss = mean(response)
                if rule == "window-tail":
                    tail = sum(sorted(response, reverse=True)[:ceil(len(window) / 4)])
                    score = (tail, loss, job.index)
                else:
                    score = (loss, job.index)
            if best_score is None or score < best_score:
                best_score, selected = score, (job, worker)
    return selected


def scheduled_replay(trace, realized, estimates, mode):
    events = [(req.arrival_s, 1, index, "") for index, req in enumerate(trace)]
    heapq.heapify(events)
    waiting, idle, state = deque(), list(WORKERS), {}
    rows = {}
    while events:
        now = events[0][0]
        while events and events[0][0] == now:
            _, kind, index, worker = heapq.heappop(events)
            if kind == 0:
                idle.append(worker)
                del state[worker]
            else:
                waiting.append(Pending(index, trace[index]))
        idle.sort()
        while idle and waiting:
            availability = {w: now for w in WORKERS}
            for w, (started, duration) in state.items():
                availability[w] = now + max(.1 * duration, duration - (now - started))
            window = list(waiting)[:WINDOW]
            job, worker = select_job(window, idle, availability, estimates, now, mode)
            for earlier in waiting:
                if earlier is job:
                    break
                earlier.overtakes += 1
                if earlier.overtakes > OVERTAKES:
                    raise AssertionError("Overtake bound was exceeded")
            waiting.remove(job)
            idle.remove(worker)
            state[worker] = (now, estimates[worker][job.request.workload])
            finish = now + realized[job.index][worker]
            rows[job.index] = {"arrival_s": job.request.arrival_s, "e2e_s": finish - job.request.arrival_s,
                               "endpoint": worker}
            heapq.heappush(events, (finish, 0, job.index, worker))
    return [rows[i] for i in range(len(trace))]


def screen(measurements, data):
    samples, folds, hardware = load_measurements(measurements)
    metadata = read_pool(data, "train")
    results = {}
    for natural in (False, True):
        runs = []
        for fold, held in enumerate(folds):
            estimates, durations = service_tables(samples, held, metadata, hardware)
            if natural:
                durations = {q: {w: (r["prefill_ms"] + r["decode_ms"]) / 1000 + hardware[w]["health_rtt_s"]
                                 for w, r in samples[q].items()} for q in held}
            for seed in SEEDS:
                order = sorted(held)
                random.Random(seed).shuffle(order)
                actual = [durations[q] for q in order]
                for rate in RATES:
                    for bursty in (False, True):
                        trace = [Request(t, q) for t, q in zip(arrivals(len(order), rate, bursty), order)]
                        options = {m: summarize(replay(trace, actual, estimates, m), 25.)
                                   for m in ("ect", "round-robin", "fifo")}
                        options.update({m: summarize(scheduled_replay(trace, actual, estimates, m), 25.)
                                        for m in RULES})
                        runs.append({"fold": fold, "seed": seed, "rate": rate, "pattern": "bursty" if bursty else "steady",
                                     "metrics": options})
        results["natural" if natural else "equal-token"] = {
            "paired_p95_change_pct": median_paired_p95_changes(runs), "runs": runs}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = screen(args.measurements, args.data)
    write_json(args.out, result)
    for name, group in result.items():
        print(name, group["paired_p95_change_pct"])
        for rate in RATES:
            for pattern in ("steady", "bursty"):
                active = [r for r in group["runs"] if r["rate"] == rate and r["pattern"] == pattern]
                changes = median_paired_p95_changes(active)
                print(rate, pattern, {key: changes[key] for key in RULES})


if __name__ == "__main__":
    main()
