"""Train-only estimate of test replay duration and in-flight client demand.

These estimates use repeated measured train IDs and synthetic arrivals. They
are for choosing safe client timeouts/capacity, not for reporting test wins.
"""

import argparse
from collections import deque
import heapq
import math
from pathlib import Path

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from oracle_search import evaluate
from representative_tail_screen import load_all, mixed_trace
from tail_shape_policy import BASE, replay


def fifo_response(arrivals, service):
    free, events, pending = set(range(service.shape[1])), [], deque()
    response = np.empty(len(arrivals))

    def assign(index, worker, now):
        finish = now + service[index, worker]
        response[index] = finish - arrivals[index]
        free.remove(worker)
        heapq.heappush(events, (finish, worker))

    for index, now in enumerate(arrivals):
        while events and events[0][0] <= now:
            finished, worker = heapq.heappop(events)
            free.add(worker)
            if pending:
                assign(pending.popleft(), worker, finished)
        if free and not pending:
            assign(index, min(free), now)
        else:
            pending.append(index)
    while events:
        finished, worker = heapq.heappop(events)
        free.add(worker)
        if pending:
            assign(pending.popleft(), worker, finished)
    return response


def max_inflight(arrivals, response):
    completions, peak = [], 0
    for now, delay in zip(arrivals, response):
        while completions and completions[0] <= now:
            heapq.heappop(completions)
        heapq.heappush(completions, now + delay)
        peak = max(peak, len(completions))
    return peak


def stats(arrivals, response):
    return {"p95_s": float(np.partition(response, math.ceil(.95 * len(response)) - 1)[
        math.ceil(.95 * len(response)) - 1]),
            "max_response_s": float(max(response)),
            "max_inflight": max_inflight(arrivals, response),
            "makespan_s": float(max(arrivals + response))}


def analyze(old_root, new_plan, new_root, data, new_count=666):
    samples, folds, hardware, metadata = load_all(old_root, new_plan, new_root,
                                                  data, new_count)
    rows = []
    for fold_number, held in enumerate(folds):
        prior = service_prior(set(samples) - held, metadata, samples, hardware)
        trace = mixed_trace(held, metadata, 1000, 811, .18, True)
        arrivals, estimate, actual, long_output = trace_data(
            held, 811, .18, True, metadata, hardware, prior, samples, trace=trace)
        rr = evaluate([i % 3 for i in range(len(arrivals))],
                      arrivals.tolist(), actual.tolist())
        fifo = fifo_response(arrivals, actual)
        ect = replay((arrivals, estimate, actual, long_output), BASE, capture=True)
        route = ect["route_sequence"]
        ect_response = np.asarray(evaluate(route, arrivals.tolist(),
                                           actual.tolist())["response"])
        rows.append({"fold": fold_number,
                     "round_robin": stats(arrivals, np.asarray(rr["response"])),
                     "fifo": stats(arrivals, fifo),
                     "ect": stats(arrivals, ect_response)})
    return {"interpretation": "Synthetic train-only replay planning; not physical or final test",
            "measured_train_ids": len(samples), "new_train_prefix": new_count,
            "arrival_span_s": 999 / .18, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--partial-new", type=int, default=666)
    args = parser.parse_args()
    result = analyze(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.partial_new)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({name: {metric: max(row[name][metric] for row in result["rows"])
                  for metric in ("p95_s", "max_response_s", "max_inflight", "makespan_s")}
           for name in ("round_robin", "fifo", "ect")})


if __name__ == "__main__":
    main()
