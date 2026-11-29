"""Optimistic, train-only 1000-request routing headroom on matched CPUs.

The no-queue minimum is a lower bound *inside this measured replay* because
no whole-request route can finish faster than its own selected service time.
The myopic oracle sees each request's three counterfactual service times at
arrival; it is an infeasible information advantage for a deployed router and
is not a global optimum. Neither uses final-test request outcomes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import load_all, mixed_trace
from tail_capability_policy import capabilities, replay
from tail_externality_critic import _summary


def myopic_clairvoyant(arrivals, actual):
    free = np.zeros(actual.shape[1])
    response = np.empty(len(arrivals))
    for i, now in enumerate(arrivals):
        completion = np.maximum(free, now) + actual[i]
        worker = int(np.argmin(completion))
        free[worker] = completion[worker]
        response[i] = completion[worker] - now
    return _summary(response)


def estimate(old_root, new_plan, new_root, data, crossfold_path):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data, 666)
    crossfold = json.loads(crossfold_path.read_text(encoding="utf-8"))
    if len(samples) != 1000 or crossfold["measured_train_ids"] != 1000:
        raise ValueError("Expected 1000 matched, training-only IDs")
    rows = []
    cap = capabilities(hardware)
    for fold_index, held in enumerate(folds):
        prior = service_prior(set(samples) - held, metadata, samples,
                              hardware, "ridge")
        model = crossfold["folds"][fold_index]["model"]
        for seed in (811, 823):
            trace = mixed_trace(held, metadata, 1000, seed, .18, True)
            arrivals, estimates, actual, long_output = trace_data(
                held, seed, .18, True, metadata, hardware, prior, samples,
                trace=trace)
            case = (arrivals, estimates, actual, long_output, cap)
            zero = np.zeros(len(arrivals))
            floor = _summary(np.min(actual, axis=1) + zero)
            clairvoyant = myopic_clairvoyant(arrivals, actual)
            ect = replay(case, np.r_[1., 1., np.zeros(12)], model["target_s"])
            learned = replay(case, np.asarray(model["weights"]),
                             model["target_s"])
            rows.append({"fold": fold_index, "seed": seed,
                         "no_queue_min_service": floor,
                         "myopic_clairvoyant": clairvoyant,
                         "ect": ect, "fixed_prior": learned})
    return {
        "interpretation": "Training-only cross-fitted repeated-prompt replay; no-queue floor is optimistic and conditional on matched measured services; myopic clairvoyant sees otherwise unavailable per-request worker outcomes and is not a global optimum",
        "request_count": 1000, "rate": .18, "pattern": "bursty",
        "cells": len(rows),
        "mean_p95_s": {label: float(np.mean([row[label]["p95_s"]
                                             for row in rows]))
                       for label in ("no_queue_min_service",
                                     "myopic_clairvoyant", "ect",
                                     "fixed_prior")},
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "crossfold", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    result = estimate(args.old_measurements, args.new_plan, args.new_root,
                      args.data, args.crossfold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(result["mean_p95_s"])
