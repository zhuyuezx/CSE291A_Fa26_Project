"""Probe a training-fitted policy on the now-exploratory 400-request trace.

This deliberately consumes old test outcomes for *development diagnosis*.
The old 400 IDs must never again be reported as an untouched final test.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dispatch_policy_learning import predicted, service_prior
from dispatch_screen import WORKERS, load_measurements
from dispatch_tail_search import (RATES, SEEDS, fit, replay, trace_data)
from fit_queue_prior import read_pool
from online_experiment import write_json
from oracle_search import evaluate


def analyze(measurements, train_data, expanded_data, root, headroom, candidates):
    samples, _, hardware = load_measurements(measurements)
    train_metadata = read_pool(train_data, "train")
    prior = service_prior(set(samples), train_metadata, samples, hardware)
    # This uses the same 334 matched training IDs to fit, with varied complete
    # trajectories. No old test label is passed to the fitter.
    traces = [trace_data(set(samples), seed, rate, bursty, train_metadata,
                         hardware, prior, samples)
              for seed in SEEDS for rate in RATES for bursty in (False, True)]
    theta, loss, tail_target, history = fit(traces, np.random.default_rng(2411),
                                            candidates, "full")
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    metadata = read_pool(expanded_data, "test")
    arrivals = np.asarray([row["arrival_s"] for row in plan["requests"]])
    estimates = np.asarray([[predicted(metadata, hardware, prior, row["id"])[w]
                             for w in WORKERS] for row in plan["requests"]])
    actual = np.asarray([[headroom["diagnostic_service_matrix_s"][str(i)][w]
                          for w in WORKERS] for i in range(len(arrivals))])
    long_output = np.asarray([row["max_tokens"] >= 512 for row in plan["requests"]])
    data = arrivals, estimates, actual, long_output
    baseline = replay(data, np.asarray((1., 0., 0., 0., 0., 0.)), True)
    learned = replay(data, theta, True, tail_target)
    goodserve = json.loads((root / "results" / "goodserve-dispatch" / "result.json").read_text(
        encoding="utf-8"))
    rows = json.loads((root / "results" / "goodserve-dispatch" / goodserve["attempt"] /
                       "requests.json").read_text(encoding="utf-8"))["requests"]
    goodserve_routes = [WORKERS.index(row["endpoint"]) for row in rows]
    physical_goodserve_assignment = evaluate(goodserve_routes, arrivals, actual)
    return {"interpretation": "Development-only old-trace modeled replay; future final test must be disjoint",
            "training_request_ids": len(samples), "training_trace_count": len(traces),
            "theta": theta.tolist(), "training_loss": loss,
            "tail_target_s": tail_target, "history": history,
            "baseline": baseline, "learned": learned,
            "goodserve_assignment": {key: float(physical_goodserve_assignment[key])
                                     for key in ("p95_s", "mean_s", "slo_misses")},
            "model_service_is_imputed_for_84_requests": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("measurements", "train-data", "expanded-data", "root", "headroom", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=120)
    args = parser.parse_args()
    headroom = json.loads(args.headroom.read_text(encoding="utf-8"))
    result = analyze(args.measurements, args.train_data, args.expanded_data,
                     args.root, headroom, args.candidates)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({"baseline_p95_s": result["baseline"]["p95_s"],
           "learned_p95_s": result["learned"]["p95_s"],
           "goodserve_p95_s": result["goodserve_assignment"]["p95_s"]})


if __name__ == "__main__":
    main()
