"""Training-only p95 headroom diagnostic on representative mixed traces.

The feasible schedule knows every future arrival and measured service time.
It is an unattainable online comparator, not a deployable routing baseline.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import replay, trace_data
from online_experiment import write_json
from oracle_search import WORKERS, evaluate, run
from representative_tail_screen import load_all, mixed_trace


BASELINE = np.asarray((1., 0., 0., 0., 0., 0.))


def analyze(old_root, new_plan, new_root, data, new_count=666,
            iterations=4000):
    samples, folds, hardware, metadata = load_all(
        old_root, new_plan, new_root, data, new_count)
    result = []
    for fold_number, held in enumerate(folds):
        prior = service_prior(set(samples) - held, metadata, samples, hardware)
        trace = mixed_trace(held, metadata, 400, 811, .18, True)
        frame = trace_data(held, 811, .18, True, metadata,
                           hardware, prior, samples, trace=trace)
        arrivals, _, actual, _ = frame
        simulated = replay(frame, BASELINE, capture=True)
        route = [WORKERS.index(name) for name in simulated["route_sequence"]]
        baseline = evaluate(route, arrivals.tolist(), actual.tolist())
        if abs(baseline["p95_s"] - simulated["p95_s"]) > 1e-6:
            raise AssertionError("Independent replay disagrees with ECT simulation")
        schedule = {"requests": [{"arrival_s": float(t)} for t in arrivals]}
        found, _ = run(schedule, actual.tolist(), [route], baseline,
                       iterations, True)
        guarded, _ = run(schedule, actual.tolist(), [route], baseline,
                         iterations, True, tail_guard=True)
        floor = float(np.partition(np.min(actual, axis=1),
                                   math.ceil(.95 * len(actual)) - 1)[
                                       math.ceil(.95 * len(actual)) - 1])
        result.append({"fold": fold_number, "no_queue_lower_bound_s": floor,
                       "ect": {key: baseline[key] for key in
                               ("p95_s", "p99_s", "mean_s", "slo_misses",
                                "top_20_mean_s")},
                       "hindsight_mean_slo_guard_p95_s": found["p95_s"],
                       "hindsight_all_tail_guard_p95_s": guarded["p95_s"]})
    return {"interpretation": "Conditional on measured train IDs, repeated synthetic arrivals and normalized service; hindsight searches are best found, not exact optimum",
            "measured_train_ids": len(samples), "new_train_prefix": new_count,
            "arrival_rate": .18, "arrival_pattern": "bursty",
            "requests_per_trace": 400, "iterations_per_fold": iterations,
            "folds": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--partial-new", type=int, default=666)
    parser.add_argument("--iterations", type=int, default=4000)
    args = parser.parse_args()
    report = analyze(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.partial_new, args.iterations)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print({"ect_p95_s": [r["ect"]["p95_s"] for r in report["folds"]],
           "hindsight_p95_s": [r["hindsight_mean_slo_guard_p95_s"]
                                 for r in report["folds"]]})


if __name__ == "__main__":
    main()
