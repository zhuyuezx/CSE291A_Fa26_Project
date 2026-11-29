"""Cross-fold screen of a direct full-trace learned CPU policy."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import (SEEDS, RATES, baseline_goodserve,
                                        load_all, mixed_trace)
import tail_capability_policy
from tail_shape_policy import BASE, fit, replay


def develop(old_root, new_plan, new_root, data, new_count=666, candidates=120,
            stable=False, capability=False, output_mode="class-median",
            train_requests=300, eval_requests=400, service_monotone=False):
    if output_mode not in ("class-median", "ridge"):
        raise ValueError("Unsupported output prior mode")
    if train_requests < 100 or eval_requests < 100:
        raise ValueError("Trace horizons must be at least 100 requests")
    if capability and service_monotone:
        raise ValueError("The capability policy does not implement service monotonicity")
    samples, folds, hardware, metadata = load_all(old_root, new_plan, new_root,
                                                  data, new_count)
    policy_replay = tail_capability_policy.replay if capability else replay
    policy_fit = tail_capability_policy.fit if capability else fit
    policy_base = tail_capability_policy.BASE if capability else BASE
    device_caps = tail_capability_policy.capabilities(hardware) if capability else None
    outer = []
    for held_index, held in enumerate(folds):
        training, references = [], []
        for inner_index, inner in enumerate(folds):
            if inner_index == held_index:
                continue
            prior = service_prior(set(samples) - held - inner,
                                  metadata, samples, hardware, output_mode)
            for seed in SEEDS:
                for rate in RATES:
                    for bursty in (False, True):
                        trace = mixed_trace(inner, metadata, train_requests, seed, rate, bursty)
                        frame = trace_data(inner, seed, rate, bursty, metadata,
                                           hardware, prior, samples, trace=trace)
                        policy_frame = (*frame, device_caps) if capability else frame
                        ect = policy_replay(policy_frame, policy_base)
                        goodserve = baseline_goodserve(trace, frame, hardware)
                        training.append(policy_frame)
                        references.append(min((ect, goodserve),
                                              key=lambda row: row["p95_s"]))
        model = policy_fit(training, references,
                           np.random.default_rng(2601125 + held_index), candidates, stable,
                           **({"service_monotone": service_monotone}
                              if not capability else {}))
        prior = service_prior(set(samples) - held, metadata, samples, hardware,
                              output_mode)
        runs = []
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, eval_requests, seed, rate, bursty)
                    frame = trace_data(held, seed, rate, bursty, metadata,
                                       hardware, prior, samples, trace=trace)
                    policy_frame = (*frame, device_caps) if capability else frame
                    runs.append({"seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "ect": policy_replay(policy_frame, policy_base),
                                 "goodserve": baseline_goodserve(trace, frame, hardware),
                                 "candidate": policy_replay(policy_frame,
                                                              np.asarray(model["weights"]),
                                                              model["target_s"], capture=True)})
        outer.append({"fold": held_index, "model": model, "runs": runs})
        print(f"fold {held_index} loss={model['train_loss']:.4f}", flush=True)
    changes = {name: [100 * (row["candidate"]["p95_s"] / row[name]["p95_s"] - 1)
                      for fold in outer for row in fold["runs"]]
               for name in ("ect", "goodserve")}
    return {"interpretation": "Train-ID-only simulated cross-fold development; repeated prompts; no physical final test",
            "measured_train_ids": len(samples), "new_train_prefix": new_count,
            "candidate_count": candidates, "monotone_backlog": stable,
            "training_trace_requests": train_requests,
            "evaluation_trace_requests": eval_requests,
            "monotone_service": service_monotone,
            "capability_features": capability, "output_prior_selection": output_mode,
            "median_p95_change_pct": {key: median(values) for key, values in changes.items()},
            "p95_regression_cells": {key: sum(value > 0 for value in values)
                                     for key, values in changes.items()},
            "folds": outer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--partial-new", type=int, default=666)
    parser.add_argument("--candidates", type=int, default=120)
    parser.add_argument("--train-requests", type=int, default=300)
    parser.add_argument("--eval-requests", type=int, default=400)
    parser.add_argument("--stable", action="store_true",
                        help="Require a monotone queue score with positive quadratic load penalty")
    parser.add_argument("--service-monotone", action="store_true",
                        help="Also prevent a slower worker from improving its score")
    parser.add_argument("--capability", action="store_true",
                        help="Add hardware-specialization opportunity features")
    parser.add_argument("--output-mode", choices=("class-median", "ridge"),
                        default="class-median")
    args = parser.parse_args()
    result = develop(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.partial_new, args.candidates,
                     args.stable, args.capability, args.output_mode,
                     args.train_requests, args.eval_requests,
                     args.service_monotone)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({key: result[key] for key in ("median_p95_change_pct", "p95_regression_cells")})


if __name__ == "__main__":
    main()
