"""Check a fixed train-only policy screen at the final 1000-request horizon."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import (RATES, SEEDS, baseline_goodserve,
                                        load_all, mixed_trace)
from tail_shape_policy import BASE, replay


def screen(old_root, new_plan, new_root, data, candidate_path, new_count):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data, new_count)
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if (candidate["measured_train_ids"] != len(samples)
            or candidate["new_train_prefix"] != new_count
            or not candidate["monotone_backlog"]
            or candidate.get("capability_features", False)):
        raise ValueError("The candidate does not match the measured training pool")
    runs = []
    output_mode = candidate.get("output_prior_selection", "class-median")
    for fold, held in enumerate(folds):
        model = candidate["folds"][fold]["model"]
        prior = service_prior(set(samples) - held, metadata, samples,
                              hardware, output_mode)
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, 1000, seed, rate, bursty)
                    frame = trace_data(held, seed, rate, bursty,
                                       metadata, hardware, prior, samples,
                                       trace=trace)
                    runs.append({"fold": fold, "seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "ect": replay(frame, BASE),
                                 "goodserve": baseline_goodserve(trace, frame,
                                                                  hardware),
                                 "candidate": replay(frame,
                                                     np.asarray(model["weights"]),
                                                     model["target_s"])})
    changes = {key: [100 * (r["candidate"]["p95_s"] / r[key]["p95_s"] - 1)
                     for r in runs] for key in ("ect", "goodserve")}
    target = [r for r in runs if r["rate"] == .18 and r["pattern"] == "bursty"]
    return {"interpretation": "Train-ID-only 1000-request simulation with repeated measured prompts, frozen fold policies; no final test outcomes",
            "measured_train_ids": len(samples), "new_train_prefix": new_count,
            "output_prior_selection": output_mode,
            "request_count": 1000,
            "median_p95_change_pct": {key: median(values)
                                      for key, values in changes.items()},
            "p95_regression_cells": {key: sum(value > 0 for value in changes[key])
                                     for key in changes},
            "target_bursty_mean_p95_s": {key: mean(r[key]["p95_s"] for r in target)
                                          for key in ("ect", "goodserve", "candidate")},
            "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "candidate-models", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--partial-new", type=int, required=True)
    args = parser.parse_args()
    result = screen(args.old_measurements, args.new_plan, args.new_root,
                    args.data, args.candidate_models, args.partial_new)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({key: result[key] for key in ("median_p95_change_pct",
                                     "p95_regression_cells",
                                     "target_bursty_mean_p95_s")})


if __name__ == "__main__":
    main()
