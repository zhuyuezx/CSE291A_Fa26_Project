"""Train-only cross-fold screen of capacity shadow-price routing."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior, trace_for
from dispatch_screen import load_measurements
from dispatch_tail_search import trace_data
from fit_queue_prior import read_pool
from online_experiment import write_json
from representative_tail_screen import (SEEDS as MIXED_SEEDS, RATES as MIXED_RATES,
                                        FINAL_CLASS_QUOTAS, baseline_goodserve, load_all,
                                        mixed_trace)
from tail_distributional_lookahead import fit as fit_dynamic, replay as replay_dynamic
from tail_opportunity_policy import fit, replay, shadow_price


OLD_SEEDS = (811, 823)
OLD_RATES = (.15, .25)


def develop(old_root, data, new_plan=None, new_root=None, mode="static", new_count=666):
    if new_plan:
        samples, folds, hardware, metadata = load_all(old_root, new_plan, new_root,
                                                      data, new_count)
        seeds, rates, mixed = MIXED_SEEDS, MIXED_RATES, True
    else:
        samples, folds, hardware = load_measurements(old_root)
        metadata = read_pool(data, "train")
        seeds, rates, mixed = OLD_SEEDS, OLD_RATES, False
    outer = []
    for held_index, held in enumerate(folds):
        training = []
        prices = []
        by_class = {kind: [] for kind in FINAL_CLASS_QUOTAS}
        for inner_index, inner in enumerate(folds):
            if inner_index == held_index:
                continue
            prior = service_prior(set(samples) - held - inner, metadata, samples, hardware)
            for seed in seeds:
                for rate in rates:
                    for bursty in (False, True):
                        trace = (mixed_trace(inner, metadata, 300, seed, rate, bursty)
                                 if mixed else trace_for(inner, seed, rate, bursty))
                        frame = trace_data(inner, seed, rate, bursty, metadata,
                                           hardware, prior, samples, trace=trace)
                        training.append((frame, rate))
                        if seed == seeds[0] and rate == rates[0] and not bursty:
                            for request, prediction in zip(trace, frame[1]):
                                by_class[metadata[request.workload]["cls"]].append(prediction)
                        if seed == seeds[0] and rate == rates[0] and not bursty:
                            prices.append(frame[1])
        if mode == "static":
            price = shadow_price(np.vstack(prices))
            policy = fit(training, price)
        elif mode == "dynamic":
            class_service = np.asarray([np.median(by_class[kind], axis=0)
                                        for kind in FINAL_CLASS_QUOTAS])
            class_probs = np.asarray(list(FINAL_CLASS_QUOTAS.values()), dtype=float) / 1000
            policy = fit_dynamic(training, class_service, class_probs)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        prior = service_prior(set(samples) - held, metadata, samples, hardware)
        runs = []
        for seed in seeds:
            for rate in rates:
                for bursty in (False, True):
                    trace = (mixed_trace(held, metadata, 400, seed, rate, bursty)
                             if mixed else trace_for(held, seed, rate, bursty))
                    frame = trace_data(held, seed, rate, bursty, metadata,
                                       hardware, prior, samples, trace=trace)
                    compare = (replay(frame, price, policy["beta"],
                                      policy["tail_weight"], rate, True)
                               if mode == "static" else
                               replay_dynamic(frame, class_service, class_probs,
                                              policy["beta"], policy["tail_weight"], rate, True))
                    runs.append({"seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "ect": replay(frame, np.zeros(3), rate=rate),
                                 "goodserve": baseline_goodserve(trace, frame, hardware),
                                 "candidate": compare})
        outer.append({"fold": held_index, "policy": policy, "heldout": runs})
        print(f"fold {held_index}: beta={policy['beta']} tail={policy['tail_weight']}", flush=True)
    changes = {name: [100 * (row["candidate"]["p95_s"] / row[name]["p95_s"] - 1)
                      for fold in outer for row in fold["heldout"]]
               for name in ("ect", "goodserve")}
    return {"interpretation": "Train-ID-only cross-fold simulated routing; not physical final evidence",
            "mode": mode,
            "measured_ids": len(samples), "fold_sizes": list(map(len, folds)),
            "median_p95_change_pct": {name: median(values) for name, values in changes.items()},
            "regression_cells": {name: sum(v > 0 for v in values) for name, values in changes.items()},
            "folds": outer}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--new-plan", type=Path)
    parser.add_argument("--new-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("static", "dynamic"), default="static")
    parser.add_argument("--partial-new", type=int, default=666)
    args = parser.parse_args()
    if bool(args.new_plan) != bool(args.new_root):
        parser.error("--new-plan and --new-root must be supplied together")
    result = develop(args.measurements, args.data, args.new_plan, args.new_root,
                     args.mode, args.partial_new)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({key: result[key] for key in ("median_p95_change_pct", "regression_cells")})
