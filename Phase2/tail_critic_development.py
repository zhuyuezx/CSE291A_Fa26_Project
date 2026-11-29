"""Cross-fold diagnostic of the tail-externality critic on measured train IDs."""

import argparse
from pathlib import Path
from statistics import median

from dispatch_policy_learning import service_prior
from dispatch_screen import load_measurements
from dispatch_tail_search import trace_data
from fit_queue_prior import read_pool
from online_experiment import write_json
from representative_tail_screen import (SEEDS as MIXED_SEEDS, RATES as MIXED_RATES,
                                        baseline_goodserve, load_all, mixed_trace)
from tail_externality_critic import screen


SEEDS = (811, 823)
RATES = (.15, .25)


def develop(measurements, data):
    samples, folds, hardware = load_measurements(measurements)
    metadata = read_pool(data, "train")
    outer = []
    for held_index, held in enumerate(folds):
        training = []
        for inner_index, inner in enumerate(folds):
            if held_index == inner_index:
                continue
            prior = service_prior(set(samples) - held - inner, metadata, samples, hardware)
            for seed in SEEDS:
                for rate in RATES:
                    for bursty in (False, True):
                        training.append(trace_data(inner, seed, rate, bursty,
                                                   metadata, hardware, prior, samples))
        prior = service_prior(set(samples) - held, metadata, samples, hardware)
        validation = [trace_data(held, seed, rate, bursty, metadata, hardware, prior, samples)
                      for seed in SEEDS for rate in RATES for bursty in (False, True)]
        policy, runs = screen(training, validation)
        outer.append({"fold": held_index, "policy": policy, "heldout": runs})
        print(f"fold {held_index}: alpha={policy['alpha']} states={policy['states']}", flush=True)
    changes = [100 * (run["critic"]["p95_s"] / run["baseline"]["p95_s"] - 1)
               for fold in outer for run in fold["heldout"]]
    return {"interpretation": "Exploratory measured train-only four-fold simulation, not a physical or final result",
            "fold_sizes": list(map(len, folds)),
            "median_p95_change_pct": median(changes),
            "p95_regression_cells": sum(value > 0 for value in changes),
            "folds": outer}


def develop_mixed(measurements, new_plan, new_root, data, new_count=666):
    samples, folds, hardware, metadata = load_all(measurements, new_plan, new_root,
                                                   data, new_count)
    outer = []
    for held_index, held in enumerate(folds):
        training = []
        for inner_index, inner in enumerate(folds):
            if held_index == inner_index:
                continue
            prior = service_prior(set(samples) - held - inner, metadata, samples, hardware)
            for seed in MIXED_SEEDS:
                for rate in MIXED_RATES:
                    for bursty in (False, True):
                        trace = mixed_trace(inner, metadata, 300, seed, rate, bursty)
                        training.append(trace_data(inner, seed, rate, bursty,
                                                   metadata, hardware, prior, samples,
                                                   trace=trace))
        prior = service_prior(set(samples) - held, metadata, samples, hardware)
        validation = []
        for seed in MIXED_SEEDS:
            for rate in MIXED_RATES:
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, 400, seed, rate, bursty)
                    frame = trace_data(held, seed, rate, bursty, metadata, hardware,
                                       prior, samples, trace=trace)
                    validation.append((trace, frame))
        policy, runs = screen(training, [frame for _, frame in validation])
        for (trace, frame), row in zip(validation, runs):
            row["goodserve"] = baseline_goodserve(trace, frame, hardware)
        outer.append({"fold": held_index, "policy": policy, "heldout": runs})
        print(f"fold {held_index}: alpha={policy['alpha']} states={policy['states']}", flush=True)
    changes = {name: [100 * (run["critic"]["p95_s"] / run[name]["p95_s"] - 1)
                      for fold in outer for run in fold["heldout"]]
               for name in ("baseline", "goodserve")}
    return {"interpretation": "Representative 1000 measured-train-ID, cross-fold simulated traffic; never final physical data",
            "fold_sizes": list(map(len, folds)),
            "median_p95_change_pct": {name: median(values) for name, values in changes.items()},
            "p95_regression_cells": {name: sum(value > 0 for value in values)
                                     for name, values in changes.items()},
            "folds": outer}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--new-plan", type=Path)
    parser.add_argument("--new-root", type=Path)
    parser.add_argument("--partial-new", type=int, default=666)
    args = parser.parse_args()
    if bool(args.new_plan) != bool(args.new_root):
        parser.error("--new-plan and --new-root must be supplied together")
    result = (develop_mixed(args.measurements, args.new_plan, args.new_root,
                            args.data, args.partial_new)
              if args.new_plan else develop(args.measurements, args.data))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({"median_p95_change_pct": result["median_p95_change_pct"],
           "p95_regression_cells": result["p95_regression_cells"]})
