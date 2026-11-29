"""Cross-fitted uncertainty-aware service estimate for long-generation jobs.

This changes only the output-length prior, not the frozen route weights. It
compares the learned scorer and ECT with identical altered service estimates.
All quantiles come from other training folds; no final test outcomes are read.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from fit_queue_prior import predicted_output
from online_experiment import write_json
from representative_tail_screen import SEEDS, RATES, load_all, mixed_trace
from tail_capability_policy import capabilities, replay


QUANTILES = (0., .5, .6, .7, .8, .9)
WORKERS = ("C1", "C2", "C3")


def class_quantiles(train_ids, samples, metadata):
    groups = defaultdict(list)
    for key in train_ids:
        groups[metadata[key]["cls"]].append(
            median(row["output_tokens"] for row in samples[key].values()))
    return {kind: {q: float(np.quantile(values, q)) for q in QUANTILES[1:]}
            for kind, values in groups.items()}


def changed_service(trace, baseline, metadata, hardware, length_model,
                    quantiles, q):
    if q == 0.:
        return baseline
    changed = baseline.copy()
    for i, request in enumerate(trace):
        item = metadata[request.workload]
        if item["max_tokens"] < 512:
            continue
        original = predicted_output(length_model, item, item["max_tokens"])
        target = min(item["max_tokens"],
                     max(original, quantiles[item["cls"]][q]))
        for j, worker in enumerate(WORKERS):
            changed[i, j] += (target - original) / hardware[worker]["decode_tps"]
    return changed


def screen(old_root, new_plan, new_root, data, crossfold_path):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data, 666)
    crossfold = json.loads(crossfold_path.read_text(encoding="utf-8"))
    if len(samples) != 1000 or crossfold["measured_train_ids"] != 1000:
        raise ValueError("Expected 1000 disjoint matched training IDs")
    rows = []
    cap = capabilities(hardware)
    ect = np.r_[1., 1., np.zeros(12)]
    for fold, held in enumerate(folds):
        train_ids = set(samples) - held
        length_model = service_prior(train_ids, metadata, samples,
                                     hardware, "ridge")
        quantiles = class_quantiles(train_ids, samples, metadata)
        model = crossfold["folds"][fold]["model"]
        weights = np.asarray(model["weights"])
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, 1000, seed, rate,
                                        bursty)
                    arrivals, estimate, actual, shape = trace_data(
                        held, seed, rate, bursty, metadata, hardware,
                        length_model, samples, trace=trace)
                    outcomes = {}
                    for q in QUANTILES:
                        service = changed_service(trace, estimate, metadata,
                                                  hardware, length_model,
                                                  quantiles, q)
                        frame = (arrivals, service, actual, shape, cap)
                        outcomes[str(q)] = {
                            "ect": replay(frame, ect, model["target_s"]),
                            "learned": replay(frame, weights,
                                              model["target_s"]),
                        }
                    rows.append({"fold": fold, "seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "outcomes": outcomes})
    summary = {}
    for q in QUANTILES:
        name = str(q)
        target = [row for row in rows if row["rate"] == .18
                  and row["pattern"] == "bursty"]
        summary[name] = {
            policy: {
                "mean_p95_s": float(np.mean([r["outcomes"][name][policy]["p95_s"]
                                              for r in rows])),
                "target_mean_p95_s": float(np.mean([
                    r["outcomes"][name][policy]["p95_s"] for r in target])),
                "p95_regressions_vs_original": sum(
                    r["outcomes"][name][policy]["p95_s"] >
                    r["outcomes"]["0.0"][policy]["p95_s"] for r in rows),
            } for policy in ("ect", "learned")}
    return {"interpretation": "Exploratory cross-fitted repeated-training-prompt replay after viewing partial physical outcomes; no final-test performance claim",
            "train_ids": len(samples), "cells": len(rows),
            "quantiles": QUANTILES, "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "crossfold", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    result = screen(args.old_measurements, args.new_plan, args.new_root,
                    args.data, args.crossfold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(result["summary"])
