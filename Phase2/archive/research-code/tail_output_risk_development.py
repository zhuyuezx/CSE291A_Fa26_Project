"""Train-only screen of a long-output capacity shadow cost.

The policy starts from each cross-fitted 14-coefficient direct score. A
class-conditional output-length 90th percentile supplies a possible excess
decode duration. Pricing that excess on high-prefill CPUs can avoid blocking
later short requests. No final-test outcomes enter this screen.
"""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from fit_queue_prior import predicted_output
from online_experiment import write_json
from representative_tail_screen import load_all, mixed_trace
from tail_capability_policy import capabilities, features
from tail_externality_critic import _summary, _visible


GAMMAS = (0., .03, .06, .1, .15, .25, .4)
WORKERS = ("C1", "C2", "C3")


def output_risk(training_ids, metadata, samples, length_model):
    by_class = {}
    for key in training_ids:
        item = metadata[key]
        predicted = predicted_output(length_model, item, item["max_tokens"])
        observed = median(row["output_tokens"] for row in samples[key].values())
        by_class.setdefault(item["cls"], []).append(observed / max(1., predicted))
    return {kind: float(np.quantile(values, .9)) for kind, values in by_class.items()}


def risk_matrix(trace, metadata, hardware, length_model, class_ratio):
    prefill_max = max(hardware[w]["prefill_tps"] for w in WORKERS)
    matrix = np.empty((len(trace), len(WORKERS)))
    for i, request in enumerate(trace):
        item = metadata[request.workload]
        predicted = predicted_output(length_model, item, item["max_tokens"])
        high = min(item["max_tokens"], predicted * class_ratio[item["cls"]])
        extra = max(0., high - predicted) if item["max_tokens"] >= 512 else 0.
        for j, worker in enumerate(WORKERS):
            h = hardware[worker]
            matrix[i, j] = (extra / h["decode_tps"] *
                            h["prefill_tps"] / prefill_max)
    return matrix


def replay(frame, shadow, weights, target, gamma):
    arrivals, estimate, actual, long_output, capability = frame
    queues = [[], [], []]
    available = np.zeros(3)
    responses = np.empty(len(arrivals))
    routes = np.zeros(3, dtype=int)
    for i, now in enumerate(arrivals):
        waits = _visible(queues, now)
        scores = features(estimate[i], waits, long_output[i], target,
                          capability) @ weights + gamma * shadow[i]
        worker = int(np.argmin(scores))
        start = max(now, available[worker])
        finish = start + actual[i, worker]
        available[worker] = finish
        queues[worker].append((start, finish, estimate[i, worker]))
        responses[i] = finish - now
        routes[worker] += 1
    return {**_summary(responses), "routes": routes.tolist()}


def develop(old_root, new_plan, new_root, data, crossfold_path):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data, 666)
    crossfold = json.loads(crossfold_path.read_text(encoding="utf-8"))
    if (len(samples) != 1000 or crossfold["measured_train_ids"] != len(samples)
            or len(crossfold["folds"]) != len(folds)):
        raise ValueError("Cross-fitted model and matched training IDs disagree")
    caps = capabilities(hardware)
    rows = []
    for fold_index, held in enumerate(folds):
        train_ids = set(samples) - held
        length_model = service_prior(train_ids, metadata, samples,
                                     hardware, "ridge")
        ratios = output_risk(train_ids, metadata, samples, length_model)
        model = crossfold["folds"][fold_index]["model"]
        weights = np.asarray(model["weights"])
        for seed in (811, 823):
            for rate in (.14, .18, .23):
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, 1000, seed, rate, bursty)
                    frame = trace_data(held, seed, rate, bursty, metadata,
                                       hardware, length_model, samples, trace=trace)
                    frame = (*frame, caps)
                    shadow = risk_matrix(trace, metadata, hardware, length_model,
                                         ratios)
                    outcomes = {str(gamma): replay(frame, shadow, weights,
                                                   model["target_s"], gamma)
                                for gamma in GAMMAS}
                    rows.append({"fold": fold_index, "seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "outcomes": outcomes})
        print(f"fold {fold_index} complete", flush=True)
    summary = {}
    for gamma in GAMMAS:
        values = [row["outcomes"][str(gamma)] for row in rows]
        zero = [row["outcomes"]["0.0"] for row in rows]
        summary[str(gamma)] = {
            "mean_p95_s": float(np.mean([r["p95_s"] for r in values])),
            "median_change_vs_zero_pct": float(np.median([
                100 * (a["p95_s"] / b["p95_s"] - 1)
                for a, b in zip(values, zero)])),
            "regression_cells": sum(a["p95_s"] > b["p95_s"]
                                    for a, b in zip(values, zero)),
            "target_bursty_mean_p95_s": float(np.mean([
                row["outcomes"][str(gamma)]["p95_s"] for row in rows
                if row["rate"] == .18 and row["pattern"] == "bursty"])),
        }
    return {"interpretation": "Exploratory train-ID-only cross-fitted repeated-prompt screen; feature idea arose after a partial final-test diagnostic, so another untouched physical test would be required for confirmation",
            "measured_train_ids": len(samples), "cells": len(rows),
            "gammas": GAMMAS, "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "crossfold", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    result = develop(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.crossfold)
    write_json(args.out, result)
    print(result["summary"])
