"""Train-only replay of the exploratory lexical output-length prior.

Uses cross-fitted predictions and frozen cross-fold route weights. This is a
repeated-prompt simulation, not a new physical or independent-test result.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from fit_queue_prior import predicted_output
from online_experiment import write_json
from representative_tail_screen import SEEDS, RATES, load_all, mixed_trace
from tail_capability_policy import capabilities, replay


WORKERS = ("C1", "C2", "C3")
PREDICTOR = "word_alpha_10"


def screen(old_root, new_plan, new_root, data, crossfold_path, text_screen_path):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data, 666)
    crossfold = json.loads(crossfold_path.read_text(encoding="utf-8"))
    text_screen = json.loads(text_screen_path.read_text(encoding="utf-8"))
    if (len(samples) != 1000 or len(crossfold["folds"]) != len(folds)
            or len(text_screen["folds"]) != len(folds)):
        raise ValueError("Mismatched 1000-ID training folds")
    capability = capabilities(hardware)
    rows = []
    for fold, held in enumerate(folds):
        train_ids = set(samples) - held
        prior = service_prior(train_ids, metadata, samples, hardware, "ridge")
        model = crossfold["folds"][fold]["model"]
        estimates = {row["id"]: row for row in
                     text_screen["folds"][fold]["predictions"]}
        if set(estimates) != held:
            raise ValueError("Text prior predictions overlap or miss held IDs")
        for key in held:
            baseline = predicted_output(prior, metadata[key],
                                        metadata[key]["max_tokens"])
            if not np.isclose(baseline,
                              estimates[key]["estimates"]["frozen_feature_ridge"],
                              rtol=1e-7, atol=1e-7):
                raise ValueError(f"Baseline output prior differs for {key}")
        weights = np.asarray(model["weights"])
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, 1000, seed, rate,
                                        bursty)
                    arrivals, service, actual, shape = trace_data(
                        held, seed, rate, bursty, metadata, hardware,
                        prior, samples, trace=trace)
                    changed = service.copy()
                    for index, request in enumerate(trace):
                        key = request.workload
                        item = estimates[key]["estimates"]
                        delta = item[PREDICTOR] - item["frozen_feature_ridge"]
                        for worker_index, worker in enumerate(WORKERS):
                            changed[index, worker_index] += (
                                delta / hardware[worker]["decode_tps"])
                    results = {}
                    for name, input_service in (("original", service),
                                                ("lexical", changed)):
                        results[name] = replay(
                            (arrivals, input_service, actual, shape, capability),
                            weights, model["target_s"])
                    rows.append({"fold": fold, "seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "results": results})
    target = [row for row in rows if row["rate"] == .18
              and row["pattern"] == "bursty"]

    def aggregate(cells):
        return {name: {
            "mean_p95_s": float(np.mean([row["results"][name]["p95_s"]
                                           for row in cells])),
            "mean_p99_s": float(np.mean([row["results"][name]["p99_s"]
                                           for row in cells])),
            "mean_slo_fraction": float(np.mean([
                row["results"][name]["slo_fraction"] for row in cells])),
        } for name in ("original", "lexical")}

    return {
        "scope": "Exploratory train-only repeated-prompt replay; physical test outcomes excluded",
        "predictor": PREDICTOR, "cells": len(rows),
        "all_cells": aggregate(rows), "target_cells": aggregate(target),
        "p95_regression_cells": sum(
            row["results"]["lexical"]["p95_s"] >
            row["results"]["original"]["p95_s"] for row in rows),
        "target_p95_regression_cells": sum(
            row["results"]["lexical"]["p95_s"] >
            row["results"]["original"]["p95_s"] for row in target),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "crossfold", "text-screen", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    result = screen(args.old_measurements, args.new_plan, args.new_root,
                    args.data, args.crossfold, args.text_screen)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({key: result[key] for key in (
        "cells", "all_cells", "target_cells", "p95_regression_cells",
        "target_p95_regression_cells")})
