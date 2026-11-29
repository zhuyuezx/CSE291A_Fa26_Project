"""Train-only cross-fitted output-prior capacity and single-query overhead.

The models see only workload class, input token count and output cap. The
matched median generated length across workers is the target. This checks
whether a modest nonlinear regressor is justified before routing tests.
It does not train on or read any final-test outcome.
"""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np

# The existing exp environment contains an obsolete optional pyarrow build.
# scikit-learn does not need pyarrow for these NumPy regressors.
sys.modules["pyarrow"] = None
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from fit_queue_prior import predicted_output, train_lengths
from online_experiment import write_json
from representative_tail_screen import load_all


def features(item, classes):
    return [math.log1p(item["prompt_tokens"]),
            math.log1p(item["max_tokens"]),
            *(float(item["cls"] == kind) for kind in classes)]


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def screen(old_root, new_plan, new_root, data):
    samples, folds, _, metadata = load_all(old_root, new_plan, new_root,
                                          data, 666)
    classes = sorted({metadata[key]["cls"] for key in samples})
    outcome = {key: statistics.median(row["output_tokens"]
                                      for row in workers.values())
               for key, workers in samples.items()}
    results = []
    for fold, held in enumerate(folds):
        train, test = sorted(set(samples) - held), sorted(held)
        x = np.asarray([features(metadata[k], classes) for k in train])
        xt = np.asarray([features(metadata[k], classes) for k in test])
        y = np.log1p([outcome[k] for k in train])
        actual = np.asarray([outcome[k] for k in test])
        ridge = train_lengths("ridge", {k: outcome[k] for k in train}, metadata)
        estimates = {
            "ridge": np.asarray([predicted_output(ridge, metadata[k],
                                                  metadata[k]["max_tokens"])
                                 for k in test])}
        overhead = {}
        start = time.perf_counter_ns()
        for key in test:
            predicted_output(ridge, metadata[key], metadata[key]["max_tokens"])
        overhead["ridge"] = (time.perf_counter_ns() - start) / len(test) / 1000
        models = {
            "random_forest": RandomForestRegressor(
                n_estimators=32, max_depth=5, min_samples_leaf=10,
                n_jobs=1, random_state=123),
            "hist_gradient_boosting": HistGradientBoostingRegressor(
                max_depth=3, max_iter=80, learning_rate=.05,
                min_samples_leaf=15, random_state=123),
        }
        for name, model in models.items():
            model.fit(x, y)
            start = time.perf_counter_ns()
            raw = np.asarray([model.predict(xt[i:i + 1])[0]
                              for i in range(len(test))])
            overhead[name] = (time.perf_counter_ns() - start) / len(test) / 1000
            estimates[name] = np.minimum(
                [metadata[k]["max_tokens"] for k in test],
                np.maximum(1, np.expm1(raw)))
        errors = {name: np.abs(np.log1p(pred) - np.log1p(actual))
                  for name, pred in estimates.items()}
        results.append({"fold": fold, "train_count": len(train),
                        "test_count": len(test),
                        "mean_absolute_log_error": {
                            name: float(np.mean(err)) for name, err in errors.items()},
                        "p95_absolute_log_error": {
                            name: float(p95(err)) for name, err in errors.items()},
                        "single_query_mean_us_local": overhead})
    names = ("ridge", "random_forest", "hist_gradient_boosting")
    return {
        "interpretation": "Four-fold matched train-ID cross-validation; output prediction only, not routing latency or physical final-test performance; local single-query timings exclude router and vary by hardware",
        "train_ids_total": len(samples), "folds": results,
        "four_fold_mean_absolute_log_error": {
            name: statistics.mean(row["mean_absolute_log_error"][name]
                                  for row in results) for name in names},
        "four_fold_mean_single_query_us_local": {
            name: statistics.mean(row["single_query_mean_us_local"][name]
                                  for row in results) for name in names},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    result = screen(args.old_measurements, args.new_plan, args.new_root,
                    args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(result["four_fold_mean_absolute_log_error"])
    print(result["four_fold_mean_single_query_us_local"])
