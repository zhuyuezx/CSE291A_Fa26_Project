"""Exploratory, train-only screen of cheap lexical output-length features.

The frozen physical evaluation is not used for fitting or model selection.
Prediction error and local one-query time are diagnostics, not routing p95.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np

sys.modules["pyarrow"] = None
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fit_queue_prior import predicted_output, train_lengths
from online_experiment import write_json
from output_model_capacity_screen import features
from representative_tail_screen import load_all


def message_text(item):
    return "\n".join(
        f"{message.get('role', '')}: {message.get('content', '')}"
        for message in item["messages"]
    )


def screen(old_root, new_plan, new_root, data):
    samples, folds, _, metadata = load_all(old_root, new_plan, new_root,
                                           data, 666)
    if len(samples) != 1000:
        raise ValueError("Expected exactly 1000 matched training IDs")
    pool = {}
    with (data / "pool.jsonl").open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if item["id"] in samples:
                pool[item["id"]] = item
    if set(pool) != set(samples):
        raise ValueError("Training prompts missing from the workload pool")
    classes = sorted({metadata[key]["cls"] for key in samples})
    outcome = {key: statistics.median(row["output_tokens"]
                                      for row in workers.values())
               for key, workers in samples.items()}
    candidates = (("word", 1.), ("word", 10.), ("word", 100.),
                  ("char", 1.), ("char", 10.), ("char", 100.))
    rows = []
    for fold, held in enumerate(folds):
        train, test = sorted(set(samples) - held), sorted(held)
        train_items = [pool[key] for key in train]
        test_items = [pool[key] for key in test]
        numeric_train = np.asarray([features(metadata[key], classes)
                                    for key in train], dtype=float)
        numeric_test = np.asarray([features(metadata[key], classes)
                                   for key in test], dtype=float)
        scaler = StandardScaler().fit(numeric_train)
        scaled_train = csr_matrix(scaler.transform(numeric_train))
        scaled_test = csr_matrix(scaler.transform(numeric_test))
        y = np.log1p([outcome[key] for key in train])
        actual = np.asarray([outcome[key] for key in test])
        caps = np.asarray([metadata[key]["max_tokens"] for key in test])
        baseline = train_lengths("ridge", {key: outcome[key] for key in train},
                                 metadata)
        predictions = {"frozen_feature_ridge": np.asarray([
            predicted_output(baseline, metadata[key], metadata[key]["max_tokens"])
            for key in test])}
        timings = {}
        for analyzer, alpha in candidates:
            if analyzer == "word":
                vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2), min_df=3, max_features=512,
                    sublinear_tf=True, strip_accents="unicode")
            else:
                vectorizer = TfidfVectorizer(
                    analyzer="char", ngram_range=(3, 5), min_df=4,
                    max_features=512, sublinear_tf=True)
            train_text = [message_text(item) for item in train_items]
            test_text = [message_text(item) for item in test_items]
            lexical_train = vectorizer.fit_transform(train_text)
            lexical_test = vectorizer.transform(test_text)
            x = hstack((scaled_train, lexical_train), format="csr")
            xt = hstack((scaled_test, lexical_test), format="csr")
            model = Ridge(alpha=alpha, solver="lsqr").fit(x, y)
            name = f"{analyzer}_alpha_{alpha:g}"
            predictions[name] = np.minimum(
                caps, np.maximum(1, np.expm1(model.predict(xt))))
            start = time.perf_counter_ns()
            for item, numeric in zip(test_items, numeric_test):
                one = hstack((csr_matrix(scaler.transform(numeric[None, :])),
                              vectorizer.transform([message_text(item)])),
                             format="csr")
                model.predict(one)
            timings[name] = (time.perf_counter_ns() - start) / len(test) / 1000
        errors = {name: np.abs(np.log1p(pred) - np.log1p(actual))
                  for name, pred in predictions.items()}
        by_class = defaultdict(list)
        for index, key in enumerate(test):
            by_class[metadata[key]["cls"]].append(index)
        rows.append({
            "fold": fold, "train_count": len(train), "test_count": len(test),
            "mean_absolute_log_error": {
                name: float(np.mean(err)) for name, err in errors.items()},
            "underprediction_over_2x": {
                name: int(np.sum(actual > 2 * pred))
                for name, pred in predictions.items()},
            "chat_mean_absolute_log_error": {
                name: float(np.mean(err[by_class["chat"]]))
                for name, err in errors.items()},
            "local_single_query_us": timings,
            "predictions": [
                {"id": key, "class": metadata[key]["cls"],
                 "actual_tokens": float(actual[index]),
                 "estimates": {name: float(pred[index])
                               for name, pred in predictions.items()}}
                for index, key in enumerate(test)],
        })
    names = ["frozen_feature_ridge"] + [
        f"{analyzer}_alpha_{alpha:g}" for analyzer, alpha in candidates]
    return {
        "scope": "Exploratory four-fold 1000 training-ID prediction screen; no final-test outcomes",
        "train_ids": 1000, "models": names,
        "mean_absolute_log_error": {
            name: statistics.mean(row["mean_absolute_log_error"][name]
                                  for row in rows) for name in names},
        "underprediction_over_2x_total": {
            name: sum(row["underprediction_over_2x"][name] for row in rows)
            for name in names},
        "chat_mean_absolute_log_error": {
            name: statistics.mean(row["chat_mean_absolute_log_error"][name]
                                  for row in rows) for name in names},
        "local_single_query_us": {
            name: statistics.mean(row["local_single_query_us"][name]
                                  for row in rows) for name in names[1:]},
        "folds": rows,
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
    print(json.dumps({key: result[key] for key in (
        "mean_absolute_log_error", "underprediction_over_2x_total",
        "chat_mean_absolute_log_error", "local_single_query_us")}, indent=2))
