"""Factor the training budget, queue features, and model capacity."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter_ns

import numpy as np

from fit_queue_prior import demands_for, predicted_output, read_pool, train_lengths
from online_experiment import write_json
from queue_aware_prior import FEATURES, read, recover_features, valid_signal_depth
from shared_cpu_prior import NORMALIZED_FEATURES, fit


BUDGETS = {288: (2, 4, 2), 576: (4, 8, 4), 1002: (7, 14, 7)}
PHASES = ("idle", "medium", "deep")
MODELS = ("bayes-288", "bayes-576", "bayes-1002", "legacy-1002", "boosted-1002")


def wave_budgets(phases):
    return {size: {qid for phase, count in zip(PHASES, counts)
                   for wave in phases[phase][:count] for qid in wave}
            for size, counts in BUDGETS.items()}


def legacy_features(sample, demands, hardware):
    state = sample["state"]
    active = state["active"]
    jobs = [demands[q] for q in state["waiting"]]
    if active:
        jobs.append(demands[active["workload"]])
    incoming = demands[sample["workload"]]
    prefill, decode = hardware["prefill_tps"], hardware["decode_tps"]
    return (1., incoming.inputs / prefill, incoming.output / decode, float(len(jobs)),
            sum(x.inputs for x in jobs) / prefill, sum(x.output for x in jobs) / decode,
            active["elapsed"] if active else 0., float(active is not None))


@dataclass(frozen=True)
class ScalarPredictor:
    version: int
    coefficients: dict
    residual: dict | None = None

    def predict(self, worker, features):
        score = sum(coef * value for coef, value in zip(self.coefficients[worker], features))
        if self.residual is not None:
            tree_features = np.asarray(features, dtype=np.float32).tolist()
            correction = self.residual["intercept"]
            for tree in self.residual["trees"]:
                node = 0
                while tree[node][0] != -1:
                    left, right, feature, threshold, _ = tree[node]
                    node = left if tree_features[feature] <= threshold else right
                correction += tree[node][4]
            score += correction
        return max(.001, score)


def residual_tree(samples, baseline):
    from sklearn.ensemble import GradientBoostingRegressor

    keys = [(worker, row) for worker, rows in samples.items() for row in rows]
    matrix = np.asarray([row["features"] for _, row in keys])
    error = np.asarray([row["latency_s"] for _, row in keys]) - np.asarray([
        np.dot(baseline["coefficients"][worker], row["features"]) for worker, row in keys])
    model = GradientBoostingRegressor(n_estimators=24, max_depth=2, min_samples_leaf=12,
                                      learning_rate=.08, loss="huber", random_state=97).fit(matrix, error)
    residual = {"intercept": float(model.init_.constant_.flat[0]), "trees": []}
    for estimator in model.estimators_.flat:
        tree = estimator.tree_
        residual["trees"].append([
            [int(left), int(right), int(feature), float(threshold), float(value * model.learning_rate)]
            for left, right, feature, threshold, value in zip(
                tree.children_left, tree.children_right, tree.feature, tree.threshold, tree.value[:, 0, 0])])
    # sklearn narrows features to float32 when evaluating trees. Normal routing inputs
    # have few exact split ties, so verify the portable scorer explicitly on the fit data.
    scalar = ScalarPredictor(0, baseline["coefficients"], residual)
    expected = np.maximum(.001, model.predict(matrix) + np.asarray([
        np.dot(baseline["coefficients"][w], row["features"]) for w, row in keys]))
    actual = [scalar.predict(w, row["features"]) for w, row in keys]
    if not np.allclose(expected, actual, rtol=1e-10, atol=1e-10):
        raise RuntimeError("The exported nonlinear scorer disagrees with the training estimator")
    return residual


def fit_branch(name, ids, observations, lengths, metadata, hardware, output_mode):
    length_model = train_lengths(output_mode, {q: lengths[q] for q in sorted(ids)}, metadata)
    demand = demands_for(metadata, metadata, length_model)
    encoder = legacy_features if name.startswith("legacy") else recover_features
    feature_names = NORMALIZED_FEATURES if encoder is legacy_features else FEATURES
    inputs = {worker: [{**row, "features": encoder(row, demand, hardware[worker])}
                      for row in rows if row["workload"] in ids]
              for worker, rows in observations.items()}
    prior = fit(inputs, .1, 10, len(feature_names))
    prior.update(output_model=length_model, feature_names=feature_names, train_requests=sorted(ids),
                 feature_kind="legacy" if encoder is legacy_features else "queue",
                 measured_samples=sum(len(rows) for rows in inputs.values()))
    if name == "boosted-1002":
        prior["residual"] = residual_tree(inputs, prior)
    return prior


def validation_metrics(prior, validation, observations, metadata, hardware):
    demand = demands_for(metadata, metadata, prior["output_model"])
    encode = legacy_features if prior["feature_kind"] == "legacy" else recover_features
    scorer = ScalarPredictor(0, prior["coefficients"], prior.get("residual"))
    stats = defaultdict(list)
    idle = defaultdict(list)
    for worker, rows in observations.items():
        for row in rows:
            key = row["workload"]
            if key not in validation:
                continue
            predicted = scorer.predict(worker, encode(row, demand, hardware[worker]))
            observed = row["latency_s"]
            depth = valid_signal_depth(row)
            stats["abs_latency_s"].append(abs(observed - predicted))
            if depth >= 9:
                stats["deep_abs_latency_s"].append(abs(observed - predicted))
            if depth == 0:
                idle[key].append((predicted, observed))
    for matched in idle.values():
        if len(matched) == len(hardware):
            best = min(o for _, o in matched)
            stats["idle_regret_s"].append(min(matched)[1] - best)
    return stats


def scoring_cost(models, observations, metadata, hardware, iterations=6000):
    """Measure scalar scoring only as the number of candidate endpoints grows."""
    names = ("bayes-1002", "boosted-1002")
    demand = demands_for(metadata, metadata, models[names[0]]["output_model"])
    examples = {worker: [recover_features(row, demand, hardware[worker]) for row in rows]
                for worker, rows in observations.items()}
    devices = tuple(hardware)
    timings = {}
    for size in (3, 4, 8, 16):
        aliases = {f"candidate{i}": devices[i % len(devices)] for i in range(size)}
        predictors = {name: ScalarPredictor(0, {alias: models[name]["coefficients"][worker]
                                                for alias, worker in aliases.items()},
                                            models[name].get("residual")) for name in names}
        frames = [{alias: examples[worker][(j + i * 7) % len(examples[worker])]
                   for i, (alias, worker) in enumerate(aliases.items())} for j in range(64)]
        results = {name: [] for name in names}
        for i in range(iterations + 200):
            frame = frames[i % len(frames)]
            for name in names if i % 2 == 0 else reversed(names):
                predictor = predictors[name]
                start = perf_counter_ns()
                min(predictor.predict(worker, vector) for worker, vector in frame.items())
                micros = (perf_counter_ns() - start) / 1000
                if i >= 200:
                    results[name].append(micros)
        timings[size] = {name: {"p50_us": median(values),
                                "p95_us": sorted(values)[math.ceil(.95 * len(values)) - 1]}
                         for name, values in results.items()}
    return {"python": platform.python_version(), "host_arch": platform.machine(),
            "iterations": iterations, "candidates": timings}


def run_scaling(root, train_data, out):
    manifest = read(root / "train-plan.json")
    observations = read(root / "observations.json")
    if manifest["split"] != "train":
        raise ValueError("Scaling must use the train split")
    chosen = read(root / "prior-v2.json")
    hardware = manifest["hardware"]
    budgets = wave_budgets(manifest["phases"])
    lengths = defaultdict(list)
    for rows in observations.values():
        for row in rows:
            lengths[row["workload"]].append(row["output_tokens"])
    lengths = {key: median(values) for key, values in lengths.items()}
    metadata = read_pool(train_data, "train")
    if (set(lengths) != budgets[1002] or set(observations) != set(hardware)
            or any(3 * len(ids) != size for size, ids in budgets.items())
            or any({row["workload"] for row in rows} != budgets[1002] or len(rows) != len(budgets[1002])
                   for rows in observations.values())):
        raise ValueError("The frozen, nested train budgets cannot be verified")
    folds = [set(fold) for fold in chosen["validation_folds"]]
    if set().union(*folds) != budgets[1002] or sum(map(len, folds)) != len(budgets[1002]):
        raise ValueError("Validation folds must partition the matched waves")
    studies, models = {}, {}
    mode = chosen["output_model"]["mode"]
    for name in MODELS:
        size = int(name.split("-")[-1])
        aggregate = defaultdict(list)
        effective_training_counts = []
        for valid in folds:
            seen = budgets[size] - valid
            prior = fit_branch(name, seen, observations, lengths, metadata, hardware, mode)
            effective_training_counts.append(prior["measured_samples"])
            for key, values in validation_metrics(prior, valid, observations, metadata, hardware).items():
                aggregate[key].extend(values)
        studies[name] = {metric: {"mean": mean(values), "count": len(values)}
                         for metric, values in aggregate.items()}
        studies[name]["training_counts_per_fold"] = effective_training_counts
        models[name] = fit_branch(name, budgets[size], observations, lengths, metadata, hardware, mode)
    ect_lengths = train_lengths("class-median", lengths, metadata)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "models.json", {"candidates": models, "hardware": hardware,
                                     "ect_output_model": ect_lengths, "training_sha256": manifest["dataset_sha256"]})
    write_json(out / "cross-validation.json", {"output_mode": mode, "models": studies})
    write_json(out / "scoring-cost.json", scoring_cost(models, observations, metadata, hardware))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_scaling(args.observations, args.train_data, args.out)
