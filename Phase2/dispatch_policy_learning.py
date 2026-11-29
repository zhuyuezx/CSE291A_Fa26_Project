"""Learn a direct device action value from counterfactual queue rollouts.

All counterfactual service times are measured on *training* requests. The
deployed scorer needs only request shape, hardware rates and current queues.
"""

import argparse
from collections import deque
import math
from pathlib import Path
import random
from statistics import median
import sys
from types import ModuleType

import numpy as np

from dispatch_screen import WORKERS, arrivals, load_measurements
from fit_queue_prior import read_pool, train_lengths, predicted_output
from online_experiment import write_json
from simulate import Job, Request, summarize


HORIZON = 8
SLO = 25.
RIDGE = 30.
SEEDS = (211, 223)
RATES = (.15, .25)


def service_prior(ids, metadata, samples, hardware, mode="class-median"):
    lengths = {key: median(row["output_tokens"] for row in samples[key].values()) for key in ids}
    length_model = train_lengths(mode, lengths, metadata)
    return length_model


def predicted(metadata, hardware, length_model, key):
    row = metadata[key]
    output = predicted_output(length_model, row, row["max_tokens"])
    return {w: row["prompt_tokens"] / hardware[w]["prefill_tps"]
            + output / hardware[w]["decode_tps"] + hardware[w]["health_rtt_s"] for w in WORKERS}


def current_state(queues, now, estimates):
    visible = []
    available = []
    for worker, queue in zip(WORKERS, queues):
        while queue and queue[0].finish_s <= now:
            queue.popleft()
        available.append(max(now, queue[-1].finish_s) if queue else now)
        elapsed = max(0., now - queue[0].start_s) if queue else 0.
        work = sum(estimates[job.workload][worker] for job in queue)
        if queue:
            work -= min(elapsed, estimates[queue[0].workload][worker])
        visible.append((max(0., work), len(queue), elapsed))
    return np.asarray(visible, dtype=float), np.asarray(available, dtype=float)


def action_features(key, metadata, hardware, estimates, visible, gap):
    """Hardware and queue inputs; no ECT choice, test labels, or future jobs."""
    row = metadata[key]
    s = np.asarray([estimates[key][w] for w in WORKERS])
    wait, depth, age = visible.T
    shortest = np.min(s)
    least_wait = np.min(wait)
    fleet_busy = np.sum(depth > 0)
    matrix = []
    for i, worker in enumerate(WORKERS):
        h = hardware[worker]
        matrix.append((1., math.log1p(row["prompt_tokens"]), math.log1p(row["max_tokens"]),
                       math.log1p(max(0., gap)), s[i], wait[i], depth[i], age[i],
                       1 / h["prefill_tps"], 1 / h["decode_tps"],
                       s[i] - shortest, wait[i] - least_wait, fleet_busy,
                       s[i] * wait[i] / 25., s[i] * depth[i], wait[i] * depth[i],
                       s[i] / (1 + least_wait), wait[i] / (1 + shortest),
                       (s[i] + wait[i]) ** 2 / 25.,
                       row["prompt_tokens"] / (1 + row["max_tokens"])))
    return np.asarray(matrix, dtype=float)


def loss(response):
    return response + 4. * max(0., response - SLO)


def counterfactual(trace, index, available, true_service, estimated_service):
    """Roll out each initial action, then use one fixed non-oracle continuation."""
    now = trace[index].arrival_s
    values = []
    for action in range(len(WORKERS)):
        free = available.copy()
        outcomes = []
        for step in range(index, min(len(trace), index + HORIZON)):
            arrival = trace[step].arrival_s
            if step == index:
                worker = action
            else:
                forecast = estimated_service[trace[step].workload]
                worker = min(range(len(WORKERS)), key=lambda j: (
                    max(free[j], arrival) - arrival + forecast[WORKERS[j]], j))
            finish = max(free[worker], arrival) + true_service[trace[step].workload][WORKERS[worker]]
            outcomes.append(loss(finish - arrival))
            free[worker] = finish
        values.append(sum(outcomes) / len(outcomes))
    # Centering removes the state-wide cost that is identical for all actions.
    return np.asarray(values) - np.mean(values)


def trace_for(ids, seed, rate, bursty):
    ordered = sorted(ids)
    random.Random(seed).shuffle(ordered)
    return [Request(t, key) for t, key in zip(arrivals(len(ordered), rate, bursty), ordered)]


def collect(trace, metadata, hardware, estimated, actual, collector=None, model=None,
            behavior="ect"):
    queues = [deque() for _ in WORKERS]
    rows = []
    previous = 0.
    for index, request in enumerate(trace):
        now = request.arrival_s
        visible, available = current_state(queues, now, estimated)
        features = action_features(request.workload, metadata, hardware, estimated, visible, now - previous)
        if collector is not None:
            collector.append((features, counterfactual(trace, index, available, actual, estimated)))
        if model == "counterfactual-oracle":
            worker = int(np.argmin(counterfactual(trace, index, available, actual, estimated)))
        elif model is None:
            if behavior == "round-robin":
                worker = index % len(WORKERS)
            elif behavior == "earliest-available":
                worker = min(range(len(WORKERS)), key=lambda j: (available[j], j))
            else:
                worker = min(range(len(WORKERS)), key=lambda j: (
                    visible[j, 0] + estimated[request.workload][WORKERS[j]], j))
        else:
            scores = model.score(features)
            worker = int(np.argmin(scores))
        finish = max(now, available[worker]) + actual[request.workload][WORKERS[worker]]
        queues[worker].append(Job(max(now, available[worker]), finish, request.workload))
        rows.append({"arrival_s": now, "e2e_s": finish - now, "endpoint": WORKERS[worker]})
        previous = now
    result = summarize(rows, SLO)
    result["routes"] = {w: sum(row["endpoint"] == w for row in rows) for w in WORKERS}
    return result


class LinearPolicy:
    """Tiny shared action scorer; same weights apply to every device."""

    def __init__(self, center, scale, weights):
        self.center = np.asarray(center)
        self.scale = np.asarray(scale)
        self.weights = np.asarray(weights)

    def score(self, features):
        return ((features - self.center) / self.scale) @ self.weights

    def export(self):
        return {"center": self.center.tolist(), "scale": self.scale.tolist(),
                "weights": self.weights.tolist(), "horizon": HORIZON, "slo": SLO}


def fit(rows):
    x = np.vstack([features for features, _ in rows])
    y = np.concatenate([target for _, target in rows])
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    signal = (x - center) / scale
    regularizer = np.eye(signal.shape[1]) * RIDGE
    weights = np.linalg.solve(signal.T @ signal + regularizer, signal.T @ y)
    return LinearPolicy(center, scale, weights)


class TreePolicy:
    def __init__(self, estimator, classifier=False):
        self.estimator = estimator
        self.classifier = classifier

    def score(self, features):
        if self.classifier:
            return -self.estimator.predict_proba(features)[:, 1]
        return self.estimator.predict(features)


def fit_tree(rows):
    # The exp environment has an old optional pyarrow binary incompatible with
    # NumPy 2. sklearn itself works when that optional import is disabled.
    prepare_sklearn()
    from sklearn.ensemble import HistGradientBoostingRegressor
    x = np.vstack([features for features, _ in rows])
    y = np.concatenate([target for _, target in rows])
    estimator = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15,
        max_depth=4, min_samples_leaf=80, l2_regularization=20., learning_rate=.05,
        random_state=2411).fit(x, y)
    return TreePolicy(estimator)


def fit_classifier(rows):
    prepare_sklearn()
    from sklearn.ensemble import HistGradientBoostingClassifier
    x = np.vstack([features for features, _ in rows])
    y = np.concatenate([np.arange(len(target)) == int(np.argmin(target)) for _, target in rows])
    weight = np.concatenate([np.full(len(target), 1 + min(5.,
        (np.partition(target, 1)[1] - min(target)) / 10.)) for _, target in rows])
    estimator = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
        max_depth=4, min_samples_leaf=80, l2_regularization=20., learning_rate=.05,
        random_state=2411).fit(x, y, sample_weight=weight)
    return TreePolicy(estimator, classifier=True)


def prepare_sklearn():
    """Work around exp's broken *optional* pyarrow import without changing it."""
    if "pyarrow" not in sys.modules:
        optional = ModuleType("pyarrow")
        optional.__version__ = "0.0.0"
        for name in ("Table", "RecordBatch", "Array", "ChunkedArray"):
            setattr(optional, name, type(name, (), {}))
        sys.modules["pyarrow"] = optional


def develop(measurements, data):
    samples, folds, hardware = load_measurements(measurements)
    metadata = read_pool(data, "train")
    if set(samples) - set(metadata):
        raise ValueError("Development measurements must be from the train split")
    evaluations = []
    for held_index, held in enumerate(folds):
        training = []
        development_traces = []
        for inner_index, inner in enumerate(folds):
            if inner_index == held_index:
                continue
            fit_ids = set(samples) - held - inner
            prior = service_prior(fit_ids, metadata, samples, hardware)
            estimates = {key: predicted(metadata, hardware, prior, key) for key in inner}
            actual = {key: {w: (samples[key][w]["prefill_ms"] + samples[key][w]["decode_ms"]) / 1000
                            + hardware[w]["health_rtt_s"] for w in WORKERS} for key in inner}
            for seed in SEEDS:
                for rate in RATES:
                    for bursty in (False, True):
                        trace = trace_for(inner, seed, rate, bursty)
                        development_traces.append((trace, estimates, actual))
                        for behavior in ("ect", "round-robin", "earliest-available"):
                            collect(trace, metadata, hardware, estimates, actual, training, behavior=behavior)
        policy = fit(training)
        tree_training, rank_training = training.copy(), training.copy()
        tree = fit_tree(tree_training)
        ranker = fit_classifier(rank_training)
        for _ in range(2):
            for trace, estimates, actual in development_traces:
                collect(trace, metadata, hardware, estimates, actual, tree_training, model=tree)
                collect(trace, metadata, hardware, estimates, actual, rank_training, model=ranker)
            tree = fit_tree(tree_training)
            ranker = fit_classifier(rank_training)
        prior = service_prior(set(samples) - held, metadata, samples, hardware)
        estimates = {key: predicted(metadata, hardware, prior, key) for key in held}
        actual = {key: {w: (samples[key][w]["prefill_ms"] + samples[key][w]["decode_ms"]) / 1000
                        + hardware[w]["health_rtt_s"] for w in WORKERS} for key in held}
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = trace_for(held, seed, rate, bursty)
                    metrics = {name: collect(trace, metadata, hardware, estimates, actual, behavior=name)
                               for name in ("ect", "round-robin", "earliest-available")}
                    metrics["learned-action"] = collect(trace, metadata, hardware, estimates, actual, model=policy)
                    metrics["learned-tree"] = collect(trace, metadata, hardware, estimates, actual, model=tree)
                    metrics["learned-ranker"] = collect(trace, metadata, hardware, estimates, actual, model=ranker)
                    metrics["counterfactual-oracle"] = collect(
                        trace, metadata, hardware, estimates, actual, model="counterfactual-oracle")
                    evaluations.append({"fold": held_index, "seed": seed, "rate": rate,
                                        "pattern": "bursty" if bursty else "steady", "metrics": metrics})
    changes = {name: round(100 * median(
        row["metrics"][name]["p95_e2e_s"] / row["metrics"]["ect"]["p95_e2e_s"] - 1
        for row in evaluations), 2) for name in
        ("learned-action", "learned-tree", "learned-ranker", "counterfactual-oracle")}
    return {"fold_sizes": [len(x) for x in folds], "runs": evaluations,
            "median_p95_change_pct": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = develop(args.measurements, args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({"fold_sizes": result["fold_sizes"], "median_p95_change_pct": result["median_p95_change_pct"]})


if __name__ == "__main__":
    main()
