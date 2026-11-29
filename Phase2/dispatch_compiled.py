"""Distill training-only downstream action labels into cheap pairwise thresholds."""

import argparse
from collections import deque
from pathlib import Path
import statistics
import time

import numpy as np

from dispatch_policy_learning import (SEEDS, RATES, collect, current_state,
                                      predicted, service_prior, trace_for)
from dispatch_screen import WORKERS, load_measurements
from fit_queue_prior import read_pool
from online_experiment import write_json
from simulate import Job, summarize


PAIRS = ((0, 1), (0, 2), (1, 2))


def shape_bin(metadata, key):
    row = metadata[key]
    return (int(row["prompt_tokens"] >= 512) << 1) | int(row["max_tokens"] >= 512)


def threshold(rows):
    """Weighted one-dimensional empirical risk minimization for one pair."""
    if not rows:
        return 0.
    x = np.asarray([item[0] for item in rows])
    better = np.asarray([item[1] for item in rows], dtype=bool)
    weight = np.asarray([item[2] for item in rows])
    order = np.argsort(x)
    x, better, weight = x[order], better[order], weight[order]
    # Below t predict i; above t predict j. Ties always go to j.
    mistakes = np.r_[0., np.cumsum(np.where(better, -weight, weight))]
    valid = np.r_[True, x[:-1] != x[1:], True]
    boundary = int(np.argmin(np.where(valid, mistakes, np.inf)))
    if boundary == 0:
        return float(x[0] - 1.)
    if boundary == len(x):
        return float(x[-1] + 1.)
    return float((x[boundary - 1] + x[boundary]) / 2)


class CompiledPolicy:
    def __init__(self, table, idle_best=None):
        self.table = table
        self.idle_best = idle_best

    def choose_fast(self, bin_id, waits):
        if self.idle_best is not None and not any(wait > 0 for wait in waits):
            return self.idle_best[bin_id]
        thresholds = self.table[bin_id]
        votes = [0, 0, 0]
        margins = [0., 0., 0.]
        for k, (i, j) in enumerate(PAIRS):
            margin = thresholds[k] - (waits[i] - waits[j])
            winner = i if margin > 0 else j
            votes[winner] += 1
            margins[i] += margin
            margins[j] -= margin
        return max(range(3), key=lambda i: (votes[i], margins[i], -i))


def fit(rows, metadata):
    groups = {(bin_id, pair): [] for bin_id in range(4) for pair in PAIRS}
    service = {bin_id: [] for bin_id in range(4)}
    seen = set()
    for key, features, target in rows:
        bin_id = shape_bin(metadata, key)
        if key not in seen:
            seen.add(key)
            service[bin_id].append(features[:, 4])
        for i, j in PAIRS:
            delta = float(features[i, 5] - features[j, 5])
            regret = float(target[j] - target[i])
            groups[bin_id, (i, j)].append((delta, regret > 0., min(20., abs(regret))))
    table = tuple(tuple(threshold(groups[bin_id, pair]) for pair in PAIRS) for bin_id in range(4))
    idle_best = tuple(int(np.argmin(np.mean(service[bin_id], axis=0))) if service[bin_id] else 0
                      for bin_id in range(4))
    return CompiledPolicy(table, idle_best)


def training_states(trace, metadata, hardware, estimated, actual, behavior, out):
    labeled = []
    collect(trace, metadata, hardware, estimated, actual, labeled, behavior=behavior)
    out.extend((request.workload, features, label)
               for request, (features, label) in zip(trace, labeled))


def play(trace, metadata, estimated, actual, policy):
    queues = [deque() for _ in WORKERS]
    result = []
    for request in trace:
        now = request.arrival_s
        visible, available = current_state(queues, now, estimated)
        worker = policy.choose_fast(shape_bin(metadata, request.workload), visible[:, 0])
        finish = max(now, available[worker]) + actual[request.workload][WORKERS[worker]]
        queues[worker].append(Job(max(now, available[worker]), finish, request.workload))
        result.append({"arrival_s": now, "e2e_s": finish - now, "endpoint": WORKERS[worker]})
    metrics = summarize(result, 25.)
    metrics["routes"] = {w: sum(row["endpoint"] == w for row in result) for w in WORKERS}
    return metrics


def develop(measurements, data):
    samples, folds, hardware = load_measurements(measurements)
    metadata = read_pool(data, "train")
    runs = []
    for index, held in enumerate(folds):
        states = []
        for inner_index, inner in enumerate(folds):
            if inner_index == index:
                continue
            prior = service_prior(set(samples) - held - inner, metadata, samples, hardware)
            estimated = {key: predicted(metadata, hardware, prior, key) for key in inner}
            actual = {key: {w: (samples[key][w]["prefill_ms"] + samples[key][w]["decode_ms"]) / 1000
                            + hardware[w]["health_rtt_s"] for w in WORKERS} for key in inner}
            for seed in SEEDS:
                for rate in RATES:
                    for bursty in (False, True):
                        trace = trace_for(inner, seed, rate, bursty)
                        for behavior in ("ect", "round-robin", "earliest-available"):
                            training_states(trace, metadata, hardware, estimated, actual, behavior, states)
        policy = fit(states, metadata)
        prior = service_prior(set(samples) - held, metadata, samples, hardware)
        estimated = {key: predicted(metadata, hardware, prior, key) for key in held}
        actual = {key: {w: (samples[key][w]["prefill_ms"] + samples[key][w]["decode_ms"]) / 1000
                        + hardware[w]["health_rtt_s"] for w in WORKERS} for key in held}
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = trace_for(held, seed, rate, bursty)
                    baseline = collect(trace, metadata, hardware, estimated, actual, behavior="ect")
                    learned = play(trace, metadata, estimated, actual, policy)
                    runs.append({"fold": index, "seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "ect": baseline, "compiled": learned, "thresholds": policy.table})
    changes = [100 * (row["compiled"]["p95_e2e_s"] / row["ect"]["p95_e2e_s"] - 1) for row in runs]
    return {"fold_sizes": list(map(len, folds)), "median_p95_change_pct": round(float(statistics.median(changes)), 2),
            "worse_cells": int(sum(change > 0 for change in changes)), "runs": runs}


def benchmark():
    policy = CompiledPolicy(((0., 0., 0.),) * 4)
    waits = (2., 3., 1.)
    samples = []
    for _ in range(10000):
        start = time.perf_counter_ns()
        policy.choose_fast(1, waits)
        samples.append((time.perf_counter_ns() - start) / 1000)
    return round(float(np.quantile(samples, .95)), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurements", "data", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    result = develop(args.measurements, args.data)
    result["local_choose_only_p95_us"] = benchmark()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({key: result[key] for key in ("median_p95_change_pct", "worse_cells", "local_choose_only_p95_us")})


if __name__ == "__main__":
    main()
