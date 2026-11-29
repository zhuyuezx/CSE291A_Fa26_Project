"""Training-only full-trace policy search for a cheap risk-sensitive router.

This is an exploratory model, not a verified contribution. No historical
400-request test result or device outcome is read here. Training optimizes
the *complete trace* p95, rather than a per-request ECT or H8 value label.
"""

import argparse
import math
from pathlib import Path
import random
from statistics import median
import time

import numpy as np

from dispatch_policy_learning import predicted, service_prior, trace_for
from dispatch_screen import WORKERS, load_measurements
from fit_queue_prior import read_pool
from online_experiment import write_json


SEEDS = (211, 223)
RATES = (.15, .25)
SLO = 25.


def trace_data(keys, seed, rate, bursty, metadata, hardware, prior, samples,
               trace=None):
    if trace is None:
        trace = trace_for(keys, seed, rate, bursty)
    arrivals = np.asarray([r.arrival_s for r in trace])
    estimate = np.asarray([[predicted(metadata, hardware, prior, r.workload)[w]
                            for w in WORKERS] for r in trace])
    actual = np.asarray([[(samples[r.workload][w]["prefill_ms"] +
                          samples[r.workload][w]["decode_ms"] *
                          median(samples[r.workload][k]["output_tokens"] for k in WORKERS)
                          / max(1, samples[r.workload][w]["output_tokens"])) / 1000 +
                          hardware[w]["health_rtt_s"] for w in WORKERS] for r in trace])
    shape = np.asarray([metadata[r.workload]["max_tokens"] >= 512 for r in trace])
    return arrivals, estimate, actual, shape


def replay(data, theta, capture=False, tail_target=25.):
    arrivals, estimate, actual, long_output = data
    available = np.zeros(3)
    # The router sees its own admitted work and completed worker jobs, not
    # actual service lengths of pending requests. The correction is only the
    # elapsed fraction of completed work at each request arrival.
    queue = [[], [], []]
    response = np.empty(len(arrivals))
    routes = []
    for i, now in enumerate(arrivals):
        waits = np.zeros(3)
        for j in range(3):
            queue[j] = [(start, finish, estimate_s) for start, finish, estimate_s in queue[j]
                        if finish > now]
            waits[j] = sum(max(0., estimate_s - max(0., now - start))
                           for start, _, estimate_s in queue[j])
        service = estimate[i]
        total = waits + service
        # A five-parameter interaction model. The p95 risk hinge is a global
        # tail target learned from independent training traces; worker biases
        # capture capability reservation, not endpoint IDs in a large model.
        score = (service + theta[0] * waits + theta[1] * waits * service / tail_target
                 + theta[2] * np.maximum(0., total - tail_target)
                 + theta[3] * long_output[i] * service
                 + np.array((0., theta[4], theta[5])))
        worker = int(np.argmin(score))
        start = max(now, available[worker])
        finish = start + actual[i, worker]
        available[worker] = finish
        queue[worker].append((start, finish, service[worker]))
        response[i] = finish - now
        if capture:
            routes.append(WORKERS[worker])
    ranked = np.sort(response)
    p95 = float(ranked[math.ceil(.95 * len(ranked)) - 1])
    result = {"p95_s": p95,
              "p99_s": float(ranked[math.ceil(.99 * len(ranked)) - 1]),
              "tail5_mean_s": float(np.mean(ranked[-max(1, math.ceil(.05 * len(ranked))):])),
              "mean_s": float(np.mean(response)),
              "slo_fraction": float(np.mean(response <= SLO))}
    if capture:
        result["routes"] = {w: routes.count(w) for w in WORKERS}
        result["route_sequence"] = routes
    return result


def objective(theta, traces, baselines, tail_target):
    values = []
    for data, reference in zip(traces, baselines):
        row = replay(data, theta, tail_target=tail_target)
        p95_ratio = row["p95_s"] / reference["p95_s"]
        mean_regression = max(0., row["mean_s"] / reference["mean_s"] - 1.03)
        p99_regression = max(0., row["p99_s"] / reference["p99_s"] - 1.02)
        tail_regression = max(0., row["tail5_mean_s"] /
                              reference["tail5_mean_s"] - 1.02)
        slo_regression = max(0., reference["slo_fraction"] - row["slo_fraction"])
        values.append(p95_ratio + .2 * mean_regression + .5 * p99_regression +
                      .5 * tail_regression + 2. * slo_regression)
    # A high outlier cost discourages a model tuned only to saturated bursts.
    return float(np.mean(values) + .5 * np.mean(np.maximum(0., np.asarray(values) - 1.03)))


def fit(traces, rng, candidates=120, variant="full"):
    baseline = np.asarray((1., 0., 0., 0., 0., 0.))
    references = [replay(data, baseline) for data in traces]
    tail_target = median(row["p95_s"] for row in references)
    best = baseline.copy()
    best_value = objective(best, traces, references, tail_target)
    history = [{"candidate": 0, "loss": best_value}]
    for k in range(1, candidates + 1):
        if k <= candidates // 3:
            proposal = np.asarray((rng.uniform(.15, 2.5), rng.uniform(-1., 1.),
                                   rng.uniform(-1., 1.), rng.uniform(-.7, .7),
                                   rng.uniform(-3., 3.), rng.uniform(-3., 3.)))
        else:
            scale = .6 * (1 - k / (candidates + 1)) + .08
            proposal = best + rng.normal(0., scale, 6) * np.asarray((.8, .8, .8, .4, 2., 2.))
            proposal[0] = np.clip(proposal[0], .05, 3.)
        if variant == "compact":
            proposal[1] = proposal[3] = proposal[4] = proposal[5] = 0.
        elif variant == "no-worker-bias":
            proposal[4] = proposal[5] = 0.
        elif variant != "full":
            raise ValueError(f"Unknown model variant: {variant}")
        value = objective(proposal, traces, references, tail_target)
        if value < best_value:
            best, best_value = proposal, value
            history.append({"candidate": k, "loss": value})
    return best, best_value, tail_target, history


def develop(measurements, data, candidates, variant):
    samples, folds, hardware = load_measurements(measurements)
    metadata = read_pool(data, "train")
    outer = []
    baseline_theta = np.asarray((1., 0., 0., 0., 0., 0.))
    start = time.perf_counter()
    for held_index, held in enumerate(folds):
        train_traces = []
        for inner_index, inner in enumerate(folds):
            if held_index == inner_index:
                continue
            prior = service_prior(set(samples) - held - inner, metadata, samples, hardware)
            for seed in SEEDS:
                for rate in RATES:
                    for bursty in (False, True):
                        train_traces.append(trace_data(inner, seed, rate, bursty, metadata,
                                                       hardware, prior, samples))
        theta, loss, tail_target, history = fit(train_traces,
            np.random.default_rng(2411 + held_index), candidates, variant)
        prior = service_prior(set(samples) - held, metadata, samples, hardware)
        runs = []
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = trace_data(held, seed, rate, bursty, metadata, hardware, prior, samples)
                    ect = replay(trace, baseline_theta, True)
                    learned = replay(trace, theta, True, tail_target)
                    runs.append({"seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "ect": ect, "learned": learned})
        outer.append({"fold": held_index, "train_trace_count": len(train_traces),
                      "theta": theta.tolist(), "train_loss": loss,
                      "tail_target_s": tail_target,
                      "fit_history": history, "heldout_runs": runs})
    changes = [100 * (run["learned"]["p95_s"] / run["ect"]["p95_s"] - 1)
               for fold in outer for run in fold["heldout_runs"]]
    return {"interpretation": "Exploratory 4-fold measured-training-only replay; not physical or final test",
            "variant": variant, "candidates_per_fold": candidates,
            "fold_sizes": list(map(len, folds)),
            "paired_p95_median_change_pct": float(median(changes)),
            "regression_cells": sum(value > 0 for value in changes),
            "elapsed_s": time.perf_counter() - start, "folds": outer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("measurements", "data", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=120)
    parser.add_argument("--variant", choices=("full", "compact", "no-worker-bias"), default="full")
    args = parser.parse_args()
    result = develop(args.measurements, args.data, args.candidates, args.variant)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({key: result[key] for key in ("paired_p95_median_change_pct", "regression_cells", "elapsed_s")})


if __name__ == "__main__":
    main()
