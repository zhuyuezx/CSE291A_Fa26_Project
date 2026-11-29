"""Train-only screen of survival-aware remaining work for active CPU jobs.

When a job is still running beyond its expected length, the original queue
estimate can approach zero. Condition a short empirical output-length prior
on the fact that the job is unfinished, then estimate its remaining service.
The same state estimate is supplied to ECT and the direct learned scorer.
"""

import argparse
from bisect import bisect_right
import json
from math import ceil
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import load_all, mixed_trace
from tail_capability_policy import capabilities, features
from tail_externality_critic import _summary


WORKERS = ("C1", "C2", "C3")
CONFIGS = (("plain", None, None),
           ("active-floor-1", -1., 1.),
           ("active-floor-5", -5., 1.),
           ("active-floor-10", -10., 1.),
           ("survival-q80-half", .8, .5),
           ("survival-q90-half", .9, .5),
           ("survival-q90-full", .9, 1.))


def output_distributions(training_ids, metadata, samples):
    values = {}
    for key in training_ids:
        item = metadata[key]
        output = median(row["output_tokens"] for row in samples[key].values())
        values.setdefault((item["cls"], item["max_tokens"]), []).append(output)
    by_class = {}
    for (kind, cap), rows in values.items():
        by_class.setdefault(kind, []).extend((cap, output) for output in rows)
    return {kind: tuple(sorted(rows)) for kind, rows in by_class.items()}


def length_prior(distributions, kind, cap):
    rows = distributions[kind]
    exact = [length for sample_cap, length in rows if sample_cap == cap]
    larger = [min(cap, length) for sample_cap, length in rows
              if sample_cap >= cap]
    pool = exact if len(exact) >= 10 else larger if len(larger) >= 10 else [
        min(cap, length) for _, length in rows]
    return tuple(sorted(pool))


def remaining_active(elapsed, predicted_s, key, worker, hardware,
                     metadata, distributions, quantile, trigger):
    point = max(0., predicted_s - elapsed)
    if quantile is None or elapsed < trigger * predicted_s:
        return point
    if quantile < 0:
        return max(point, -quantile)
    item, h = metadata[key], hardware[worker]
    outputs = length_prior(distributions, item["cls"], item["max_tokens"])
    prefill_s = item["prompt_tokens"] / h["prefill_tps"]
    if elapsed <= prefill_s:
        return max(point, prefill_s - elapsed)
    consumed = max(0., elapsed - prefill_s) * h["decode_tps"]
    start = bisect_right(outputs, consumed)
    if start == len(outputs):
        # The task is demonstrably still running, so zero remaining work is
        # inconsistent even if the train sample had a shorter maximum.
        return max(point, .1 * predicted_s, .05)
    position = start + max(0, ceil(quantile * (len(outputs) - start)) - 1)
    tail = max(0., outputs[position] - consumed) / h["decode_tps"]
    return max(point, tail, .05)


def replay(trace, frame, metadata, hardware, distributions, weights,
           target, policy, quantile=None, trigger=None):
    arrivals, estimate, actual, long_output, caps = frame
    queues = [[], [], []]
    available = np.zeros(3)
    response = np.empty(len(arrivals))
    routes = np.zeros(3, dtype=int)
    for i, now in enumerate(arrivals):
        waits = np.zeros(3)
        for j, worker in enumerate(WORKERS):
            queues[j] = [job for job in queues[j] if job[1] > now]
            if not queues[j]:
                continue
            for start, finish, assigned in queues[j]:
                predicted = estimate[assigned, j]
                if start <= now:
                    key = trace[assigned].workload
                    waits[j] += remaining_active(
                        now - start, predicted, key, worker, hardware,
                        metadata, distributions, quantile, trigger)
                else:
                    waits[j] += predicted
        if policy == "ect":
            selected = int(np.argmin(waits + estimate[i]))
        elif policy == "candidate":
            score = features(estimate[i], waits, long_output[i], target,
                             caps) @ weights
            selected = int(np.argmin(score))
        else:
            raise ValueError(policy)
        start = max(now, available[selected])
        finish = start + actual[i, selected]
        available[selected] = finish
        queues[selected].append((start, finish, i))
        routes[selected] += 1
        response[i] = finish - now
    return {**_summary(response), "routes": routes.tolist()}


def develop(old_root, new_plan, new_root, data, crossfold_path):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data, 666)
    crossfold = json.loads(crossfold_path.read_text(encoding="utf-8"))
    if crossfold["measured_train_ids"] != len(samples) or len(folds) != 4:
        raise ValueError("Expected matched 1,000-ID cross-fitted training data")
    caps = capabilities(hardware)
    cells = []
    for fold_index, held in enumerate(folds):
        training_ids = set(samples) - held
        prior = service_prior(training_ids, metadata, samples, hardware,
                              "ridge")
        distribution = output_distributions(training_ids, metadata, samples)
        model = crossfold["folds"][fold_index]["model"]
        weights = np.asarray(model["weights"])
        for seed in (811, 823):
            for rate in (.14, .18, .23):
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, 1000, seed, rate,
                                        bursty)
                    frame = (*trace_data(held, seed, rate, bursty, metadata,
                                         hardware, prior, samples, trace=trace),
                             caps)
                    outcomes = {}
                    for label, q, trigger in CONFIGS:
                        for policy in ("ect", "candidate"):
                            outcomes[f"{policy}-{label}"] = replay(
                                trace, frame, metadata, hardware,
                                distribution, weights, model["target_s"],
                                policy, q, trigger)
                    cells.append({"fold": fold_index, "seed": seed,
                                  "rate": rate,
                                  "pattern": "bursty" if bursty else "steady",
                                  "outcomes": outcomes})
        print(f"fold {fold_index} complete", flush=True)
    summary = {}
    for policy in ("ect", "candidate"):
        base = [x["outcomes"][f"{policy}-plain"] for x in cells]
        for label, _, _ in CONFIGS:
            value = [x["outcomes"][f"{policy}-{label}"] for x in cells]
            target = [x for x in cells if x["rate"] == .18
                      and x["pattern"] == "bursty"]
            summary[f"{policy}-{label}"] = {
                "mean_p95_s": float(np.mean([x["p95_s"] for x in value])),
                "median_p95_change_vs_plain_pct": float(np.median([
                    100 * (a["p95_s"] / b["p95_s"] - 1)
                    for a, b in zip(value, base)])),
                "p95_regression_cells": sum(a["p95_s"] > b["p95_s"]
                                            for a, b in zip(value, base)),
                "target_bursty_mean_p95_s": float(np.mean([
                    x["outcomes"][f"{policy}-{label}"]["p95_s"]
                    for x in target])),
            }
    return {"interpretation": "Train-ID-only repeated-prompt simulation; no final-test measurements used in fitting, but this feature was conceived after inspecting partial final results and needs a fresh untouched test",
            "training_ids": len(samples), "cells": len(cells),
            "configurations": CONFIGS, "summary": summary,
            "runs": cells}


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
