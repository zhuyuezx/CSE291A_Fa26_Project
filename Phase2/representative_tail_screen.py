"""Cross-validate tail policies on the frozen 1000-ID measured train pool.

Each fold samples synthetic arrival traces with the *declared final class
quotas*, but only train-split prompts and their matched worker measurements.
The frozen final request IDs and outputs are never read by this module.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import median

import numpy as np

from collect_prior_1000 import load_journal
from dispatch_policy_learning import service_prior
from dispatch_screen import WORKERS, load_measurements
from dispatch_tail_search import fit, replay, trace_data
from fit_queue_prior import read_pool
from online_experiment import write_json
from pilot import arrivals
from simulate import Request, replay as simulate_replay, summarize


SEEDS = (811, 823)
RATES = (.14, .18, .23)
FINAL_CLASS_QUOTAS = {"rag_short": 250, "knowledge": 180, "math": 150,
                      "code": 100, "instruct": 80, "chat": 100,
                      "rag_multihop": 40, "rag_long": 40, "summ": 30, "tool": 30}


def load_all(old_root, new_plan_path, new_root, data, new_count=666):
    old, _, hardware = load_measurements(old_root)
    plan = json.loads(new_plan_path.read_text(encoding="utf-8"))
    metadata = read_pool(data, "train")
    samples = dict(old)
    journals = {w: load_journal(new_root / w / "requests.jsonl", plan, w) for w in WORKERS}
    if not 1 <= new_count <= 666 or any(len(rows) < new_count for rows in journals.values()):
        raise ValueError(f"All three new-worker journals need at least {new_count} matched rows")
    for request in plan["new_requests"][:new_count]:
        index, key = request["request_id"], request["id"]
        if any(index not in journals[w] for w in WORKERS):
            raise ValueError(f"The three workers lack matched request index {index}")
        if key in samples:
            raise ValueError("Duplicate measured train ID")
        samples[key] = {w: journals[w][index] for w in WORKERS}
    if len(samples) != len(old) + new_count or set(samples) - set(metadata):
        raise ValueError("The matched measured train pool has unexpected IDs")
    folds = [set() for _ in range(4)]
    groups = defaultdict(list)
    for key in samples:
        groups[metadata[key]["cls"]].append(key)
    for kind, keys in groups.items():
        random.Random(f"folds:{kind}:2601125").shuffle(keys)
        for index, key in enumerate(keys):
            folds[index % 4].add(key)
    return samples, folds, hardware, metadata


def quotas_for(count):
    raw = {kind: quota * count / 1000 for kind, quota in FINAL_CLASS_QUOTAS.items()}
    counts = {kind: int(math.floor(value)) for kind, value in raw.items()}
    missing = count - sum(counts.values())
    for kind in sorted(raw, key=lambda key: (-(raw[key] - counts[key]), key))[:missing]:
        counts[kind] += 1
    return counts


def mixed_trace(keys, metadata, count, seed, rate, bursty):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for key in keys:
        groups[metadata[key]["cls"]].append(key)
    selected = []
    for kind, amount in quotas_for(count).items():
        if amount and not groups[kind]:
            raise ValueError(f"No held-out measured training IDs for class {kind}")
        selected.extend(rng.choices(sorted(groups[kind]), k=amount))
    rng.shuffle(selected)
    if bursty:
        times = arrivals(count, rate, "bursty", 2., random.Random(f"{seed}:bursts"))
        scale = (count - 1) / (rate * (times[-1] - times[0]))
        times = [(t - times[0]) * scale for t in times]
    else:
        times = [i / rate for i in range(count)]
    return [Request(t, key) for t, key in zip(times, selected)]


def baseline_goodserve(trace, data, hardware, variant="decode"):
    _, estimate, actual, _ = data
    lookup = {w: {request.workload: float(estimate[i, j])
                  for i, request in enumerate(trace)} for j, w in enumerate(WORKERS)}
    realized = [{w: float(actual[i, j]) for j, w in enumerate(WORKERS)}
                for i in range(len(trace))]

    def choose(request, completion, service):
        eligible = [w for w in WORKERS if completion[w] <= 25.]
        if not eligible:
            return min(WORKERS, key=completion.get)
        if variant == "decode":
            return min(eligible, key=lambda w: (hardware[w]["decode_tps"], completion[w]))
        if variant == "request-weakest":
            return max(eligible, key=lambda w: (service[w], -completion[w]))
        raise ValueError(variant)

    rows = simulate_replay(trace, realized, lookup, choose)
    summary = summarize(rows, 25.)
    values = sorted(row["e2e_s"] for row in rows)
    return {"p95_s": summary["p95_e2e_s"], "mean_s": summary["mean_e2e_s"],
            "p99_s": values[math.ceil(.99 * len(values)) - 1],
            "tail5_mean_s": sum(values[-math.ceil(.05 * len(values)):]) /
                            math.ceil(.05 * len(values)),
            "slo_fraction": summary["deadline_fraction"]}


def develop(old_root, new_plan, new_root, data, candidates, new_count=666):
    samples, folds, hardware, metadata = load_all(old_root, new_plan, new_root, data, new_count)
    baseline = np.asarray((1., 0., 0., 0., 0., 0.))
    outer = []
    for held_index, held in enumerate(folds):
        fitting = []
        for inner_index, inner in enumerate(folds):
            if inner_index == held_index:
                continue
            prior = service_prior(set(samples) - held - inner, metadata, samples, hardware)
            for seed in SEEDS:
                for rate in RATES:
                    for bursty in (False, True):
                        trace = mixed_trace(inner, metadata, 300, seed, rate, bursty)
                        fitting.append(trace_data(inner, seed, rate, bursty, metadata,
                                                  hardware, prior, samples, trace=trace))
        theta, loss, target, history = fit(fitting, np.random.default_rng(2601125 + held_index),
                                           candidates, "full")
        prior = service_prior(set(samples) - held, metadata, samples, hardware)
        runs = []
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, 400, seed, rate, bursty)
                    data_frame = trace_data(held, seed, rate, bursty, metadata,
                                            hardware, prior, samples, trace=trace)
                    runs.append({"seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "ect": replay(data_frame, baseline),
                                 "goodserve": baseline_goodserve(trace, data_frame, hardware),
                                 "learned": replay(data_frame, theta, tail_target=target)})
        outer.append({"fold": held_index, "theta": theta.tolist(),
                      "train_loss": loss, "tail_target_s": target,
                      "fit_history": history, "runs": runs})
    changes = {name: [100 * (row["learned"]["p95_s"] / row[name]["p95_s"] - 1)
                      for fold in outer for row in fold["runs"]]
               for name in ("ect", "goodserve")}
    return {"interpretation": "Measured train-only mixed-trace development screen; repeated prompts in simulated traces, never final physical data",
            "measurement_ids": len(samples), "fold_sizes": list(map(len, folds)),
            "quotas": FINAL_CLASS_QUOTAS, "candidate_count": candidates,
            "median_p95_change_pct": {name: median(values) for name, values in changes.items()},
            "p95_regression_cells": {name: sum(value > 0 for value in values)
                                     for name, values in changes.items()},
            "folds": outer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=120)
    parser.add_argument("--partial-new", type=int, default=666,
                        help="Exploratory prefix of matched new train measurements")
    args = parser.parse_args()
    result = develop(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.candidates, args.partial_new)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({"median_p95_change_pct": result["median_p95_change_pct"],
           "p95_regression_cells": result["p95_regression_cells"]})


if __name__ == "__main__":
    main()
