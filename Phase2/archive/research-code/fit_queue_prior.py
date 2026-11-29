"""Select features by whole-wave cross-validation on measured training requests."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

from online_experiment import write_json
from queue_aware_prior import FEATURES, Demand, read, recover_features, valid_signal_depth
from shared_cpu_prior import fit


MODES = ("cap", "class-median", "ridge")
PRIOR_CENTER = (0., 1., 1., 1., 1., 1., 1., 0., 0., 0.)


def length_vector(item, classes):
    inputs = math.log1p(item["prompt_tokens"]) / 8
    cap = math.log1p(item["max_tokens"]) / 6
    return (1.0, inputs, cap, *(float(item["cls"] == kind) for kind in classes),
            *(cap * float(item["cls"] == kind) for kind in classes))


def train_lengths(mode, outcomes, metadata):
    by_class = defaultdict(list)
    for workload, output in outcomes.items():
        by_class[metadata[workload]["cls"]].append(output)
    medians = {name: median(values) for name, values in by_class.items()}
    result = {"mode": mode, "class_medians": medians}
    if mode == "ridge":
        classes = sorted(medians)
        design = np.asarray([length_vector(metadata[key], classes) for key in outcomes])
        response = np.log1p(list(outcomes.values()))
        coefficients = np.linalg.solve(design.T @ design + np.eye(design.shape[1]) * .3, design.T @ response)
        result.update(classes=classes, coefficients=coefficients.tolist())
    return result


def predicted_output(model, item, cap):
    if model["mode"] == "cap":
        return cap
    if model["mode"] == "ridge":
        x = length_vector({**item, "max_tokens": cap}, model["classes"])
        estimate = math.expm1(min(math.log1p(cap), math.fsum(a * b for a, b in zip(x, model["coefficients"]))))
    else:
        estimate = model["class_medians"].get(item["cls"], cap / 2)
    return max(1, min(cap, estimate))


def demands_for(ids, metadata, length_model):
    result = {}
    for workload in ids:
        item = metadata[workload]
        cap = item["max_tokens"]
        result[workload] = Demand(item["prompt_tokens"], cap, predicted_output(length_model, item, cap))
    return result


def fit_rows(observations, ids, demand, hardware):
    reweighted = {worker: [
        {**row, "features": recover_features(row, demand, hardware[worker])}
        for row in rows if row["workload"] in ids] for worker, rows in observations.items()}
    return fit(reweighted, global_precision=.1, device_precision=10,
               feature_count=len(FEATURES), center=PRIOR_CENTER)


def read_pool(data, split):
    return {row["id"]: row for line in (data / "pool.jsonl").read_bytes().splitlines()
            if line.strip() and (row := json.loads(line))["split"] == split}


def train(root, train_data, out):
    manifest = read(root / "train-plan.json")
    if manifest["split"] != "train":
        raise RuntimeError("The collection must be from the training split")
    metadata = read_pool(train_data, "train")
    observations = read(root / "observations.json")
    hardware = manifest["hardware"]
    folds = [set() for i in range(4)]
    for waves in manifest["phases"].values():
        for i, wave in enumerate(waves):
            folds[i % len(folds)].update(wave)
    all_ids = set().union(*folds)
    if (set(observations) != set(hardware) or len(all_ids) != sum(map(len, folds))
            or any(len(rows) != len(all_ids) or {r["workload"] for r in rows} != all_ids
                   for rows in observations.values())):
        raise RuntimeError("Devices and matched whole-wave calibration rows must agree")
    outcomes = defaultdict(list)
    for rows in observations.values():
        for sample in rows:
            outcomes[sample["workload"]].append(sample["output_tokens"])
    lengths = {key: median(tokens) for key, tokens in outcomes.items()}
    scored = {mode: defaultdict(list) for mode in MODES}
    for validation_ids in folds:
        fit_ids = all_ids - validation_ids
        if not validation_ids or not fit_ids:
            raise RuntimeError("Cross-validation requires independent collection waves")
        for mode in MODES:
            estimated = train_lengths(mode, {q: lengths[q] for q in sorted(fit_ids)}, metadata)
            demand = demands_for(all_ids, metadata, estimated)
            posterior = fit_rows(observations, fit_ids, demand, hardware)
            idle = defaultdict(list)
            for worker, rows in observations.items():
                weights = posterior["coefficients"][worker]
                for row in rows:
                    q = row["workload"]
                    if q not in validation_ids:
                        continue
                    features = recover_features(row, demand, hardware[worker])
                    estimate_s = max(.001, math.fsum(a * b for a, b in zip(features, weights)))
                    real = row["latency_s"]
                    depth = valid_signal_depth(row)
                    scored[mode]["abs_output_tokens"].append(abs(demand[q].output - row["output_tokens"]))
                    scored[mode]["abs_latency_s"].append(abs(real - estimate_s))
                    if depth >= 9:
                        scored[mode]["deep_abs_latency_s"].append(abs(real - estimate_s))
                    if depth == 0:
                        idle[q].append((estimate_s, real))
            for samples in idle.values():
                if len(samples) == len(hardware):
                    _, chosen = min(samples)
                    scored[mode]["idle_regret_s"].append(chosen - min(real for _, real in samples))
    summary = {mode: {metric: {"mean": mean(values), "n": len(values)} for metric, values in measures.items()}
               for mode, measures in scored.items()}
    idle_cap = summary["cap"]["idle_regret_s"]["mean"]
    eligible = [mode for mode in MODES if summary[mode]["idle_regret_s"]["mean"] <= idle_cap + .25]
    selected = min(eligible, key=lambda mode: summary[mode]["deep_abs_latency_s"]["mean"])
    output_model = train_lengths(selected, {q: lengths[q] for q in sorted(all_ids)}, metadata)
    demands = demands_for(all_ids, metadata, output_model)
    posterior = fit_rows(observations, all_ids, demands, hardware)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, {**posterior, "version": 0, "feature_names": FEATURES, "output_model": output_model,
                     "validation": summary, "hardware": hardware, "training_counts": {w: len(r) for w, r in observations.items()},
                     "validation_folds": [sorted(fold) for fold in folds]})
    print(f"Selected {selected}; {len(all_ids)} distinct train requests across {len(hardware)} CPUs.", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.observations, args.train_data, args.out)
