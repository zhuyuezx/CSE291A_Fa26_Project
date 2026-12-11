"""Request pool and per-request demand estimates (prompt tokens, output cap, predicted output)."""

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from statistics import median

import numpy as np

# Declared class mix of every evaluation trace (requests per 1000).
CLASS_QUOTAS = {"rag_short": 250, "knowledge": 180, "math": 150,
                "code": 100, "instruct": 80, "chat": 100,
                "rag_multihop": 40, "rag_long": 40, "summ": 30, "tool": 30}


def read_pool(data, split):
    return {row["id"]: row for line in (data / "pool.jsonl").read_bytes().splitlines()
            if line.strip() and (row := json.loads(line))["split"] == split}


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


@dataclass(frozen=True)
class Demand:
    inputs: int
    cap: int
    output: float


def demands_for(ids, metadata, length_model):
    result = {}
    for workload in ids:
        item = metadata[workload]
        cap = item["max_tokens"]
        result[workload] = Demand(item["prompt_tokens"], cap, predicted_output(length_model, item, cap))
    return result
