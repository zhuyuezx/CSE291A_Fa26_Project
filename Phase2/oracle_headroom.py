"""Estimate historical-trace routing headroom with explicit oracle assumptions.

This reads the *already evaluated* 400 test requests. It is diagnostic only:
no algorithm may fit on these outcomes and then claim a new 400-test result.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_screen import WORKERS, load_measurements
from fit_queue_prior import read_pool
from online_experiment import write_json


METHODS = ("ect", "fifo", "round-robin", "goodserve-dispatch", "lodestar-ttft",
           "freshness-risk", "empirical-mean", "empirical-tail")


def p95(values):
    ordered = sorted(float(value) for value in values)
    return ordered[math.ceil(.95 * len(ordered)) - 1]


def record_path(root, method):
    group = "candidate-results" if method.startswith("empirical-") else "results"
    result = json.loads((root / group / method / "result.json").read_text(encoding="utf-8"))
    return root / group / method / result["attempt"] / "requests.json"


def load(root):
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    if len(plan["requests"]) != 400 or [r["request_id"] for r in plan["requests"]] != list(range(400)):
        raise ValueError("This analysis requires the frozen 400-request plan")
    all_rows = {}
    for method in METHODS:
        rows = json.loads(record_path(root, method).read_text(encoding="utf-8"))["requests"]
        if len(rows) != len(plan["requests"]) or any(
            not row["ok"] or row["request_id"] != expected["request_id"] or
            row["workload"] != expected["id"] or row["arrival_s"] != expected["arrival_s"]
            for row, expected in zip(rows, plan["requests"])):
            raise ValueError(f"Incomplete or mismatched physical replay: {method}")
        all_rows[method] = rows
    return plan, all_rows


def normalized_service(row, reference_output):
    """Hold output tokens constant; retain each observation's network overhead."""
    original_phase = (row["prefill_ms"] + row["decode_ms"]) / 1000
    overhead = row["e2e_s"] - row["queue_s"] - original_phase
    if row["output_tokens"] <= 0 or row["prefill_ms"] < 0 or row["decode_ms"] < 0 or overhead < -.1:
        raise ValueError("Invalid service telemetry")
    return (row["prefill_ms"] + row["decode_ms"] * reference_output / row["output_tokens"]) / 1000 + max(0., overhead)


def fit_missing(train_root, data):
    measured, folds, hardware = load_measurements(train_root)
    metadata = read_pool(data, "train")
    if set(measured) - set(metadata):
        raise ValueError("The service predictor may use only measured training requests")

    def design(key, worker):
        row, request = measured[key][worker], metadata[key]
        output = row["output_tokens"]
        prompt = request["prompt_tokens"]
        return np.asarray((1., prompt / 512., output / 128.,
                           prompt * output / (512. * 128.)), dtype=float)

    def actual(key, worker):
        row = measured[key][worker]
        return ((row["prefill_ms"] + row["decode_ms"]) / 1000
                + hardware[worker]["health_rtt_s"])

    def fit_subset(worker, keys):
        x = np.vstack([design(key, worker) for key in keys])
        y = np.asarray([actual(key, worker) for key in keys])
        penalty = np.diag((.01, .1, .1, 1.))
        return np.linalg.solve(x.T @ x + penalty, x.T @ y)

    fitted = {worker: fit_subset(worker, sorted(measured)) for worker in WORKERS}
    errors = {worker: [] for worker in WORKERS}
    chat_errors = {worker: [] for worker in WORKERS}
    for held in folds:
        training = sorted(set(measured) - held)
        for worker in WORKERS:
            coefficients = fit_subset(worker, training)
            for key in held:
                error = float(np.dot(design(key, worker), coefficients) - actual(key, worker))
                errors[worker].append(error)
                if metadata[key]["cls"] == "chat":
                    chat_errors[worker].append(error)
    cv = {worker: {"mae_s": float(np.mean(np.abs(errors[worker]))),
                   "absolute_p95_s": p95(abs(value) for value in errors[worker]),
                   "chat_mae_s": float(np.mean(np.abs(chat_errors[worker]))),
                   "chat_absolute_p95_s": p95(abs(value) for value in chat_errors[worker])}
          for worker in WORKERS}
    return fitted, hardware, cv


def estimate_missing(coefficients, metadata, output, worker):
    prompt = metadata["prompt_tokens"]
    x = (1., prompt / 512., output / 128., prompt * output / (512. * 128.))
    return max(.001, float(np.dot(x, coefficients[worker])))


def greedy_oracle(plan, service):
    """Feasible clairvoyant dispatch, one nonpreemptive FIFO slot per worker."""
    available = {worker: 0. for worker in WORKERS}
    rows = []
    for request in plan["requests"]:
        index, arrival = request["request_id"], request["arrival_s"]
        worker = min(WORKERS, key=lambda w: (max(available[w], arrival) + service[index][w], w))
        start = max(available[worker], arrival)
        finish = start + service[index][worker]
        available[worker] = finish
        rows.append({"endpoint": worker, "response_s": finish - arrival, "queue_s": start - arrival})
    return {"p95_s": p95(row["response_s"] for row in rows),
            "queue_p95_s": p95(row["queue_s"] for row in rows),
            "slo_25_fraction": sum(row["response_s"] <= 25. for row in rows) / len(rows),
            "routes": dict(Counter(row["endpoint"] for row in rows))}


def analyze(root, train_root, train_data, expanded_data):
    plan, policies = load(root)
    if hashlib.sha256((expanded_data / "pool.jsonl").read_bytes()).hexdigest() != plan["dataset_sha256"]:
        raise ValueError("The expanded workload data must match the frozen test plan")
    test_metadata = read_pool(expanded_data, "test")
    observed = defaultdict(lambda: defaultdict(list))
    by_request = defaultdict(list)
    for method, rows in policies.items():
        for row in rows:
            observed[row["request_id"]][row["endpoint"]].append(row)
            by_request[row["request_id"]].append(row)
    common_output = {index: int(median(row["output_tokens"] for row in rows))
                     for index, rows in by_request.items()}
    complete = [index for index in range(400) if len(observed[index]) == 3]
    observed_service = {index: {worker: median(normalized_service(row, common_output[index])
                                                 for row in rows)
                                for worker, rows in observed[index].items()} for index in range(400)}
    coefficients, hardware, predictor_cv = fit_missing(train_root, train_data)
    modeled = {}
    zero_filled = {}
    for request in plan["requests"]:
        index, key = request["request_id"], request["id"]
        modeled[index] = {w: observed_service[index].get(w, estimate_missing(
            coefficients, test_metadata[key], common_output[index], w)) for w in WORKERS}
        zero_filled[index] = {w: observed_service[index].get(w, 0.) for w in WORKERS}
    ect = policies["ect"]
    chat = [row for row in ect if test_metadata[row["workload"]]["cls"] == "chat"]
    top = sorted(ect, key=lambda row: row["turnaround_s"])[-20:]
    return {
        "interpretation": "Historical-test diagnostic; no subsequent policy may fit on these 400 outcomes and reuse this as a held-out comparison",
        "plan_sha256": hashlib.sha256((root / "plan.json").read_bytes()).hexdigest(),
        "test_dataset_sha256": plan["dataset_sha256"],
        "diagnostic_service_matrix_s": {str(index): modeled[index] for index in range(400)},
        "reference_output_tokens": {str(index): common_output[index] for index in range(400)},
        "assumptions": ["One whole request per CPU, one nonpreemptive FIFO slot, same output length per request across policies",
                        "Per-worker observed service is the median of repeated runs after normalizing decode to each request's median observed output tokens",
                        "Missing worker outcomes in modeled estimates use a ridge fit on the disjoint 334-request measured training set",
                        "Zero-filled floor gives unavailable worker outcomes zero seconds; this is an extreme optimistic bound, not a feasible schedule",
                        "Greedy oracle knows each request's complete modeled worker service vector before choosing but not future arrivals; it is feasible in the modeled simulator, not deployable"],
        "coverage": {"all_three": len(complete), "two": sum(len(v) == 2 for v in observed.values()),
                     "one": sum(len(v) == 1 for v in observed.values()),
                     "same_output_across_eight": sum(len({r["output_tokens"] for r in rows}) == 1
                                                      for rows in by_request.values())},
        "baseline": {"ect_p95_s": p95(row["turnaround_s"] for row in ect),
                     "goodserve_p95_s": p95(row["turnaround_s"] for row in policies["goodserve-dispatch"]),
                     "ect_selected_service_p95_s": p95(row["e2e_s"] - row["queue_s"] for row in ect),
                     "ect_queue_p95_s": p95(row["queue_s"] for row in ect),
                     "top_20_classes": dict(Counter(test_metadata[row["workload"]]["cls"] for row in top)),
                     "top_20_caps": dict(Counter(str(row["max_output_tokens"]) for row in top)),
                     "top_20_mean_queue_s": sum(row["queue_s"] for row in top) / len(top)},
        "ideal_no_queue": {
            "zero_filled_missing_p95_s": p95(min(row.values()) for row in zero_filled.values()),
            "known_all_three_subset_count": len(complete),
            "known_all_three_subset_p95_s": p95(min(observed_service[index].values()) for index in complete),
            "best_available_observed_p95_s": p95(min(row.values()) for row in observed_service.values()),
            "modeled_missing_p95_s": p95(min(row.values()) for row in modeled.values()),
        },
        "feasible_modeled_greedy_oracle": greedy_oracle(plan, modeled),
        "missing_predictor": {"coefficients": {w: coefficients[w].tolist() for w in WORKERS},
                              "hardware": hardware, "training_ids": len(set().union(*load_measurements(train_root)[1])),
                              "four_fold_errors": predictor_cv},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train-root", "train-data", "expanded-data", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args.root, args.train_root, args.train_data, args.expanded_data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({"baseline": result["baseline"], "ideal_no_queue": result["ideal_no_queue"],
           "feasible_modeled_greedy_oracle": result["feasible_modeled_greedy_oracle"]})


if __name__ == "__main__":
    main()
