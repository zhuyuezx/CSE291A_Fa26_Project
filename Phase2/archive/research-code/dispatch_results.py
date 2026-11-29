"""Verify and summarize the matched 400-request CPU comparison."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from dispatch_benchmark import BASELINES, COUNT, WORKERS
from dispatch_live_candidate import POLICIES
from queue_aware_prior import GENERATION, read
from workload_baselines import latency_metrics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_metrics(directory, plan, deadline):
    result = read(directory / "result.json")
    attempt = result["attempt"]
    if result["policy"] != directory.name or not (attempt.startswith("attempt-") and attempt[8:].isdigit()):
        raise ValueError(f"Invalid policy result in {directory}")
    path = directory / attempt
    rows = read(path / "requests.json")["requests"]
    with (path / "requests.progress.jsonl").open(encoding="utf-8") as stream:
        if list(map(json.loads, stream)) != rows:
            raise ValueError(f"Journal differs from completed replay in {directory}")

    audit = read(path / "routing.json")
    routes = {int(row["request_id"]): (row["workload"], row["endpoint"]) for row in audit}
    if len(routes) != len(audit) or not set(routes) <= set(range(COUNT)):
        raise ValueError(f"Repeated or unknown request in routing audit for {directory}")
    for expected, actual in zip(plan["requests"], rows, strict=True):
        if (expected["request_id"], expected["id"], expected["arrival_s"], expected["max_tokens"]) != (
                actual["request_id"], actual["workload"], actual["arrival_s"], actual["max_output_tokens"]):
            raise ValueError(f"Replay differs from frozen trace in {directory}")
        if actual["ok"]:
            route = (actual["workload"], actual["endpoint"])
            decision = actual["router_decision_s"]
            if route[1] not in WORKERS or routes.get(actual["request_id"]) != route or not (
                    math.isfinite(decision) and decision >= 0):
                raise ValueError(f"Successful request has an invalid route or decision time in {directory}")
    metrics = latency_metrics(rows, deadline)
    if result["overall"] != metrics:
        raise ValueError(f"Aggregate metrics disagree with raw logs in {directory}")
    return metrics, rows


def paired_intervals(requests):
    # Reuse the same contiguous blocks for each policy to retain pairing by request.
    size = 40
    rng = np.random.default_rng(2411)
    starts = rng.integers(COUNT, size=(2000, COUNT // size, 1))
    sample = ((starts + np.arange(size)) % COUNT).reshape(-1, COUNT)
    rank = math.ceil(.95 * COUNT) - 1
    p95s = {}
    for policy, rows in requests.items():
        if all(row["ok"] for row in rows):
            timings = np.asarray([(r["turnaround_s"], 1e6 * r["router_decision_s"]) for r in rows])
            p95s[policy] = np.partition(timings[sample], rank, axis=1)[:, rank]
    for candidate in POLICIES:
        for baseline in ("ect", "goodserve-dispatch"):
            if candidate in p95s and baseline in p95s:
                bounds = np.quantile(p95s[candidate] - p95s[baseline], [.025, .975], axis=0)
                yield candidate, baseline, bounds[:, 0], bounds[:, 1]


def report(root, data):
    plan = read(root / "plan.json")
    baseline = read(root / "results" / "experiment.json")
    candidate = read(root / "candidate-results" / "experiment.json")
    fingerprints = baseline["templates_sha256"]
    if (baseline["plan"] != plan or len(plan["requests"]) != COUNT
            or len({row["id"] for row in plan["requests"]}) != COUNT
            or baseline["generation"] != GENERATION or set(fingerprints) != set(WORKERS)
            or len(set(fingerprints.values())) != 1 or set(baseline["deployment"]) != set(WORKERS)
            or baseline["models_sha256"] != digest(root / "baseline-models.json")
            or candidate != baseline | {"candidate_models_sha256": digest(root / "candidate-models.json")}):
        raise ValueError("The eight policies do not share the frozen matched-generation protocol")

    pool = data / "pool.jsonl"
    if plan["dataset_sha256"] != digest(pool):
        raise ValueError("The supplied dataset differs from the frozen trace")
    with pool.open(encoding="utf-8") as stream:
        boolq = {row["id"]: row["reference"] for row in map(json.loads, stream) if row["source"] == "google/boolq"}
    lines = ["# Matched three-CPU dispatch comparison", "",
             "All eight policies replayed the same 400 requests with explicit generation settings and identical prompt templates.",
             "Latency percentiles include successful streams. The SLO denominator includes every attempted request.", "",
             "| Policy | Failed | End-to-end p95 (s) | SLO | Throughput (req/s) | Decision p95 (µs) | Mean output tokens | BoolQ exact |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]

    def number(value, scale=1, places=2):
        return "—" if value is None else f"{value * scale:.{places}f}"

    measurements = []
    requests = {}
    for channel, policies in (("results", BASELINES), ("candidate-results", POLICIES)):
        for policy in policies:
            metrics, rows = verified_metrics(root / channel / policy, plan, baseline["deadline"])
            requests[policy] = rows
            attempts = [row for row in rows if row["workload"] in boolq]
            score = sum(row.get("response_text", "").strip().casefold().rstrip(".!?").strip()
                        in boolq[row["workload"]] for row in attempts)
            failed = COUNT - metrics["successful"]
            p95 = metrics["turnaround_s"]["p95"]
            measurements.append((policy, failed, p95))
            cells = [policy, str(failed), number(p95), f'{metrics["deadline_fraction"]:.2%}',
                     number(metrics["throughput_rps"], places=3), number(metrics["router_decision_s"]["p95"], 1e6, 1),
                     number(metrics["output_tokens"]["mean"], places=1), f"{score}/{len(attempts)}"]
            lines.append("| " + " | ".join(cells) + " |")
    policy, failed, p95 = min(measurements, key=lambda row: (row[1], math.inf if row[2] is None else row[2]))
    if p95 is not None:
        lines.extend(("", f"{policy} had the lowest p95 among policies with the fewest failed streams "
                      f"({failed} failures, p95 {number(p95)} seconds)."))
    lines.extend(("", "The result is specific to this fleet, model, and arrival trace."))
    intervals = list(paired_intervals(requests))
    if intervals:
        lines.extend(("", "## Sensitivity to bursts within this trace", "",
                      "Paired 95% resampling intervals for candidate minus baseline. Each resample draws ten contiguous circular blocks of 40 requests. Every displayed policy pair completed all 400 requests. Across-run variation remains unmeasured.", "",
                      "| Candidate | Baseline | End-to-end p95 difference (s) | Decision p95 difference (µs) |",
                      "|---|---|---:|---:|"))
        for candidate, baseline, length, decision in intervals:
            lines.append(f"| {candidate} | {baseline} | [{length[0]:.2f}, {length[1]:.2f}] | [{decision[0]:.1f}, {decision[1]:.1f}] |")
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    report(args.out, args.data)
