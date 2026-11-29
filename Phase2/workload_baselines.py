"""Run paired policy baselines on the team's held-out text request pool."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import sqlite3
from statistics import mean
import sys

from live_pilot import paired_comparison, replay
from online_experiment import endpoints_from, health_checks, write_json
from pilot import arrivals

sys.path.insert(0, str(Path(__file__).resolve().parent / "router"))
from nodemodel import Node


BASELINES = ("round-robin", "fifo", "ect")
ROOT = Path(__file__).resolve().parent


def load_workloads(data, mix, classes=None):
    pool_data = (data / "pool.jsonl").read_bytes()
    pool = [json.loads(line) for line in pool_data.splitlines() if line.strip()]
    weights = json.loads((data / "mixes.json").read_bytes())[mix]
    if classes:
        weights = {kind: weights[kind] for kind in classes}
    if any(not math.isfinite(w) or w <= 0 for w in weights.values()):
        raise ValueError("mix weights must be positive")
    return pool, weights, hashlib.sha256(pool_data).hexdigest()


def select(pool, weights, n, seed, cover, *, split="test"):
    groups = defaultdict(list)
    for row in pool:
        if row["split"] == split and row["cls"] in weights and row["messages"]:
            groups[row["cls"]].append(row)
    eligible = [kind for kind in weights if groups[kind]]
    unavailable = [kind for kind in weights if not groups[kind]]
    if not eligible or (cover and n < len(eligible)):
        raise ValueError("request count must cover selected single-turn classes")
    if sum(len(groups[kind]) for kind in eligible) < n:
        raise ValueError(f"requested more {split} items than are available")
    rng = random.Random(f"{seed}:items")
    for kind in eligible:
        rng.shuffle(groups[kind])
    samples = [groups[kind].pop() for kind in eligible] if cover else []
    while len(samples) < n:
        available = [kind for kind in eligible if groups[kind]]
        kind = rng.choices(available, weights=[weights[kind] for kind in available])[0]
        samples.append(groups[kind].pop())
    rng.shuffle(samples)
    return samples, unavailable


def prepare(args, endpoints, samples, profiles):
    times = arrivals(len(samples), args.rate, args.pattern, args.cv, random.Random(f"{args.seed}:arrivals"))
    scale = (len(times) - 1) / (args.rate * (times[-1] - times[0]))
    planned = []
    for i, (when, row) in enumerate(zip(times, samples)):
        workload = row["id"]
        cap = min(row["max_tokens"], args.generation_cap or row["max_tokens"])
        arrival = (when - times[0]) * scale
        planned.append({"request_id": i, "id": workload, "class": row["cls"], "source": row["source"],
                        "scorer": row["scorer"], "arrival_s": arrival, "prompt_tokens": row["prompt_tokens"],
                        "dataset_max_tokens": row["max_tokens"], "max_output_tokens": cap})
    trace, profile = trace_from_plan(endpoints, samples, profiles, planned)
    return trace, planned, profile


def trace_from_plan(endpoints, samples, profiles, planned):
    models = {worker: Node(worker, profiles[worker]) for worker in endpoints}
    profile = {worker: {"url": url, "service_s": {}} for worker, url in endpoints.items()}
    trace = []
    for row, request in zip(samples, planned):
        cap = request["max_output_tokens"]
        body = {"messages": row["messages"], "max_tokens": cap, "stream": True,
                "stream_options": {"include_usage": True}, "cache_prompt": False,
                "temperature": 0, "seed": 0}
        trace.append((request["request_id"], request["arrival_s"], row["id"], body))
        for worker, model in models.items():
            # Use the team's initial output estimate and its measured single-request cost model.
            profile[worker]["service_s"][row["id"]] = model.service_s(row["prompt_tokens"] + 15, 0, cap / 2)
    return trace, profile


def distribution(values):
    values = sorted(values)
    if not values:
        return {metric: None for metric in ("mean", "p50", "p95", "p99", "max")}
    return {"mean": mean(values), "max": values[-1],
            **{f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)}}


def latency_metrics(records, deadline, *, duration=None):
    ok = [row for row in records if row["ok"]]
    timely = sum(row["turnaround_s"] <= deadline for row in ok)
    if duration is None:
        duration = max(row["arrival_s"] + row["turnaround_s"] for row in records) - records[0]["arrival_s"]
    metrics = {
        "attempts": len(records), "successful": len(ok), "within_deadline": timely,
        "success_rate": len(ok) / len(records), "deadline_fraction": timely / len(records),
        "wall_s": duration, "throughput_rps": len(ok) / duration,
        "goodput_rps": timely / duration,
        "turnaround_s": distribution(row["turnaround_s"] for row in ok),
        "queue_s": distribution(row["queue_s"] for row in ok if "queue_s" in row),
        "scheduled_ttft_s": distribution(row["release_lag_s"] + row["ttft_s"] for row in ok),
        "inter_token_s": distribution((row["e2e_s"] - row["ttft_s"]) / (row["output_tokens"] - 1)
                                      for row in ok if row["output_tokens"] > 1),
        "prefill_ms": distribution(row["prefill_ms"] for row in ok if "prefill_ms" in row),
        "decode_ms": distribution(row["decode_ms"] for row in ok if "decode_ms" in row),
        "release_lag_s": distribution(row["release_lag_s"] for row in records),
        "router_decision_s": distribution(row["router_decision_s"] for row in records if "router_decision_s" in row),
        "router_dispatch_s": distribution(row["router_dispatch_s"] for row in records if "router_dispatch_s" in row),
        "input_tokens": distribution(row["prompt_tokens"] for row in ok),
        "output_tokens": distribution(row["output_tokens"] for row in ok),
        "output_tokens_per_s": sum(row["output_tokens"] for row in ok) / duration,
        "finish_reasons": dict(Counter(row.get("finish_reason", "unknown") for row in ok)),
        "errors": dict(Counter(row.get("error_kind", "unknown") for row in records if not row["ok"])),
    }
    return metrics


def detailed_metrics(records, planned, deadline):
    kinds = {item["request_id"]: item["class"] for item in planned}
    by_class = defaultdict(list)
    by_worker = defaultdict(list)
    for row in records:
        by_class[kinds[row["request_id"]]].append(row)
        by_worker[row.get("endpoint") or "unassigned"].append(row)
    overall = latency_metrics(records, deadline)
    duration = overall["wall_s"]
    return {"overall": overall,
            "by_class": {kind: latency_metrics(rows, deadline, duration=duration)
                         for kind, rows in sorted(by_class.items())},
            "by_worker": {worker: latency_metrics(rows, deadline, duration=duration)
                          for worker, rows in sorted(by_worker.items())}}


def run(args, endpoints):
    pool, weights, digest = load_workloads(args.data, args.mix, args.classes)
    samples, unavailable = select(pool, weights, args.n, args.seed, args.cover_classes)
    profiles = json.loads(args.profiles.read_bytes())
    trace, planned, profile = prepare(args, endpoints, samples, profiles)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.out_dir / "trace-plan.json", planned)
    report = args.out_dir / "summary.json"
    manifest = {"status": "running", "dataset_sha256": digest,
                "dataset_rows": len(pool), "split": "test", "mix": args.mix, "seed": args.seed,
                "rate": args.rate, "pattern": args.pattern, "generation_cap": args.generation_cap,
                "client_read_timeout_s": args.client_read_timeout,
                "planned_replays": list(args.policies), "planned_requests_per_policy": len(trace),
                "planned_arrival_span_s": planned[-1]["arrival_s"] - planned[0]["arrival_s"],
                "excluded_classes": unavailable, "classes": dict(Counter(row["class"] for row in planned)),
                "runs": [], "comparisons": []}
    if args.plan_only:
        manifest["status"] = "planned"
        write_json(report, manifest)
        return
    run_policies(args, endpoints, trace, planned, profile, manifest)


def run_policies(args, endpoints, trace, planned, profile, manifest):
    report = args.out_dir / "summary.json"
    write_json(report, manifest)
    metadata = {row["request_id"]: {"class": row["class"], "source": row["source"],
                                    "planned_prompt_tokens": row["prompt_tokens"],
                                    "dataset_max_tokens": row["dataset_max_tokens"]} for row in planned}
    try:
        manifest["health"] = health_checks(endpoints)
        if not all(row["ok"] for row in manifest["health"].values()):
            raise RuntimeError("at least one endpoint failed its health check")
        order = list(args.policies)
        random.Random(f"{args.seed}:policy-order:{manifest.get('start', '')}" if "start" in manifest
                      else f"{args.seed}:policy-order").shuffle(order)
        for policy in order:
            path = args.out_dir / f"{policy}.json"
            print(f"Replaying {len(trace)} held-out requests with {policy}", flush=True)
            replay_args = argparse.Namespace(**{**vars(args), "out": path, "match_trace_rate": True,
                                               "audit_routing": True,
                                               "request_metadata": {
                                                   index: {**fields, "policy": policy, "block_start": manifest.get("start")}
                                                   for index, fields in metadata.items()
                                               },
                                               "progress_path": path.with_suffix(".progress.jsonl")})
            summary, states = replay(replay_args, trace, profile, policy)
            audit = path.with_suffix(".routing.json")
            write_json(audit, states)
            records = json.loads(path.read_bytes())["requests"]
            completed = [row for row in records if row["ok"]]
            metrics = detailed_metrics(records, planned, args.deadline)
            manifest["runs"].append(dict(summary, policy=policy, repeat=0, trace_file=path.name,
                                         routing_audit_file=audit.name,
                                         metrics=metrics,
                                         mean_turnaround_s=mean(row["turnaround_s"] for row in completed) if completed else None,
                                         token_limit_finishes=sum(row.get("finish_reason") == "length" for row in completed)))
            write_json(report, manifest)
            if not summary["router_drained"]:
                raise RuntimeError(f"router did not drain after {policy}")
        for first, second in combinations(manifest["runs"], 2):
            manifest["comparisons"].append(paired_comparison(args.out_dir, first, second))
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="aborted", error=str(exc) or type(exc).__name__)
        write_json(report, manifest)
        raise
    manifest["status"] = "complete"
    write_json(report, manifest)


def frozen_plan(args, by_id, dataset_digest):
    raw = args.trace_plan.read_bytes()
    planned = json.loads(raw)
    sidecar = args.trace_plan.with_name("summary.json")
    if sidecar.exists():
        fingerprint = json.loads(sidecar.read_bytes()).get("dataset_sha256")
        if fingerprint is not None and fingerprint != dataset_digest:
            raise ValueError("trace plan was created from a different dataset")
    seen = set()
    previous = 0.0
    for index, request in enumerate(planned):
        item = by_id[request["id"]]
        arrival = request["arrival_s"]
        if (request["request_id"] != index or item["id"] in seen or item["split"] != "test"
                or not item["messages"] or request["class"] != item["cls"] or request["source"] != item["source"]
                or request["prompt_tokens"] != item["prompt_tokens"]
                or request["dataset_max_tokens"] != item["max_tokens"]
                or not 0 < request["max_output_tokens"] <= item["max_tokens"]
                or not math.isfinite(arrival) or arrival < previous):
            raise ValueError(f"invalid held-out trace entry at index {index}")
        seen.add(item["id"])
        previous = arrival
    if args.n > len(planned):
        raise ValueError(f"the frozen plan has only {len(planned)} requests")
    if len(planned) > 1:
        span = planned[-1]["arrival_s"] - planned[0]["arrival_s"]
        if span <= 0 or not math.isclose((len(planned) - 1) / span, args.rate):
            raise ValueError("--rate must match the rate recorded in the frozen arrival times")
    return planned, hashlib.sha256(raw).hexdigest()


def completed_blocks(root):
    blocks = []
    for path in root.glob("block-*/summary.json"):
        report = json.loads(path.read_bytes())
        if report["status"] == "complete":
            blocks.append((path.parent, report))
    blocks.sort(key=lambda block: block[1]["start"])
    last = 0
    for _, report in blocks:
        if report["start"] != last or report["stop"] <= last:
            raise ValueError("completed blocks overlap or contain a gap")
        last = report["stop"]
    return blocks, last


def cumulative_summary(root, planned, config, target, status):
    blocks, stop = completed_blocks(root)
    metrics = {}
    for policy in config["policies"]:
        records = []
        elapsed = 0.0
        for directory, block in blocks:
            entry = next(row for row in block["runs"] if row["policy"] == policy)
            rows = json.loads((directory / entry["trace_file"]).read_bytes())["requests"]
            expected = planned[block["start"]:block["stop"]]
            if [(row["request_id"], row["workload"]) for row in rows] != [
                    (row["request_id"], row["id"]) for row in expected]:
                raise ValueError(f"saved records do not match the frozen plan in {directory.name}")
            records.extend(dict(row, arrival_s=row["arrival_s"] + elapsed) for row in rows)
            elapsed += entry["metrics"]["overall"]["wall_s"]
        if records:
            metrics[policy] = detailed_metrics(records, planned[:stop], config["deadline_s"])
    write_json(root / "summary.json", {"status": status, "target": target, "plan_requests": len(planned),
                                      "completed_per_policy": stop, "settings": config, "metrics": metrics,
                                      "blocks": [directory.name for directory, _ in blocks]})
    return stop


def run_resumable(args, endpoints):
    pool, _, digest = load_workloads(args.data, args.mix)
    by_id = {row["id"]: row for row in pool}
    planned, plan_digest = frozen_plan(args, by_id, digest)
    raw_profiles = args.profiles.read_bytes()
    profiles = json.loads(raw_profiles)
    config = {"dataset_sha256": digest, "trace_sha256": plan_digest,
              "profile_sha256": hashlib.sha256(raw_profiles).hexdigest(),
              "endpoints": [[name, url] for name, url in endpoints.items()], "policies": args.policies,
              "block_size": args.block_size, "deadline_s": args.deadline, "offered_rps": args.rate,
              "client_read_timeout_s": args.client_read_timeout, "max_inflight": args.max_inflight,
              "policy_order_seed": args.seed, "schema": 1}
    root = args.out_dir
    root.mkdir(parents=True, exist_ok=True)
    # The SQLite write lock is released even if the runner exits unexpectedly.
    with closing(sqlite3.connect(root / "runner.sqlite", timeout=0)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        config_path = root / "resume-config.json"
        if config_path.exists():
            if json.loads(config_path.read_bytes()) != config:
                raise ValueError("resume settings differ from the saved experiment")
        else:
            if (root / "summary.json").exists():
                raise ValueError("use a fresh output directory for resumable replay")
            write_json(config_path, config)
        _, start = completed_blocks(root)
        if start > args.n:
            raise ValueError(f"the experiment already contains {start} requests per policy")
        if args.plan_only:
            write_json(root / "planned-prefix.json", planned[:args.n])
            cumulative_summary(root, planned, config, args.n, "planned" if start < args.n else "complete")
            return
        cumulative_summary(root, planned, config, args.n, "running")
        try:
            while start < args.n:
                stop = min(args.n, ((start // args.block_size) + 1) * args.block_size)
                stem = f"block-{start:06d}-{stop:06d}"
                attempt = max((int(path.name.rsplit("-", 1)[1]) for path in root.glob(f"{stem}-*")), default=0) + 1
                directory = root / f"{stem}-{attempt:03d}"
                directory.mkdir()
                offset = planned[start]["arrival_s"]
                requests = [dict(row, arrival_s=row["arrival_s"] - offset) for row in planned[start:stop]]
                samples = [by_id[row["id"]] for row in requests]
                trace, profile = trace_from_plan(endpoints, samples, profiles, requests)
                write_json(directory / "trace-plan.json", requests)
                block = argparse.Namespace(**{**vars(args), "n": len(trace), "out_dir": directory})
                run_policies(block, endpoints, trace, requests, profile, {
                    "status": "running", "start": start, "stop": stop, "runs": [], "comparisons": [],
                })
                start = cumulative_summary(root, planned, config, args.n, "running")
        except (Exception, KeyboardInterrupt):
            cumulative_summary(root, planned, config, args.n, "paused")
            raise
        cumulative_summary(root, planned, config, args.n, "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", action="append", required=True, metavar="C1=http://IP:PORT")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "workloads")
    parser.add_argument("--profiles", type=Path, default=ROOT / "router" / "profiles.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mix", default="rag-enterprise")
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--cover-classes", action="store_true")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--generation-cap", type=int, help="optional cap for a short protocol pilot")
    parser.add_argument("--pattern", choices=("poisson", "bursty"), default="bursty")
    parser.add_argument("--cv", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-inflight", type=int, default=32)
    parser.add_argument("--client-read-timeout", type=float, default=180,
                        help="seconds waiting for response data, independent of the SLO deadline")
    parser.add_argument("--policies", nargs="+", choices=BASELINES, default=list(BASELINES))
    parser.add_argument("--plan-only", action="store_true", help="write the trace plan without contacting endpoints")
    parser.add_argument("--trace-plan", type=Path, help="resume a prefix of this previously saved plan")
    parser.add_argument("--block-size", type=int, default=100, help="resumable requests per paired block")
    args = parser.parse_args()
    if (args.n < (1 if args.trace_plan else 2) or min(args.max_inflight, args.block_size) < 1
            or (args.generation_cap is not None and args.generation_cap < 1)
            or any(not math.isfinite(x) or x <= 0 for x in (args.rate, args.deadline, args.cv, args.client_read_timeout))):
        parser.error("require at least two requests and positive timing and generation settings")
    if args.classes and len(set(args.classes)) != len(args.classes):
        parser.error("workload classes must be distinct")
    if len(set(args.policies)) != len(args.policies):
        parser.error("baseline policies must be distinct")
    endpoints = endpoints_from(args.endpoint)
    if len(endpoints) < 2:
        parser.error("provide at least two profiled endpoints")
    if args.trace_plan:
        if args.generation_cap is not None:
            parser.error("the frozen trace plan already specifies output budgets")
        run_resumable(args, endpoints)
    else:
        run(args, endpoints)


if __name__ == "__main__":
    main()
