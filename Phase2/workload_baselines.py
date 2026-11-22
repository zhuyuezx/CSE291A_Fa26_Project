"""Run paired policy baselines on the team's held-out text request pool."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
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
    models = {worker: Node(worker, profiles[worker]) for worker in endpoints}
    profile = {worker: {"url": url, "service_s": {}} for worker, url in endpoints.items()}
    trace, planned = [], []
    for i, (when, row) in enumerate(zip(times, samples)):
        workload = row["id"]
        cap = min(row["max_tokens"], args.generation_cap or row["max_tokens"])
        body = {"messages": row["messages"], "max_tokens": cap, "stream": True,
                "stream_options": {"include_usage": True}, "cache_prompt": False,
                "temperature": 0, "seed": 0}
        arrival = (when - times[0]) * scale
        trace.append((i, arrival, workload, body))
        planned.append({"request_id": i, "id": workload, "class": row["cls"], "source": row["source"],
                        "scorer": row["scorer"], "arrival_s": arrival, "prompt_tokens": row["prompt_tokens"],
                        "dataset_max_tokens": row["max_tokens"], "max_output_tokens": cap})
        for worker, model in models.items():
            # Use the team's initial output estimate and its measured single-request cost model.
            profile[worker]["service_s"][workload] = model.service_s(row["prompt_tokens"] + 15, 0, cap / 2)
    return trace, planned, profile


def distribution(values):
    values = sorted(values)
    if not values:
        return {metric: None for metric in ("mean", "p50", "p95", "p99", "max")}
    return {"mean": mean(values), "max": values[-1],
            **{f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)}}


def latency_metrics(records, deadline):
    ok = [row for row in records if row["ok"]]
    timely = sum(row["turnaround_s"] <= deadline for row in ok)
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
        "release_lag_s": distribution(row["release_lag_s"] for row in records),
        "router_decision_s": distribution(row["router_decision_s"] for row in records if "router_decision_s" in row),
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
    return {"overall": latency_metrics(records, deadline),
            "by_class": {kind: latency_metrics(rows, deadline) for kind, rows in sorted(by_class.items())},
            "by_worker": {worker: latency_metrics(rows, deadline) for worker, rows in sorted(by_worker.items())}}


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
    write_json(report, manifest)
    try:
        manifest["health"] = health_checks(endpoints)
        if not all(row["ok"] for row in manifest["health"].values()):
            raise RuntimeError("at least one endpoint failed its health check")
        order = list(args.policies)
        random.Random(f"{args.seed}:policy-order").shuffle(order)
        for policy in order:
            path = args.out_dir / f"{policy}.json"
            print(f"Replaying {len(trace)} held-out requests with {policy}", flush=True)
            replay_args = argparse.Namespace(**{**vars(args), "out": path, "match_trace_rate": True,
                                               "audit_routing": True,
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
    args = parser.parse_args()
    if (args.n < 2 or args.max_inflight < 1 or (args.generation_cap is not None and args.generation_cap < 1)
            or any(not math.isfinite(x) or x <= 0 for x in (args.rate, args.deadline, args.cv, args.client_read_timeout))):
        parser.error("require at least two requests and positive timing and generation settings")
    if args.classes and len(set(args.classes)) != len(args.classes):
        parser.error("workload classes must be distinct")
    if len(set(args.policies)) != len(args.policies):
        parser.error("baseline policies must be distinct")
    endpoints = endpoints_from(args.endpoint)
    if len(endpoints) < 2:
        parser.error("provide at least two profiled endpoints")
    run(args, endpoints)


if __name__ == "__main__":
    main()
