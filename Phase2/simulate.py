"""Replay whole-request routing with separate estimated and true FIFO queues."""

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from statistics import mean, median


@dataclass(frozen=True)
class Request:
    arrival_s: float
    workload: str


@dataclass(frozen=True)
class Job:
    start_s: float
    finish_s: float
    workload: str


def remaining_work(queued, estimates):
    return sum(max(0.0, estimates[workload] - elapsed) for workload, elapsed in queued)


def replay(requests, realized, estimates, policy="ect", force_first=None, *, capture_state=False):
    """Use completions for queue observation. Only the oracle sees future service."""
    if not requests or len(requests) != len(realized) or not estimates:
        raise ValueError("replay requires a nonempty trace, service samples and endpoints")
    endpoints = tuple(estimates)
    if not callable(policy) and policy not in {*endpoints, "ect", "oracle", "round-robin", "fifo", "least-outstanding"}:
        raise ValueError(f"unknown policy {policy!r}")
    queues = {name: deque() for name in endpoints}
    rows = []
    previous = 0.0
    for index, (request, actual) in enumerate(zip(requests, realized)):
        now = request.arrival_s
        if not math.isfinite(now) or now < previous:
            raise ValueError("arrivals must be finite, nonnegative and nondecreasing")
        previous = now
        predicted = {name: estimates[name][request.workload] for name in endpoints}
        if any(not math.isfinite(s) or s <= 0
               for s in (*predicted.values(), *(actual[name] for name in endpoints))):
            raise ValueError("service times must be finite and positive")
        estimated_completion = {}
        actual_completion = {}
        queue_state = {}
        for name, queue in queues.items():
            while queue and queue[0].finish_s <= now:
                queue.popleft()
            queued = tuple((job.workload, max(0.0, now - job.start_s)) for job in queue)
            work = remaining_work(queued, estimates[name])
            queue_state[name] = queued
            if queue:
                actual_wait = queue[-1].finish_s - now
            else:
                actual_wait = 0.0
            estimated_completion[name] = work + predicted[name]
            actual_completion[name] = actual_wait + actual[name]

        if index == 0 and force_first is not None:
            winner = force_first
        elif policy == "ect":
            winner = min(endpoints, key=estimated_completion.get)
        elif policy == "oracle":
            winner = min(endpoints, key=actual_completion.get)
        elif policy == "round-robin":
            winner = endpoints[index % len(endpoints)]
        elif policy == "fifo":
            winner = min(endpoints, key=lambda name: queues[name][-1].finish_s if queues[name] else now)
        elif policy == "least-outstanding":
            winner = min(endpoints, key=lambda name: len(queues[name]))
        elif callable(policy):
            winner = policy(request, estimated_completion, predicted)
        else:
            winner = policy

        completion = actual_completion[winner]
        wait = completion - actual[winner]
        queues[winner].append(Job(now + wait, now + completion, request.workload))
        rows.append({
            "request_id": index,
            "arrival_s": now,
            "workload": request.workload,
            "endpoint": winner,
            "queue_s": wait,
            "service_s": actual[winner],
            "e2e_s": completion,
            "estimated_completion_s": estimated_completion,
            "fixed_state_regret_s": completion - min(actual_completion.values()),
        })
        if capture_state:
            rows[-1]["queue_state"] = queue_state
            rows[-1]["actual_completion_s"] = actual_completion
    return rows


def summarize(rows, deadline_s):
    latency = sorted(row["e2e_s"] for row in rows)
    first = rows[0]["arrival_s"]
    last = max(row["arrival_s"] + row["e2e_s"] for row in rows)
    metrics = {
        "requests": len(rows),
        "p95_e2e_s": latency[math.ceil(0.95 * len(latency)) - 1],
        "mean_e2e_s": mean(latency),
        "throughput_rps": len(rows) / (last - first),
        "deadline_s": deadline_s,
        "deadline_fraction": sum(s <= deadline_s for s in latency) / len(rows),
    }
    regrets = [row["fixed_state_regret_s"] for row in rows if "fixed_state_regret_s" in row]
    if regrets:
        metrics["mean_fixed_state_regret_s"] = mean(regrets)
        metrics["nonoptimal_dispatches"] = sum(regret > 1e-9 for regret in regrets)
    return metrics


def run(profile, trace, seed, deadline_s):
    workloads = {request.workload for request in trace}
    if len(profile) < 2 or not workloads:
        raise ValueError("expected at least two endpoints and one request")
    sparse, dense, heldout = {}, {}, {}
    for name, endpoint in profile.items():
        sparse[name], dense[name], heldout[name] = {}, {}, {}
        for workload in sorted(workloads):
            samples = endpoint["samples"][workload]
            durations = [row["e2e_s"] for row in samples if row["ok"]]
            if len(durations) < 3:
                raise ValueError(f"{name}/{workload} needs at least three successful samples")
            if any(not math.isfinite(s) or s <= 0 for s in durations):
                raise ValueError(f"{name}/{workload} contains an invalid service duration")
            cut = max(2, len(durations) * 2 // 3)
            sparse[name][workload] = durations[0]
            dense[name][workload] = median(durations[:cut])
            heldout[name][workload] = durations[cut:]

    rng = random.Random(seed)
    realized = [{
        name: rng.choice(heldout[name][request.workload]) for name in profile
    } for request in trace]
    runs = {}
    for label, estimates, policy in (
        ("sparse-ect", sparse, "ect"),
        ("dense-ect", dense, "ect"),
        ("round-robin", dense, "round-robin"),
        ("fifo", dense, "fifo"),
        ("least-outstanding", dense, "least-outstanding"),
        ("oracle-ect", dense, "oracle"),
    ):
        rows = replay(trace, realized, estimates, policy)
        runs[label] = {"summary": summarize(rows, deadline_s), "requests": rows}
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deadline", type=float, default=10.0)
    parser.add_argument("--replica", action="append", default=[], metavar="NEW=SOURCE")
    args = parser.parse_args()
    if not math.isfinite(args.deadline) or args.deadline <= 0:
        parser.error("deadline must be finite and positive")
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    replicas = {}
    measured = set(profile)
    for replica in args.replica:
        name, sep, source = replica.partition("=")
        if not sep or not name or name in profile or source not in measured:
            parser.error("each replica requires a new name and a measured source endpoint")
        profile[name] = profile[source]
        replicas[name] = source
    trace_rows = json.loads(args.trace.read_text(encoding="utf-8"))["requests"]
    trace = [Request(row["arrival_s"], row["workload"]) for row in trace_rows]
    runs = run(profile, trace, args.seed, args.deadline)
    output = {"profile": str(args.profile), "trace": str(args.trace), "seed": args.seed,
              "synthetic_replicas": replicas, "policies": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for label, data in runs.items():
        print(label, json.dumps(data["summary"]))


if __name__ == "__main__":
    main()
