"""Collect matched train-only CPU measurements and fit a shared Bayesian prior."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from statistics import mean, median
from time import time_ns

import numpy as np

from continual_routing import FEATURES, ModelRouter
from live_pilot import replay
from online_experiment import endpoints_from, health_checks, write_json
from workload_baselines import ROOT, load_workloads, select


PHASES = ("idle", "moderate", "burst")
NORMALIZED_FEATURES = ("intercept", "prefill_s", "decode_budget_s", "outstanding",
                       "queued_prefill_s", "queued_decode_budget_s", "active_elapsed_s", "active")


class PriorCollector(ModelRouter):
    def observe(self, name, job, completed_at):
        if job.context is not None:
            self.collect({"worker": name, "workload": job.workload, "raw_features": job.context.features,
                          "latency_s": completed_at - job.context.arrived_at})


def calibration(paths):
    profiles = {}
    for path in paths:
        for worker, evidence in json.loads(path.read_bytes())["endpoints"].items():
            probes = evidence["samples"]
            counts = Counter((p["target_input_tokens"], p["target_output_tokens"]) for p in probes)
            if (worker in profiles or set(counts) != {(128, 32), (128, 128), (1024, 32), (1024, 128)}
                    or set(counts.values()) != {2}
                    or any(not p["ok"] or p["output_tokens"] != p["target_output_tokens"]
                           or min(p["prefill_ms"], p["decode_ms"], p["prompt_tokens"]) <= 0 for p in probes)):
                raise ValueError(f"Invalid or repeated anchor grid for {worker}")
            profiles[worker] = {
                "prefill_tps": median(1000 * p["prompt_tokens"] / p["prefill_ms"] for p in probes),
                "decode_tps": median(1000 * p["output_tokens"] / p["decode_ms"] for p in probes),
                "health_rtt_s": median(evidence["health_rtt_s"]),
            }
    return profiles


def quick_calibration(path, worker="C4"):
    """Estimate one new worker from one fixed short prefill/decode probe.

    The scored join reuses this single acquired estimate for every policy.
    Existing three-worker profiles still come from the matched full grid.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(data.get("endpoints", {})) != {worker}:
        raise ValueError("Quick anchor must describe exactly the joining worker")
    evidence = data["endpoints"][worker]
    probes = evidence.get("samples", [])
    if len(probes) != 1:
        raise ValueError("Quick anchor requires exactly one probe")
    probe = probes[0]
    if ((probe.get("target_input_tokens"), probe.get("target_output_tokens")) != (128, 32)
            or probe.get("prompt_seed") != 0 or not probe.get("ok")
            or probe.get("output_tokens") != 32
            or any(not isinstance(probe.get(key), (int, float))
                   or not math.isfinite(probe[key]) or probe[key] <= 0 for key in
                   ("prompt_tokens", "prefill_ms", "decode_ms", "e2e_s"))):
        raise ValueError("Quick anchor probe is incomplete or has the wrong shape")
    rtt = evidence.get("health_rtt_s", [])
    if len(rtt) < 3 or any(not isinstance(value, (int, float))
                           or not math.isfinite(value) or value <= 0
                           for value in rtt):
        raise ValueError("Quick anchor needs at least three healthy round trips")
    return {"prefill_tps": 1000 * probe["prompt_tokens"] / probe["prefill_ms"],
            "decode_tps": 1000 * probe["output_tokens"] / probe["decode_ms"],
            "health_rtt_s": median(rtt)}


def normalize(x, profile):
    intercept, inputs, outputs, outstanding, queued_inputs, queued_outputs, elapsed, active = x
    prefill, decode = 1024 / profile["prefill_tps"], 128 / profile["decode_tps"]
    return (intercept, inputs * prefill, outputs * decode, outstanding, queued_inputs * prefill,
            queued_outputs * decode, elapsed * 10, active)


def fit(observations, global_precision, device_precision, feature_count=len(NORMALIZED_FEATURES), center=None):
    """Joint Gaussian posterior with a shared coefficient vector and shrunk worker offsets."""
    workers = tuple(sorted(observations))
    width = feature_count
    precision = np.diag(np.repeat([global_precision] + [device_precision] * len(workers), width))
    target = np.zeros(len(precision))
    if center is not None:
        target[:width] = global_precision * np.asarray(center)
    for index, worker in enumerate(workers, start=1):
        rows = observations[worker]
        features = np.asarray([r["features"] for r in rows])
        design = np.zeros((len(rows), len(precision)))
        design[:, :width] = features
        design[:, index * width:(index + 1) * width] = features
        weight = min(map(len, observations.values())) / len(rows)
        precision += weight * design.T @ design
        target += weight * design.T @ np.asarray([r["latency_s"] for r in rows])
    shared, *offsets = np.linalg.solve(precision, target).reshape(-1, width)
    return {"workers": workers, "shared": shared.tolist(),
            "device_offsets": {w: x.tolist() for w, x in zip(workers, offsets)},
            "coefficients": {w: (shared + x).tolist() for w, x in zip(workers, offsets)},
            "precision": precision.tolist(), "target": target.tolist()}


def phase_trace(rows, phase, rate):
    if phase == "idle":
        times = [0] * len(rows)
    elif phase == "moderate":
        times = [i / rate for i in range(len(rows))]
    else:
        last = len(rows) - 1
        spacing = ((last / rate - (last % 4) * .001) / max(1, last // 4))
        times = [(i // 4) * spacing + (i % 4) * .001 for i in range(len(rows))]
    return [(i, arrival, row["id"],
             {"messages": row["messages"], "max_tokens": row["max_tokens"], "stream": True,
              "stream_options": {"include_usage": True}, "cache_prompt": False,
              "temperature": 0, "seed": 0})
            for i, (arrival, row) in enumerate(zip(times, rows))]


def collect_worker(out, worker, url, phases, hardware, seed):
    records = []
    idle_latency = None
    for phase, rows in phases.items():
        path = out / f"{worker}-{phase}.json"
        if path.exists():
            saved = json.loads(path.read_bytes())
        else:
            rate = 0 if phase == "idle" else 0.8 / idle_latency
            trace = phase_trace(rows, phase, rate)
            workloads = {r["id"]: (r["prompt_tokens"], r["max_tokens"]) for r in rows}
            profile = {worker: {"url": url, "service_s": {
                request: inputs / hardware["prefill_tps"] + budget / hardware["decode_tps"]
                for request, (inputs, budget) in workloads.items()}}}
            observations = []
            router = PriorCollector(profile, worker, workloads, collect=observations.append)
            args = argparse.Namespace(n=len(rows), rate=rate, seed=seed, pattern=phase, deadline=25, mix=None,
                                      audit_routing=False, max_inflight=1 if phase == "idle" else len(rows),
                                      client_read_timeout=600, out=out / f"{worker}-{phase}.requests.json",
                                      progress_path=out / f"{worker}-{phase}.{time_ns()}.progress.jsonl")
            summary, _ = replay(args, trace, profile, worker, router)
            by_id = {row["id"]: row for row in rows}
            for row in observations:
                item = by_id[row["workload"]]
                row.update(features=normalize(row["raw_features"], hardware), workload_class=item["cls"], phase=phase)
            saved = {"rate": rate, "summary": summary, "observations": observations}
            write_json(path, saved)
        observations = saved["observations"]
        backlogged = sum(row["raw_features"][3] > 0 for row in observations)
        print(f"{worker} {phase}: {len(observations)}/{len(rows)} completed, {backlogged} with a queue", flush=True)
        if (not saved["summary"]["router_drained"] or len(observations) != len(rows)
                or {row["workload"] for row in observations} != {row["id"] for row in rows}
                or (backlogged == 0 and phase == "burst")):
            raise RuntimeError(f"{worker} {phase} lacks required coverage; see {path}")
        if phase == "idle":
            idle_latency = mean(row["latency_s"] for row in observations)
        records.extend(observations)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, action="append", required=True)
    parser.add_argument("--endpoint", action="append", required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "workloads")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--per-phase", type=int, default=32)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    if args.per_phase < 4:
        parser.error("--per-phase must be at least four")
    endpoints = endpoints_from(args.endpoint)
    hardware = calibration(args.anchor)
    if set(hardware) != set(endpoints) or not all(r["ok"] for r in health_checks(endpoints).values()):
        raise RuntimeError("Every endpoint must have matching anchors and pass its health check")
    pool, weights, digest = load_workloads(args.data, "dev-balanced")
    remaining = [row for row in pool if row["split"] == "train"]
    phases = {}
    for phase in PHASES:
        rows, _ = select(remaining, weights, args.per_phase, f"{args.seed}:{phase}",
                         args.per_phase >= len(weights), split="train")
        phases[phase] = rows
        used = {row["id"] for row in rows}
        remaining = [row for row in remaining if row["id"] not in used]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.out_dir / "train-plan.json"
    plan = {"seed": args.seed, "dataset_sha256": digest, "split": "train", "endpoints": endpoints,
            "hardware": hardware, "phases": {p: [r["id"] for r in rows] for p, rows in phases.items()}}
    if plan_path.exists() and json.loads(plan_path.read_bytes()) != plan:
        raise ValueError("The saved training plan does not match this invocation")
    write_json(plan_path, plan)
    with ThreadPoolExecutor(max_workers=len(endpoints)) as executor:
        jobs = {w: executor.submit(collect_worker, args.out_dir, w, url, phases, hardware[w], args.seed)
                for w, url in endpoints.items()}
        observations = {w: task.result() for w, task in jobs.items()}
    output = fit(observations, global_precision=0.1, device_precision=10.0)
    write_json(args.out_dir / "prior-v0.json",
               {**output, "version": 0, "raw_feature_names": FEATURES, "features": NORMALIZED_FEATURES,
                "training_counts": {w: len(rows) for w, rows in observations.items()}, "hardware": hardware})
    print(f"Saved {args.out_dir / 'prior-v0.json'}", flush=True)


if __name__ == "__main__":
    main()
