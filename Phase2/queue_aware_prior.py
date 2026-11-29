"""Collect matched CPU data at controlled queue depths and fit a queue-aware prior."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import mean

import requests

from live_pilot import replay
from online_experiment import endpoints_from, health_checks, write_json
from router import Router
from shared_cpu_prior import calibration
from workload_baselines import ROOT, load_workloads, select


FEATURES = ("intercept", "request_prefill_s", "request_decode_s", "waiting_prefill_s",
            "waiting_decode_s", "active_prefill_remaining_s", "active_decode_remaining_s",
            "waiting_count", "active_elapsed_s", "active")
TRAINING_WAVES = {"idle": (1, 54), "medium": (8, 14), "deep": (24, 7)}
TELEMETRY = {"timings_per_token": True, "return_progress": True}
GENERATION = {"temperature": 0, "seed": 0, "chat_template_kwargs": {"enable_thinking": False}}


def verify_templates(endpoints):
    probe = {"messages": [{"role": "user", "content": "Reply yes or no."}],
             "chat_template_kwargs": GENERATION["chat_template_kwargs"]}
    fingerprints = {}
    for worker, endpoint in endpoints.items():
        response = requests.post(f"{endpoint.rstrip('/')}/apply-template", json=probe, timeout=10)
        response.raise_for_status()
        prompt = response.json()["prompt"]
        if "<think>" in prompt and "</think>" not in prompt.split("<think>")[-1]:
            raise RuntimeError(f"{worker} still renders a reasoning prompt with thinking disabled")
        fingerprints[worker] = hashlib.sha256(prompt.encode()).hexdigest()
    if len(set(fingerprints.values())) != 1:
        raise RuntimeError(f"Workers render different input prompts with the declared generation settings: {fingerprints}")
    return fingerprints


@dataclass(frozen=True)
class Demand:
    inputs: int
    cap: int
    output: float


@dataclass(frozen=True)
class Active:
    workload: str
    elapsed: float
    processed: int
    total: int
    decoded: int


@dataclass(frozen=True)
class RouteContext:
    features: tuple
    arrived_at: float
    version: int | None
    state: dict | None = None


def make_features(demand, waiting_inputs, waiting_output, waiting_count, active, demands, hardware):
    prefill_rate, decode_rate = hardware["prefill_tps"], hardware["decode_tps"]
    active_prefill = active_decode = elapsed = 0.0
    if active is not None:
        current = demands[active.workload]
        elapsed = active.elapsed
        if active.decoded:
            tokens_left = max(0, current.cap - active.decoded)
            # Leave some work when a generation exceeds its pre-dispatch expected length.
            active_decode = min(tokens_left, max(current.output - active.decoded, 0.1 * tokens_left)) / decode_rate
        else:
            active_prefill = (current.inputs * max(0, 1 - active.processed / active.total) / prefill_rate
                              if active.total else max(0, current.inputs / prefill_rate - elapsed))
            active_decode = current.output / decode_rate
    return (1.0, demand.inputs / prefill_rate, demand.output / decode_rate,
            waiting_inputs / prefill_rate, waiting_output / decode_rate,
            active_prefill, active_decode, float(waiting_count), elapsed, float(active is not None))


def recover_features(sample, demands, hardware):
    state = sample["state"]
    waiting = [demands[key] for key in state["waiting"]]
    active = Active(**state["active"]) if state["active"] is not None else None
    return make_features(demands[sample["workload"]], sum(d.inputs for d in waiting),
                         sum(d.output for d in waiting), len(waiting), active, demands, hardware)


class QueueAwareRouter(Router):
    track_progress = True

    def __init__(self, profile, policy, demands, hardware, snapshot=None, learner=None, indices=None, collect=None):
        super().__init__(profile, policy)
        self.demands, self.hardware = demands, hardware
        self.snapshot, self.learner, self.indices = snapshot, learner, indices
        self.collect = collect
        self.track_outcomes = learner is not None or collect is not None
        self.totals = {name: [0, 0.0] for name in profile}

    def enqueued(self, name, job):
        demand = self.demands[job.workload]
        self.totals[name][0] += demand.inputs
        self.totals[name][1] += demand.output

    def finished(self, name, job, completed_at):
        demand = self.demands[job.workload]
        if not self.queues[name]:
            self.totals[name][:] = [0, 0.0]
        else:
            self.totals[name][0] -= demand.inputs
            self.totals[name][1] -= demand.output
        sample = None if completed_at is None else (
            name, job.context.features, completed_at - job.context.arrived_at)
        if self.learner is not None:
            self.learner.note(self.indices[job.workload], sample)
        elif self.collect is not None and sample is not None:
            self.collect({"workload": job.workload, "worker": name, "latency_s": sample[2],
                          "state": job.context.state, "features": sample[1]})

    def features(self, name, workload, now, capture=False):
        waiting_inputs, waiting_output = self.totals[name]
        queue = self.queues[name]
        waiting_count = len(queue)
        active = None
        if queue and queue[0].started is not None:
            head = queue[0]
            active = Active(head.workload, max(0, now - head.started), *head.progress)
            head_demand = self.demands[head.workload]
            waiting_inputs -= head_demand.inputs
            waiting_output = max(0, waiting_output - head_demand.output)
            waiting_count -= 1
        state = None
        if capture:
            jobs = [job.workload for job in queue]
            state = {"active": vars(active) if active else None, "waiting": jobs[int(active is not None):]}
        return (make_features(self.demands[workload], waiting_inputs, waiting_output, waiting_count,
                              active, self.demands, self.hardware[name]), state)

    def choose(self, workload, now, service):
        if self.collect is not None:
            selected = self.policy
            features, state = self.features(selected, workload, now, capture=True)
            return selected, {selected: service[selected]}, RouteContext(features, now, None, state)
        snapshot = self.learner.latest if self.learner is not None else self.snapshot
        features = {name: self.features(name, workload, now)[0] for name in service}
        scores = {name: snapshot.predict(name, x) for name, x in features.items()}
        selected = min(scores, key=scores.get)
        return selected, scores, RouteContext(features[selected], now, snapshot.version)


def read(path):
    return json.loads(path.read_bytes())


def valid_signal_depth(observation):
    state = observation["state"]
    return len(state["waiting"]) + (state["active"] is not None)


def select_plan(data, seed, training_waves, exclude=None):
    pool, weights, digest = load_workloads(data, "dev-balanced")
    exclude = set() if exclude is None else exclude
    available = [r for r in pool if r["split"] == "train" and r["id"] not in exclude
                 and r["messages"] and r["prompt_tokens"] + r["max_tokens"] <= 3980]
    phases = {}
    for phase, (size, count) in training_waves.items():
        rows, _ = select(available, weights, size * count, f"{seed}:{phase}", True, split="train")
        selected = {row["id"] for row in rows}
        available = [row for row in available if row["id"] not in selected]
        # Checkpoint the serial samples in groups without giving them any simultaneous arrivals.
        page = 8 if phase == "idle" else size
        phases[phase] = [rows[i:i + page] for i in range(0, len(rows), page)]
    return digest, phases


def arrival(wave_size, idle_s):
    if idle_s is None:
        return [0] * wave_size
    burst = min(wave_size, 18 if wave_size >= 16 else 5)
    gap = max(.1, .25 * idle_s)
    return [i * .002 if i < burst else (i - burst + 1) * gap for i in range(wave_size)]


def collect_wave(root, worker, url, hardware, rows, name, idle_s, seed, generation=None):
    run = root / worker / name
    run.mkdir(parents=True, exist_ok=True)
    final = run / "result.json"
    ids = [r["id"] for r in rows]
    if final.exists():
        result = read(final)
        if result["ids"] != ids:
            raise RuntimeError(f"Mismatch in saved collection wave {run}")
        return result["observations"]
    attempt = run / f"attempt-{len(list(run.glob('attempt-*'))) + 1:02}"
    attempt.mkdir()
    demand = {r["id"]: Demand(r["prompt_tokens"], r["max_tokens"], r["max_tokens"]) for r in rows}
    profile = {worker: {"url": url, "service_s": {
        key: d.inputs / hardware["prefill_tps"] + d.output / hardware["decode_tps"] for key, d in demand.items()}}}
    times = arrival(len(rows), idle_s)
    trace = [(i, when, row["id"], {"messages": row["messages"], "max_tokens": row["max_tokens"],
              "stream": True, "stream_options": {"include_usage": True}, "cache_prompt": False,
              "temperature": 0, "seed": 0, **(generation or {}), **TELEMETRY})
             for i, (row, when) in enumerate(zip(rows, times))]
    observations = []
    router = QueueAwareRouter(profile, worker, demand, {worker: hardware}, collect=observations.append)
    args = argparse.Namespace(n=len(rows), rate=0 if idle_s is None else 1 / idle_s, seed=seed, pattern=name,
                              deadline=25, mix=None, audit_routing=False,
                              max_inflight=1 if idle_s is None else len(rows), client_read_timeout=1200,
                              out=attempt / "requests.json", progress_path=attempt / "requests.progress.jsonl")
    summary, _ = replay(args, trace, profile, worker, router)
    reply = {row["workload"]: row for row in read(args.out)["requests"] if row["ok"]}
    if (not summary["router_drained"] or set(reply) != set(ids) or len(observations) != len(ids)
            or {row["workload"] for row in observations} != set(ids)):
        raise RuntimeError(f"Incomplete wave {attempt}; the next run can retry it")
    for row in observations:
        row["output_tokens"] = reply[row["workload"]]["output_tokens"]
    write_json(final, {"ids": ids, "attempt": attempt.name, "planned_arrivals_s": times,
                       "observations": observations})
    return observations


def collect_worker(root, name, url, hardware, phases, seed, generation=None):
    idle_s = None
    all_rows = []
    for phase, waves in phases.items():
        samples = []
        for i, rows in enumerate(waves):
            samples.extend(collect_wave(root, name, url, hardware, rows, f"{phase}-{i:02}", idle_s, seed, generation))
            print(f"{name} {phase} wave {i + 1}/{len(waves)} complete", flush=True)
        if phase == "idle":
            idle_s = mean(row["latency_s"] for row in samples)
        all_rows.extend(samples)
    depths = Counter(valid_signal_depth(row) for row in all_rows)
    emitted = sum((row["state"]["active"] or {}).get("decoded", 0) > 0 for row in all_rows)
    write_json(root / name / "coverage.json",
               {"records": len(all_rows), "queue_depth": depths, "observed_active_decode": emitted})
    if sum(n for depth, n in depths.items() if depth >= 9) < 24 or max(depths) < 16 or not emitted:
        raise RuntimeError(f"Insufficient observed queue coverage or streaming progress for {name}")
    return all_rows


def qualify_worker(root, name, url, hardware, phases, seed, generation=None):
    idle = collect_wave(root, name, url, hardware, phases["idle"][0], "idle-00", None, seed, generation)
    deep = collect_wave(root, name, url, hardware, phases["deep"][0], "deep-00",
                        mean(r["latency_s"] for r in idle), seed, generation)
    max_depth = max(map(valid_signal_depth, deep))
    progressed = sum((r["state"]["active"] or {}).get("decoded", 0) > 0 for r in deep)
    if max_depth < 16 or not progressed:
        raise RuntimeError(f"{name} qualification reached depth {max_depth}, with {progressed} decoded states")
    print(f"{name}: qualified at depth {max_depth}; {progressed} observations during active decode.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "workloads")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, action="append", required=True)
    parser.add_argument("--endpoint", action="append", required=True)
    parser.add_argument("--exclude-plan", type=Path)
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--seed", type=int, default=97)
    args = parser.parse_args()
    endpoints = endpoints_from(args.endpoint)
    if tuple(endpoints) != ("C1", "C2", "C3"):
        raise RuntimeError("The collection plan needs C1, C2 and C3")
    if not all(h["ok"] for h in health_checks(endpoints).values()):
        raise RuntimeError("All participating workers must pass health checks before collecting")
    calibration_by_device = calibration(args.anchor)
    hardware = {worker: calibration_by_device[worker] for worker in endpoints}
    excluded = ({qid for group in read(args.exclude_plan)["phases"].values() for qid in group}
                if args.exclude_plan else set())
    digest, phases = select_plan(args.data, args.seed, TRAINING_WAVES, excluded)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset_sha256": digest, "split": "train", "seed": args.seed, "endpoints": endpoints,
                "hardware": hardware, "phases": {k: [[r["id"] for r in wave] for wave in v] for k, v in phases.items()}}
    generation = GENERATION if args.disable_thinking else None
    if generation is not None:
        manifest.update(generation=generation, templates_sha256=verify_templates(endpoints))
    path = args.out / "train-plan.json"
    if path.exists() and read(path) != manifest:
        raise RuntimeError("Training plan differs from the saved run")
    write_json(path, manifest)
    with ThreadPoolExecutor(max_workers=len(endpoints)) as executor:
        worker = qualify_worker if args.qualify else collect_worker
        jobs = {w: executor.submit(worker, args.out, w, url, hardware[w], phases, args.seed, generation)
                for w, url in endpoints.items()}
        observations = {w: job.result() for w, job in jobs.items()}
    if not args.qualify:
        write_json(args.out / "observations.json", observations)


if __name__ == "__main__":
    main()
