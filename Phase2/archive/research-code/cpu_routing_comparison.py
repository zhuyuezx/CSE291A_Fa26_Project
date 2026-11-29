"""Replay a frozen CPU trace with a fixed fleet or a scheduled fourth worker."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from math import isfinite
from pathlib import Path
from queue import SimpleQueue
from statistics import median
from threading import Lock, Thread

import numpy as np

from continual_routing import DecisionContext, ModelRouter, Snapshot
from live_pilot import replay
from online_experiment import endpoints_from, health_checks, write_json
from router import Router
from shared_cpu_prior import NORMALIZED_FEATURES, calibration, fit, normalize
from workload_baselines import latency_metrics


TRAINED = ("C1", "C2", "C3")
POLICIES = ("ect", "fifo", "round-robin", "bayes-frozen", "bayes-online")
WINDOW = 100


def read(path):
    return json.loads(path.read_bytes())


def build_prior(root, hardware):
    observations = {}
    plan = read(root / "train-plan.json")
    if plan["split"] != "train":
        raise ValueError("Prior data must come from the train split")
    expected = plan["phases"]
    for worker in TRAINED:
        observations[worker] = []
        for phase, ids in expected.items():
            samples = read(root / f"{worker}-{phase}.json")["observations"]
            if len(samples) != len(ids) or {x["workload"] for x in samples} != set(ids):
                raise ValueError(f"Training IDs differ for {worker}/{phase}")
            if any(x["worker"] != worker or not isfinite(x["latency_s"]) or x["latency_s"] <= 0
                   for x in samples):
                raise ValueError(f"Training observations are malformed for {worker}/{phase}")
            observations[worker].extend({**x, "features": normalize(x["raw_features"], hardware[worker])}
                                        for x in samples)
    return fit(observations, global_precision=0.1, device_precision=10.0)


class BatchModel:
    def __init__(self, prior, names, request_count, out, *, feature_names=NORMALIZED_FEATURES, decay=1.0):
        self.names = tuple(names)
        self.feature_names = feature_names
        self.width = len(feature_names)
        size = (1 + len(names)) * self.width
        left = np.array(prior["precision"])
        self.precision = np.eye(size) * 10
        self.precision[:len(left), :len(left)] = left
        self.target = np.zeros(size)
        self.target[:len(left)] = prior["target"]
        if not 0 < decay <= 1:
            raise ValueError("The online retention factor must be in (0, 1]")
        self.decay = decay
        self.offline_precision = self.precision.copy()
        self.offline_target = self.target.copy()
        self.limit = (request_count - 1) // WINDOW
        self.latest = Snapshot(0, {name: tuple(prior["coefficients"].get(name, prior["shared"]))
                                   for name in names})
        self.out = out
        self.out.mkdir()
        self.pending = {}
        self.submitted = 0
        self.lock = Lock()
        self.queue = SimpleQueue()
        self.error = None
        self.save(self.latest, None, [])
        self.worker = Thread(target=self.train, daemon=True)
        self.worker.start()

    def note(self, index, sample):
        with self.lock:
            batch = index // WINDOW
            if batch < self.submitted or batch >= self.limit:
                return
            self.pending.setdefault(batch, {}).setdefault(index, sample)
            while len(self.pending.get(self.submitted, {})) == WINDOW:
                self.queue.put((self.submitted + 1, self.pending.pop(self.submitted)))
                self.submitted += 1

    def save(self, snapshot, through, indices):
        write_json(self.out / f"v{snapshot.version:02}.json",
                   {"version": snapshot.version, "coefficients": snapshot.coefficients,
                    "features": self.feature_names, "workers": self.names, "decay": self.decay,
                    "training_through_index": through, "valid_training_indices": indices,
                    "precision": self.precision.tolist(), "target": self.target.tolist(),
                    "saved_utc": datetime.now(timezone.utc).isoformat()})

    def train(self):
        try:
            for version, outcomes in iter(self.queue.get, None):
                if self.decay != 1:
                    self.precision = self.offline_precision + self.decay * (self.precision - self.offline_precision)
                    self.target = self.offline_target + self.decay * (self.target - self.offline_target)
                valid = []
                for index, outcome in sorted(outcomes.items()):
                    if outcome is None:
                        continue
                    name, features, seconds = outcome
                    block = (self.names.index(name) + 1) * self.width
                    design = np.zeros(len(self.target))
                    design[:self.width] = features
                    design[block:block + self.width] = features
                    self.precision += np.outer(design, design)
                    self.target += design * seconds
                    valid.append(index)
                shared, *offsets = np.linalg.solve(self.precision, self.target).reshape(-1, self.width)
                versioned = Snapshot(version, {name: tuple(shared + offset)
                                                for name, offset in zip(self.names, offsets)})
                self.save(versioned, version * WINDOW - 1, valid)
                self.latest = versioned
        except Exception as exc:
            self.error = exc

    def close(self):
        self.queue.put(None)
        self.worker.join()
        if self.error is not None:
            raise RuntimeError("Background training failed") from self.error
        if self.latest.version != self.limit:
            raise RuntimeError("Some request windows did not report completion")


class ComparisonRouter(ModelRouter):
    def __init__(self, profile, policy, workloads, hardware, indices, initial, learner, join_at):
        super().__init__(profile, policy, workloads, snapshot=initial)
        self.training = learner
        self.track_outcomes = learner is not None
        self.hardware = hardware
        self.indices = indices
        if join_at is not None:
            self.schedule_worker_join("C4", join_at)

    def choose(self, workload, now, service):
        if self.snapshot is None:
            return Router.choose(self, workload, now, service)
        snapshot = self.training.latest if self.training is not None else self.snapshot
        features = {worker: normalize(self.features(worker, workload, now), self.hardware[worker])
                    for worker in service}
        scores = {worker: snapshot.predict(worker, x) for worker, x in features.items()}
        worker = min(scores, key=scores.get)
        return worker, scores, DecisionContext(features[worker], now, snapshot.version)

    def finished(self, name, job, completed_at):
        if self.training is not None:
            sample = None if completed_at is None else (
                name, job.context.features, completed_at - job.context.arrived_at)
            self.training.note(self.indices[job.workload], sample)


def evaluation_data(args, endpoints, hardware):
    data = (args.data / "pool.jsonl").read_bytes()
    pool = [json.loads(line) for line in data.splitlines() if line.strip()]
    rows = {r["id"]: r for r in pool if r["split"] == "test"}
    planned = read(args.plan)[:args.n]
    if len(planned) != args.n or [r["request_id"] for r in planned] != list(range(args.n)):
        raise ValueError("Use a frozen prefix with consecutive request indices")
    ids = {row["id"] for row in planned}
    if len(ids) != len(planned):
        raise ValueError("The fixed evaluation trace requires distinct workload IDs")
    trained_lengths = {}
    for worker in TRAINED:
        for result in read(args.prior_dir / f"{worker}-idle.requests.json")["requests"]:
            if result["ok"]:
                trained_lengths.setdefault(result["workload"], []).append(result["output_tokens"])
    # The dev split supplies a fixed expected generation length per class to ECT.
    per_class = {}
    for item in pool:
        if item["split"] == "train" and item["id"] in trained_lengths:
            per_class.setdefault(item["cls"], []).extend(trained_lengths[item["id"]])
    expected = {label: median(values) for label, values in per_class.items()}
    workloads, indices, trace = {}, {}, []
    profile = {worker: {"url": url, "service_s": {}} for worker, url in endpoints.items()}
    for item in planned:
        workload = item["id"]
        row = rows[workload]
        cap = item["max_output_tokens"]
        inputs = item["prompt_tokens"]
        if row["prompt_tokens"] != inputs or cap > row["max_tokens"]:
            raise ValueError(f"Payload differs from the frozen plan for {workload}")
        workloads[workload] = (inputs, cap)
        indices[workload] = item["request_id"]
        body = {"messages": row["messages"], "max_tokens": cap, "stream": True,
                "stream_options": {"include_usage": True}, "cache_prompt": False,
                "temperature": 0, "seed": 0}
        trace.append((item["request_id"], item["arrival_s"], workload, body))
        decode_tokens = min(cap, expected.get(row["cls"], cap / 2))
        for worker, endpoint in profile.items():
            h = hardware[worker]
            endpoint["service_s"][workload] = (inputs / h["prefill_tps"] + decode_tokens / h["decode_tps"]
                                               + h["health_rtt_s"])
    return trace, workloads, indices, profile, hashlib.sha256(data).hexdigest()


def run_policy(root, args, policy, trace, profile, hardware, workloads, indices, prior, router_factory=None):
    policy_dir = root / policy
    policy_dir.mkdir(exist_ok=True)
    final = policy_dir / "result.json"
    if final.exists():
        return read(final)
    attempt = policy_dir / f"attempt-{len(list(policy_dir.glob('attempt-*'))) + 1:02}"
    attempt.mkdir()
    if router_factory is not None:
        router, learner = router_factory(attempt / "checkpoints")
    else:
        trained = policy.startswith("bayes-")
        initial = Snapshot(0, {name: tuple(prior["coefficients"].get(name, prior["shared"]))
                               for name in profile}) if trained else None
        learner = BatchModel(prior, profile, len(trace), attempt / "checkpoints") if policy == "bayes-online" else None
        router = ComparisonRouter(profile, policy, workloads, hardware, indices, initial, learner, args.join_at)

    def failures(row):
        if learner is None:
            return
        if hasattr(learner, "observe_result"):
            learner.observe_result(row)
        elif not row["ok"]:
            learner.note(row["request_id"], None)

    replay_args = argparse.Namespace(n=len(trace), rate=args.rate, seed=args.seed,
                                     pattern=getattr(args, "pattern", "frozen-bursty"),
                                     deadline=args.deadline, mix=None, audit_routing=True,
                                     max_inflight=args.max_inflight, result_observer=failures,
                                     client_read_timeout=args.timeout, out=attempt / "requests.json",
                                     progress_path=attempt / "requests.progress.jsonl")
    try:
        summary, audit = replay(replay_args, trace, profile, policy, router)
    finally:
        if learner is not None:
            learner.close()
    write_json(attempt / "routing.json", audit)
    rows = read(attempt / "requests.json")["requests"]
    if not summary["router_drained"] or [r["workload"] for r in rows] != [t[2] for t in trace]:
        raise RuntimeError(f"{policy} omitted a planned request or left work queued")
    if args.join_at is not None and router.joined_on is None:
        raise RuntimeError(f"{policy} never admitted the new worker")
    windows = [latency_metrics(rows[i:i + WINDOW], args.deadline) for i in range(0, len(rows), WINDOW)]
    leave_at = getattr(args, "leave_at", None)
    if leave_at is not None and router.left_on is None:
        raise RuntimeError(f"{policy} never removed the departing worker")
    result = {"policy": policy, "attempt": attempt.name, "planned_join_index": args.join_at,
              "triggered_join_index": getattr(router, "joined_on", None), "overall": latency_metrics(rows, args.deadline),
              "windows": windows, "decision_versions": dict(Counter(str(r.get("model_version")) for r in rows)),
              "routes": dict(Counter(r["endpoint"] for r in rows if "endpoint" in r))}
    if args.join_at is not None:
        if any(row.get("endpoint") == "C4" for row in rows[:args.join_at]):
            raise RuntimeError(f"{policy} assigned a pre-join request to C4")
        suffix = rows[args.join_at:]
        result.update(after_join=latency_metrics(suffix, args.deadline),
                      first_100_after_join=latency_metrics(suffix[:WINDOW], args.deadline),
                      routes_after_join=dict(Counter(r["endpoint"] for r in suffix if "endpoint" in r)))
    if leave_at is not None:
        suffix = rows[leave_at:]
        if any(row.get("endpoint") == router.leaving_worker for row in suffix):
            raise RuntimeError(f"{policy} assigned a new request to the departed worker")
        result.update(planned_leave_index=leave_at,
                      triggered_leave_index=router.left_on,
                      departing_worker=router.leaving_worker,
                      after_leave=latency_metrics(suffix, args.deadline),
                      first_100_after_leave=latency_metrics(suffix[:WINDOW], args.deadline),
                      routes_after_leave=dict(Counter(r["endpoint"] for r in suffix if "endpoint" in r)))
    write_json(final, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", action="append", required=True)
    parser.add_argument("--anchor", type=Path, action="append", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--join-at", type=int)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--rate", type=float, default=0.35)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--max-inflight", type=int, default=32)
    parser.add_argument("--deadline", type=float, default=25)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--policies", nargs="+", default=POLICIES, choices=POLICIES)
    args = parser.parse_args()
    expected = TRAINED if args.join_at is None else (*TRAINED, "C4")
    endpoints = endpoints_from(args.endpoint)
    if tuple(endpoints) != expected or (args.join_at is not None and not WINDOW <= args.join_at < args.n):
        parser.error("Provide C1, C2, C3 in order, plus C4 if a valid join index is supplied")
    if not all(item["ok"] for item in health_checks(endpoints).values()):
        raise RuntimeError("An experiment endpoint failed its health check")
    hardware = calibration(args.anchor)
    prior = build_prior(args.prior_dir, hardware)
    trace, workloads, indices, profile, digest = evaluation_data(args, endpoints, hardware)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {"trace": [(i, t, w, b["max_tokens"]) for i, t, w, b in trace], "endpoints": endpoints,
            "join_at": args.join_at, "deadline": args.deadline, "max_inflight": args.max_inflight,
            "timeout": args.timeout, "prior": prior, "hardware": {w: hardware[w] for w in endpoints},
            "dataset_sha256": digest}
    manifest = args.out / "experiment.json"
    if manifest.exists() and read(manifest) != json.loads(json.dumps(plan)):
        raise RuntimeError("This invocation differs from the saved experiment")
    write_json(manifest, plan)
    for policy in args.policies:
        print(f"Replaying {len(trace)} requests with {policy}", flush=True)
        run_policy(args.out, args, policy, trace, profile, hardware, workloads, indices, prior)
    available = {p: read(args.out / p / "result.json") for p in POLICIES if (args.out / p / "result.json").exists()}
    write_json(args.out / "summary.json", {"status": "complete" if len(available) == len(POLICIES) else "partial",
                                          "results": available})


if __name__ == "__main__":
    main()
