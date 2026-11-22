"""Fit and compare a direct Bayesian routing policy with streaming batch updates."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, product
import json
import math
from pathlib import Path
from queue import SimpleQueue
import random
from threading import Thread

import numpy as np

from live_pilot import paired_comparison, replay
from online_experiment import (BatchLearner, endpoints_from, evaluation_trace, fit_prior, health_checks,
                               observed_batch, profile_for, write_json)
from router import Router
from workload_baselines import ROOT, load_workloads, prepare, select


FEATURES = ("intercept", "input_tokens", "output_budget", "outstanding", "queued_input_tokens",
            "queued_output_budget", "active_elapsed", "active")
POLICIES = ("round-robin", "fifo", "ect", "bayes-frozen", "bayes-online")


@dataclass(frozen=True)
class DecisionContext:
    features: tuple
    arrived_at: float
    version: int | None


@dataclass(frozen=True)
class Snapshot:
    version: int
    coefficients: dict

    def predict(self, worker, features):
        return max(0.001, math.fsum(coef * x for coef, x in zip(self.coefficients[worker], features)))


class GaussianPrior:
    """Linear-Gaussian weight posterior with unit observation variance and ridge precision."""

    def __init__(self, endpoints, precision):
        self.gram = {name: np.eye(len(FEATURES)) * precision for name in endpoints}
        self.target = {name: np.zeros(len(FEATURES)) for name in endpoints}

    def add(self, observations):
        for name, (x, y) in observations.items():
            design = np.asarray(x)
            self.gram[name] += design.T @ design
            self.target[name] += design.T @ np.asarray(y)

    def snapshot(self, version=0):
        return Snapshot(version, {name: tuple(np.linalg.solve(gram, self.target[name]))
                                  for name, gram in self.gram.items()})


def group_samples(samples):
    grouped = {}
    for name, features, seconds in samples:
        x, y = grouped.setdefault(name, ([], []))
        x.append(features)
        y.append(seconds)
    return grouped


class ContinualLearner:
    """Only complete batches enter the training queue. The published snapshot is a single reference."""

    def __init__(self, prior, batch_size):
        if batch_size < 1:
            raise ValueError("batch size must be positive")
        self.batch_size = batch_size
        self.last_snapshot = prior.snapshot()
        self.pending = []
        self.batches = SimpleQueue()
        self.failure = None
        self.worker = Thread(target=self._train, args=(prior,), daemon=True)
        self.worker.start()

    def observe(self, sample):
        # ModelRouter serializes calls at completion under its queue lock.
        self.pending.append(sample)
        if len(self.pending) == self.batch_size:
            self.batches.put(self.pending)
            self.pending = []

    def _train(self, posterior):
        try:
            while (batch := self.batches.get()) is not None:
                posterior.add(group_samples(batch))
                self.last_snapshot = posterior.snapshot(self.last_snapshot.version + 1)
        except Exception as exc:
            self.failure = exc

    def close(self):
        self.batches.put(None)
        self.worker.join()
        if self.failure is not None:
            raise RuntimeError("continual learner failed") from self.failure


class ModelRouter(Router):
    def __init__(self, profile, policy, workloads, snapshot=None, learner=None, collect=None,
                 explore=0.0, seed=0):
        super().__init__(profile, policy)
        self.workloads = workloads
        self.snapshot = snapshot
        self.learner = learner
        self.collect = collect
        self.track_outcomes = learner is not None or collect is not None
        self.explore = explore
        self.rng = random.Random(seed)

    def features(self, worker, workload, now):
        inputs, outputs = self.workloads[workload]
        queue = self.queues[worker]
        backlog = [self.workloads[job.workload] for job in queue]
        started = queue[0].started if queue else None
        return (1.0, inputs / 1024, outputs / 128, float(len(queue)),
                sum(x for x, _ in backlog) / 1024, sum(y for _, y in backlog) / 128,
                max(0.0, now - started) / 10 if started is not None else 0.0,
                float(started is not None))

    def choose(self, workload, now, service):
        snapshot = self.learner.last_snapshot if self.learner is not None else self.snapshot
        if snapshot is None:
            name, scores, _ = super().choose(workload, now, service)
            return name, scores, DecisionContext(self.features(name, workload, now), now, None)

        features = {name: self.features(name, workload, now) for name in self.endpoints}
        scores = {name: snapshot.predict(name, x) for name, x in features.items()}
        name = min(scores, key=scores.get)
        if self.explore and self.rng.random() < self.explore:
            name = self.rng.choice(tuple(scores))
        return name, scores, DecisionContext(features[name], now, snapshot.version)

    def observe(self, name, job, completed_at):
        if job.context is not None:
            elapsed = completed_at - job.context.arrived_at
            sample = (name, job.context.features, elapsed)
            if self.learner is not None:
                self.learner.observe(sample)
            elif self.collect is not None:
                self.collect(sample)


def run_replay(args, output, trace, profile, policy, router=None):
    run_args = argparse.Namespace(**{**vars(args), "out": output, "mix": args.mix if args.data else None,
                                    "audit_routing": True, "match_trace_rate": True})
    summary, audit = replay(run_args, trace, profile, policy, router)
    audit_file = output.with_suffix(".routing.json")
    write_json(audit_file, audit)
    if not summary["router_drained"]:
        raise RuntimeError(f"router did not drain for {output.name}")
    return dict(summary, policy=policy, repeat=0, trace_file=output.name, routing_audit_file=audit_file.name)


def prepare_dataset(args, prior_args, endpoints, manifest):
    pool, weights, digest = load_workloads(args.data, args.mix, args.classes)
    profiles = json.loads(args.profiles.read_bytes())
    train, skipped_train = select(pool, weights, args.prior_n, prior_args.seed, True, split="train")
    test, skipped_test = select(pool, weights, args.n, args.seed, True)
    if {row["id"] for row in train} & {row["id"] for row in test}:
        raise ValueError("prior and evaluation requests must have distinct IDs")
    prior_trace, prior_plan, initial_profile = prepare(prior_args, endpoints, train, profiles)
    trace, test_plan, test_profile = prepare(args, endpoints, test, profiles)
    write_json(args.out_dir / "prior-trace-plan.json", prior_plan)
    write_json(args.out_dir / "test-trace-plan.json", test_plan)
    manifest.update(dataset_sha256=digest, prior_split="train", evaluation_split="test",
                    excluded_classes={"train": skipped_train, "test": skipped_test})
    workloads = {row["id"]: (row["prompt_tokens"], row["max_output_tokens"])
                 for row in prior_plan + test_plan}
    return workloads, prior_trace, initial_profile, trace, test_profile


def run(args, endpoints):
    args.out_dir.mkdir(parents=True, exist_ok=False)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    manifest = {"status": "running", "settings": settings,
                "endpoints": list(endpoints), "runs": [], "comparisons": []}
    report = args.out_dir / "summary.json"
    write_json(report, manifest)
    try:
        manifest["health"] = health_checks(endpoints)
        if not all(row["ok"] for row in manifest["health"].values()):
            raise RuntimeError("at least one backend failed the /health check")
        prior_args = argparse.Namespace(**{**vars(args), "n": args.prior_n, "rate": args.prior_rate or args.rate,
                                          "seed": f"{args.seed}:prior"})
        if args.data:
            workloads, prior_trace, initial_profile, trace, profile = prepare_dataset(args, prior_args, endpoints, manifest)
        else:
            shapes = list(product(args.inputs, args.outputs))
            workloads = {f"{x}x{y}": (x, y) for x, y in shapes}
            with (args.out_dir / "calibration.jsonl").open("x", encoding="utf-8") as log:
                initial_service = fit_prior(args, endpoints, shapes, args.inputs[1],
                                            lambda row: log.write(json.dumps(row) + "\n"))
            initial_profile = profile_for(endpoints, workloads, initial_service)
            prior_trace = evaluation_trace(prior_args, workloads, 0, 0)
            trace = evaluation_trace(args, workloads, 0, 0)

        observations = []
        training = ModelRouter(initial_profile, "round-robin", workloads, collect=observations.append)
        manifest["prior_run"] = run_replay(prior_args, args.out_dir / "prior-training.json", prior_trace,
                                           initial_profile, "round-robin", training)
        if len(observations) != args.prior_n:
            raise RuntimeError("prior trace did not produce a valid completion for every request")
        if not args.data:
            prior_records = json.loads((args.out_dir / "prior-training.json").read_bytes())["requests"]
            service_samples = observed_batch(prior_records, workloads, endpoints)
            fit = BatchLearner(initial_service, args.prior_n).publish(service_samples)
            profile = profile_for(endpoints, workloads, fit)
        write_json(args.out_dir / "ect-prior.json", profile)
        initial_samples = group_samples(observations)
        if set(initial_samples) != set(endpoints):
            raise RuntimeError("successful prior observations are required from each worker")
        prior = GaussianPrior(endpoints, args.precision)
        prior.add(initial_samples)
        frozen = prior.snapshot()
        with (args.out_dir / "bayes-prior-observations.jsonl").open("x", encoding="utf-8") as log:
            for name, features, seconds in observations:
                log.write(json.dumps({"worker": name, "features": features, "turnaround_s": seconds}) + "\n")
        write_json(args.out_dir / "bayes-prior.json", {
            "features": FEATURES, "coefficients": frozen.coefficients,
            "samples": dict(Counter(name for name, _, _ in observations)),
            "backlogged_samples": dict(Counter(name for name, x, _ in observations if x[3] > 0)),
        })
        write_json(report, manifest)

        batch_sizes = ({"bayes-online": args.batch_size} if args.batch_sizes is None else
                       {f"bayes-online-{size}": size for size in args.batch_sizes})
        order = [variant for policy in args.policies
                 for variant in (batch_sizes if policy == "bayes-online" else (policy,))]
        random.Random(f"{args.seed}:policy-order").shuffle(order)
        runs = {}
        for policy in order:
            size = batch_sizes.get(policy)
            learner = ContinualLearner(deepcopy(prior), size) if size is not None else None
            model = (ModelRouter(profile, policy, workloads, frozen, learner, explore=args.explore, seed=args.seed)
                     if policy.startswith("bayes-") else None)
            try:
                row = run_replay(args, args.out_dir / f"{policy}.json", trace, profile, policy, model)
            finally:
                if learner is not None:
                    learner.close()
            if learner is not None:
                published = learner.last_snapshot
                row.update(batch_size=learner.batch_size, published_updates=published.version,
                           trained_completions=published.version * learner.batch_size,
                           untrained_tail_completions=len(learner.pending))
                final = "bayes-final.json" if len(batch_sizes) == 1 else f"{policy}-final.json"
                write_json(args.out_dir / final, {
                    "version": published.version, "features": FEATURES, "coefficients": published.coefficients,
                })
            if model is not None:
                requests = json.loads((args.out_dir / row["trace_file"]).read_bytes())["requests"]
                row["decision_versions"] = dict(Counter(str(r["model_version"]) for r in requests if "model_version" in r))
            runs[policy] = row
            manifest["runs"].append(row)
            write_json(report, manifest)
        for first, second in combinations(order, 2):
            if first in batch_sizes or second in batch_sizes:
                if first not in batch_sizes:
                    first, second = second, first
                manifest["comparisons"].append(paired_comparison(args.out_dir, runs[first], runs[second]))
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="aborted", error=str(exc) or type(exc).__name__)
        write_json(report, manifest)
        raise
    manifest["status"] = "complete"
    write_json(report, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", action="append", required=True, metavar="NAME=http://IP:PORT")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prior-n", type=int, default=64)
    parser.add_argument("--prior-rate", type=float)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument("--batch-size", type=int, default=1000)
    batch.add_argument("--batch-sizes", type=int, nargs="+", help="compare multiple online batches on one test trace")
    parser.add_argument("--max-inflight", type=int, default=64)
    parser.add_argument("--inputs", type=int, nargs=3, default=[128, 512, 1024])
    parser.add_argument("--outputs", type=int, nargs="+", default=[24, 64])
    parser.add_argument("--data", type=Path, help="run on this request pool instead of the synthetic grid")
    parser.add_argument("--profiles", type=Path, default=ROOT / "router" / "profiles.json")
    parser.add_argument("--mix", default="dev-balanced")
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--generation-cap", type=int)
    parser.add_argument("--anchor-reps", type=int, default=1)
    parser.add_argument("--precision", type=float, default=0.1)
    parser.add_argument("--explore", type=float, default=0.0)
    parser.add_argument("--pattern", choices=("poisson", "bursty"), default="bursty")
    parser.add_argument("--cv", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    args = parser.parse_args()
    args.prior_model = "linear"
    args.balanced_mix = True
    args.inputs.sort()
    args.outputs.sort()
    try:
        endpoints = endpoints_from(args.endpoint)
    except ValueError as exc:
        parser.error(str(exc))
    cells = 2 if args.data else len(args.inputs) * len(args.outputs)
    positive = (args.rate, args.deadline, args.cv, args.precision)
    if args.prior_rate is not None:
        positive += (args.prior_rate,)
    if (len(endpoints) < 2 or args.prior_n < len(endpoints) or min(args.prior_n, args.n) < cells
            or min(args.batch_size, args.max_inflight, args.anchor_reps, *args.inputs, *args.outputs) < 1
            or any(not math.isfinite(x) or x <= 0 for x in positive) or not 0 <= args.explore <= 1
            or any(len(set(group)) != len(group) for group in (args.inputs, args.outputs, args.policies))):
        parser.error("require at least two workers, positive run parameters, and unique shapes and policies")
    if args.batch_sizes is not None and (min(args.batch_sizes) < 1 or len(set(args.batch_sizes)) != len(args.batch_sizes)):
        parser.error("batch sizes must be distinct positive integers")
    if args.generation_cap is not None and args.generation_cap < 1:
        parser.error("generation cap must be positive")
    if args.classes and len(set(args.classes)) != len(args.classes):
        parser.error("workload classes must be distinct")
    run(args, endpoints)


if __name__ == "__main__":
    main()
