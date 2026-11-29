"""Freeze and replay the strongest empirical service-distribution candidates."""

import argparse
from bisect import bisect_right
from pathlib import Path

import numpy as np

from dispatch_benchmark import benchmark, verify_training_generation
from dispatch_risk import PARTICLES, WORKERS, model_cases, remaining, scenario_table
from dispatch_screen import load_measurements
from fit_queue_prior import read_pool
from online_experiment import write_json
from queue_aware_prior import GENERATION, RouteContext
from router import Router


POLICIES = ("empirical-tail", "empirical-mean")


def residual_banks(scenarios):
    banks = {}
    for workload, samples in scenarios.items():
        rows = []
        for prior in samples:
            boundaries = sorted(set(prior.tolist()))
            # Keep the surviving particles in their original order, as in remaining().
            survivors = [prior, *(prior[prior > edge] for edge in boundaries[:-1])]
            packed = tuple(np.resize(row, PARTICLES) for row in survivors)
            rows.append((boundaries, packed, remaining(prior, boundaries[-1])))
        banks[workload] = tuple(rows)
    return banks


class ScenarioRouter(Router):
    def __init__(self, profile, policy, scenarios, banks):
        super().__init__(profile, policy)
        self.scenarios = scenarios
        self.banks = banks
        self.index = {name: i for i, name in enumerate(WORKERS)}
        self.work = np.zeros((len(WORKERS), PARTICLES))
        self.remaining_scratch = np.empty(PARTICLES)

    def enqueued(self, name, job):
        i = self.index[name]
        self.work[i] += self.scenarios[job.workload][i]

    def finished(self, name, job, completed_at):
        i = self.index[name]
        if self.queues[name]:
            self.work[i] -= self.scenarios[job.workload][i]
        else:
            self.work[i].fill(0.)

    def choose(self, workload, now, service):
        times = self.work + self.scenarios[workload]
        for name, queue in self.queues.items():
            if queue and queue[0].started is not None:
                first = queue[0]
                i = self.index[name]
                prior = self.scenarios[first.workload][i]
                age = max(0., now - first.started)
                boundaries, packed, fallback = self.banks[first.workload][i]
                k = bisect_right(boundaries, age)
                scratch = self.remaining_scratch
                if k == len(boundaries):
                    np.subtract(fallback, prior, out=scratch)
                else:
                    np.subtract(packed[k], age, out=scratch)
                    np.subtract(scratch, prior, out=scratch)
                times[i] += scratch
        if self.policy == "empirical-mean":
            scores = times.mean(axis=1)
        else:
            scores = np.sort(times, axis=1)[:, -(PARTICLES // 4):].mean(axis=1)
        available = [self.index[name] for name in service]
        best = min(available, key=scores.__getitem__)
        tied = [i for i in available if scores[i] == scores[best]]
        if len(tied) > 1:
            means = times.mean(axis=1) if self.policy != "empirical-mean" else scores
            best = min(tied, key=lambda i: (means[i], i))
        return WORKERS[best], {w: float(v) for w, v in zip(WORKERS, scores)}, RouteContext((), now, 0)


def build(profile, metadata, baseline, candidate):
    if (candidate.get("generation") != GENERATION
            or candidate.get("templates_sha256") != baseline["templates_sha256"]):
        raise ValueError("Candidate fitting and replay must use the same generation settings")
    if candidate["hardware"] != baseline["hardware"] or set(metadata) & set(candidate["training"]):
        raise ValueError("Candidate fitting and evaluation must be disjoint and use the same fleet")
    scenarios = scenario_table(candidate["training"], metadata, candidate["cases"], natural=True)
    banks = residual_banks(scenarios)
    return lambda policy, _: (ScenarioRouter(profile, policy, scenarios, banks), None)


def fit(data, measurements, out):
    templates = verify_training_generation(measurements, data)
    samples, _, hw = load_measurements(measurements)
    pool = read_pool(data, "train")
    fields = ("cls", "prompt_tokens", "max_tokens")
    training = {qid: {key: pool[qid][key] for key in fields} for qid in sorted(samples)}
    write_json(out, {"hardware": hw, "generation": GENERATION, "templates_sha256": templates,
                     "training": training, "cases": model_cases(samples, hw)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit")
    for name in ("data", "measurements", "out"):
        training.add_argument(f"--{name}", required=True, type=Path)
    run = commands.add_parser("run")
    for name in ("data", "plan", "models", "out", "candidate-models", "reference-manifest"):
        run.add_argument(f"--{name}", required=True, type=Path)
    run.add_argument("--endpoint", action="append", required=True)
    run.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    args = parser.parse_args()
    if args.command == "fit":
        fit(args.data, args.measurements, args.out)
    else:
        benchmark(args, candidate_build=build)


if __name__ == "__main__":
    main()
