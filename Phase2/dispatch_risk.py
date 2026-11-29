"""Use matched service-time scenarios to compare delay and relative tail risk."""

import argparse
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import random

import numpy as np

from dispatch_screen import (RATES, SEEDS, WORKERS, arrivals, load_measurements,
                             median_paired_p95_changes, reference_output, service_tables)
from fit_queue_prior import read_pool
from online_experiment import write_json
from simulate import Job, Request, replay, summarize


PARTICLES = 12
POLICIES = ("empirical-mean", "empirical-tail", "relative-tail")


def request_shape(item):
    return math.log1p(item["prompt_tokens"]), math.log1p(item["max_tokens"])


def model_cases(samples, hardware):
    cases = {}
    for key, measurements in samples.items():
        output = reference_output(measurements)
        per_token = []
        for worker in WORKERS:
            row = measurements[worker]
            per_token.append((row["prefill_ms"] / (1000 * max(1, row["prompt_tokens"])),
                              row["decode_ms"] / (1000 * max(1, row["output_tokens"])),
                              row["output_tokens"], hardware[worker]["health_rtt_s"]))
        cases[key] = output, per_token
    return cases


def scenario_table(training, requests, cases, natural=False):
    groups = {}
    for key, item in sorted(training.items()):
        groups.setdefault(item["cls"], []).append((key, request_shape(item)))
    global_group = [cell for group in groups.values() for cell in group]
    result = {}
    for key, row in requests.items():
        inputs, cap = row["prompt_tokens"], row["max_tokens"]
        first, second = request_shape(row)
        pool = groups.get(row["cls"], global_group)
        ordered = sorted(pool, key=lambda p: (first - p[1][0]) ** 2 + (second - p[1][1]) ** 2)[:PARTICLES]
        drawn = [ordered[i % len(ordered)][0] for i in range(PARTICLES)]
        random.Random(f"dispatch-scenarios:{key}").shuffle(drawn)
        vectors = []
        for i in range(len(WORKERS)):
            vector = []
            for q in drawn:
                common, by_worker = cases[q]
                prefill, decode, native, network = by_worker[i]
                output = max(1, min(cap, native if natural else common))
                vector.append(inputs * prefill + output * decode + network)
            vectors.append(vector)
        result[key] = np.asarray(vectors)
    return result


def remaining(particles, elapsed):
    surviving = particles[particles > elapsed] - elapsed
    if not surviving.size:
        return np.full(PARTICLES, max(.001, .1 * float(np.mean(particles))))
    return np.resize(surviving, PARTICLES)


def choose(times, policy):
    mean = times.mean(axis=1)
    if policy == "empirical-mean":
        return mean
    loss = times - times.min(axis=0) if policy == "relative-tail" else times
    return np.sort(loss, axis=1)[:, -(PARTICLES // 4):].mean(axis=1)


def risk_replay(trace, actual, scenarios, policy):
    queues = [deque() for _ in WORKERS]
    result = []
    for request, duration in zip(trace, actual, strict=True):
        now = request.arrival_s
        times = scenarios[request.workload].copy()
        for w, queue in enumerate(queues):
            while queue and queue[0].finish_s <= now:
                queue.popleft()
            if queue:
                first = queue[0]
                times[w] += remaining(scenarios[first.workload][w], max(0., now - first.start_s))
                for job in list(queue)[1:]:
                    times[w] += scenarios[job.workload][w]
        scores = choose(times, policy)
        means = times.mean(axis=1)
        w = min(range(len(WORKERS)), key=lambda i: (scores[i], means[i], i))
        name, queue = WORKERS[w], queues[w]
        start = queue[-1].finish_s if queue else now
        finish = start + duration[name]
        queue.append(Job(start, finish, request.workload))
        result.append({"arrival_s": now, "e2e_s": finish - now, "endpoint": name})
    return result


def screen(measurements, data):
    samples, folds, hw = load_measurements(measurements)
    metadata = read_pool(data, "train")
    cases = model_cases(samples, hw)
    runs = {}
    for mode in ("equal-token", "natural", "natural-common-profile"):
        natural = mode != "equal-token"
        entries = []
        for fold, held in enumerate(folds):
            estimates, durations = service_tables(samples, held, metadata, hw)
            if natural:
                durations = {q: {w: (r["prefill_ms"] + r["decode_ms"]) / 1000 + hw[w]["health_rtt_s"]
                                 for w, r in samples[q].items()} for q in held}
            scenario = scenario_table({q: metadata[q] for q in samples.keys() - held},
                                      {q: metadata[q] for q in held}, cases, mode == "natural")
            for seed in SEEDS:
                order = sorted(held)
                random.Random(seed).shuffle(order)
                actual = [durations[q] for q in order]
                for rate in RATES:
                    for bursty in (False, True):
                        trace = [Request(t, q) for t, q in zip(arrivals(len(order), rate, bursty), order)]
                        options = {"ect": summarize(replay(trace, actual, estimates), 25.)}
                        options.update({m: summarize(risk_replay(trace, actual, scenario, m), 25.) for m in POLICIES})
                        entries.append({"fold": fold, "seed": seed, "rate": rate,
                                        "pattern": "bursty" if bursty else "steady", "metrics": options})
        runs[mode] = {
            "paired_p95_change_pct": median_paired_p95_changes(entries), "runs": entries}
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = screen(args.measurements, args.data)
    write_json(args.out, result)
    for name, group in result.items():
        print(name, group["paired_p95_change_pct"])
        for rate in RATES:
            for pattern in ("steady", "bursty"):
                active = [r for r in group["runs"] if r["rate"] == rate and r["pattern"] == pattern]
                print(rate, pattern, median_paired_p95_changes(active))


if __name__ == "__main__":
    main()
