"""Cross-fit a lightweight dispatch scorer from matched service outcomes."""

import argparse
from collections import deque
from pathlib import Path
import random

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dispatch_risk import choose, model_cases, remaining, scenario_table
from dispatch_screen import (RATES, SEEDS, WORKERS, arrivals, load_measurements,
                             median_paired_p95_changes, service_tables)
from fit_queue_prior import read_pool
from online_experiment import write_json
from simulate import Job, Request, replay, summarize


def features(times, service, queues):
    avg = times.mean(axis=1)
    tail = choose(times, "empirical-tail")
    relative = choose(times, "relative-tail")
    fastest = times.min(axis=0)
    return np.column_stack((avg, tail, relative, avg - fastest.mean(),
                            service.mean(axis=1), service.std(axis=1),
                            [len(queue) for queue in queues]))


def labels(trace, durations, index, available):
    now = trace[index].arrival_s
    current = available + durations[index]
    regret = current - min(current)
    if index + 1 == len(trace):
        return regret
    following = trace[index + 1].arrival_s
    next_times = np.maximum(0., available + now - following) + durations[index + 1]
    first, second, _ = np.argsort(next_times)
    added = max(0., current[first] + now - following) - max(0., available[first] + now - following)
    regret[first] += min(added, next_times[second] - next_times[first])
    return regret


def play(trace, durations, scenarios, method, samples=None, learner=None):
    queues = [deque() for _ in WORKERS]
    summary = []
    for i, request in enumerate(trace):
        now = request.arrival_s
        service = scenarios[request.workload]
        times = service.copy()
        for w, queue in enumerate(queues):
            while queue and queue[0].finish_s <= now:
                queue.popleft()
            if queue:
                head = queue[0]
                times[w] += remaining(scenarios[head.workload][w], max(0., now - head.start_s))
                for older in list(queue)[1:]:
                    times[w] += scenarios[older.workload][w]
        if samples is not None:
            actual_work = np.asarray([max(0., q[-1].finish_s - now) if q else 0. for q in queues])
            samples.append((features(times, service, queues), labels(trace, durations, i, actual_work)))
        mean = times.mean(axis=1)
        score = (learner.predict(features(times, service, queues)) if learner is not None
                 else choose(times, method))
        w = min(range(len(WORKERS)), key=lambda k: (score[k], mean[k], k))
        queue = queues[w]
        start = queue[-1].finish_s if queue else now
        finish = start + durations[i][w]
        queue.append(Job(start, finish, request.workload))
        summary.append({"arrival_s": now, "e2e_s": finish - now, "endpoint": WORKERS[w]})
    return summarize(summary, 25.)


def trace_for(ids, seed, rate, bursty):
    ordered = sorted(ids)
    random.Random(seed).shuffle(ordered)
    return [Request(when, key) for when, key in zip(arrivals(len(ordered), rate, bursty), ordered)]


def vectors(trace, service):
    return np.asarray([[service[q.workload][w] for w in WORKERS] for q in trace])


def fit_ranker(training, folds, metadata, service, cases, natural):
    samples = []
    for fold in folds:
        if not fold <= training:
            continue
        scenarios = scenario_table({q: metadata[q] for q in training - fold},
                                   {q: metadata[q] for q in fold}, cases, natural=natural)
        for rate in (0.15, 0.25):
            for bursty in (False, True):
                for seed in (211, 223):
                    trace = trace_for(fold, seed, rate, bursty)
                    play(trace, vectors(trace, service), scenarios, "empirical-mean", samples=samples)
    design, target = zip(*samples)
    return make_pipeline(StandardScaler(), Ridge(alpha=12.)).fit(np.vstack(design), np.concatenate(target))


def screen(measurements, data):
    samples, folds, hardware = load_measurements(measurements)
    metadata = read_pool(data, "train")
    cases = model_cases(samples, hardware)
    results = {}
    for natural in (False, True):
        actual = {}
        for q, by_worker in samples.items():
            actual[q] = {}
            for w, row in by_worker.items():
                scale = 1. if natural else cases[q][0] / max(1, row["output_tokens"])
                actual[q][w] = (row["prefill_ms"] + scale * row["decode_ms"]) / 1000 + hardware[w]["health_rtt_s"]
        rows = []
        for index, held in enumerate(folds):
            train_ids = set(samples) - held
            estimate, _ = service_tables(samples, held, metadata, hardware)
            learner = fit_ranker(train_ids, folds, metadata, actual, cases, natural)
            scenarios = scenario_table({q: metadata[q] for q in train_ids},
                                       {q: metadata[q] for q in held}, cases, natural)
            for seed in SEEDS:
                for rate in RATES:
                    for bursty in (False, True):
                        trace = trace_for(held, seed, rate, bursty)
                        durations = vectors(trace, actual)
                        baseline = [actual[q.workload] for q in trace]
                        metrics = {"ect": summarize(replay(trace, baseline, estimate), 25.)}
                        for name in ("empirical-mean", "empirical-tail"):
                            metrics[name] = play(trace, durations, scenarios, name)
                        metrics["learned-regret"] = play(trace, durations, scenarios, None, learner=learner)
                        rows.append({"fold": index, "seed": seed, "rate": rate,
                                     "pattern": "bursty" if bursty else "steady", "metrics": metrics})
        results["natural" if natural else "equal-token"] = {
            "paired_p95_change_pct": median_paired_p95_changes(rows), "runs": rows}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurements", "data", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = screen(args.measurements, args.data)
    write_json(args.out, result)
    for name, group in result.items():
        print(name, group["paired_p95_change_pct"])


if __name__ == "__main__":
    main()
