"""Small arithmetic fast path for the exploratory six-parameter policy."""

import argparse
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np


def choose_fast(service, wait, long_output, theta, tail_target):
    winner = 0
    best = math.inf
    for j in range(len(service)):
        s, q = service[j], wait[j]
        bias = 0. if j == 0 else theta[4 + j - 1]
        score = (s + theta[0] * q + theta[1] * q * s / tail_target
                 + theta[2] * max(0., q + s - tail_target)
                 + theta[3] * long_output * s + bias)
        if score < best:
            winner, best = j, score
    return winner


def choose_numpy(service, wait, long_output, theta, tail_target):
    s, q = np.asarray(service), np.asarray(wait)
    score = (s + theta[0] * q + theta[1] * q * s / tail_target
             + theta[2] * np.maximum(0., q + s - tail_target)
             + theta[3] * long_output * s
             + np.asarray((0., theta[4], theta[5])))
    return int(np.argmin(score))


def benchmark(theta, tail_target):
    samples = []
    for i in range(11000):
        service = (2. + i % 7, 3. + i % 5, 1. + i % 11)
        wait = (float(i % 3), float(i % 13), float(i % 17))
        long_output = i % 4 == 0
        if choose_fast(service, wait, long_output, theta, tail_target) !=\
                choose_numpy(service, wait, long_output, theta, tail_target):
            raise AssertionError("Fast and NumPy decisions disagree")
        start = time.perf_counter_ns()
        choose_fast(service, wait, long_output, theta, tail_target)
        if i >= 1000:
            samples.append((time.perf_counter_ns() - start) / 1000)
    samples.sort()
    return {"choose_only_p50_us": statistics.median(samples),
            "choose_only_p95_us": samples[math.ceil(.95 * len(samples)) - 1],
            "samples": len(samples),
            "warning": "Local choose-only loop; excludes state construction, locks, logging and network"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True)
    args = parser.parse_args()
    screen = json.loads(args.screen.read_text(encoding="utf-8"))
    for fold in screen["folds"]:
        print(fold["fold"], benchmark(fold["theta"], 25.))


if __name__ == "__main__":
    main()
