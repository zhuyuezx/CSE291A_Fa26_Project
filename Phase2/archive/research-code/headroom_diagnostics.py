"""Train-only diagnostics on the 48 held-out development cells.

D1 (information): replay ECT and the per-fold `cap_tauinf` score with the
true modeled service (estimate = actual) instead of the predicted service.
D2 (scheduling): keep early binding, but run each worker's committed queue
in shortest-predicted-service-first order (nonpreemptive) instead of FIFO.
Neither is a deployable result; they locate where p95 headroom lies.
"""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import RATES, SEEDS, load_all, mixed_trace
import tail_capability_policy as cap
from tail_externality_critic import _summary


def sjf_replay(data, theta, tail_target, order="sjf"):
    """Early binding; each worker serves its committed queue SJF or FIFO.

    The score sees each worker's total estimated backlog (running remainder
    plus queued estimates), exactly as in the FIFO replay.
    """
    arrivals, estimate, actual, long_output, capability = data
    n = len(arrivals)
    running = [None, None, None]        # (start, finish, est, i)
    queued = [[], [], []]               # (est, arrival_index, i)
    response = np.full(n, np.nan)

    def advance(t):
        for j in range(3):
            while True:
                if running[j] is not None and running[j][1] <= t:
                    free = running[j][1]
                    running[j] = None
                else:
                    free = None
                if running[j] is None and queued[j]:
                    start = free if free is not None else t
                    if order == "sjf":
                        k = min(range(len(queued[j])), key=lambda m: queued[j][m][:2])
                    else:
                        k = min(range(len(queued[j])), key=lambda m: queued[j][m][1])
                    est, _, i = queued[j].pop(k)
                    running[j] = (start, start + actual[i, j], est, i)
                    response[i] = running[j][1] - arrivals[i]
                    if running[j][1] <= t:
                        continue
                break

    for i, now in enumerate(arrivals):
        advance(now)
        waits = np.zeros(3)
        for j in range(3):
            if running[j] is not None:
                waits[j] += max(0., running[j][2] - (now - running[j][0]))
            waits[j] += sum(q[0] for q in queued[j])
        j = int(np.argmin(cap.features(estimate[i], waits, long_output[i], tail_target,
                                       capability) @ theta))
        queued[j].append((estimate[i, j], i, i))
        advance(now)
    advance(float("inf"))
    return _summary(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    a = parser.parse_args()
    samples, folds, hardware, metadata = load_all(a.old_measurements, a.new_plan,
                                                  a.new_root, a.data)
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    caps = cap.capabilities(hardware)
    rows = []
    for held_index, held in enumerate(folds):
        model = fitted[held_index]["models"]["cap_tauinf"]
        theta, target = np.asarray(model["weights"]), model["target_s"]
        prior = service_prior(set(samples) - held, metadata, samples, hardware, "ridge")
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, 400, seed, rate, bursty)
                    frame = trace_data(held, seed, rate, bursty, metadata, hardware,
                                       prior, samples, trace=trace)
                    arrivals, estimate, actual, long_output = frame
                    pf = (*frame, caps)
                    oracle = (arrivals, actual, actual, long_output, caps)
                    rows.append({
                        "fold": held_index, "seed": seed, "rate": rate, "bursty": bursty,
                        "ect": cap.replay(pf, cap.BASE),
                        "cap": cap.replay(pf, theta, target),
                        "ect_oracle": cap.replay(oracle, cap.BASE),
                        "cap_oracle": cap.replay(oracle, theta, target),
                        "ect_fifo_check": sjf_replay(pf, cap.BASE, 50., "fifo"),
                        "ect_sjf": sjf_replay(pf, cap.BASE, 50., "sjf"),
                        "cap_sjf": sjf_replay(pf, theta, target, "sjf"),
                    })
    summary = {}
    for name in ("cap", "ect_oracle", "cap_oracle", "ect_sjf", "cap_sjf", "ect_fifo_check"):
        summary[name] = {}
        for ref in ("ect", "cap"):
            change = [100 * (r[name]["p95_s"] / r[ref]["p95_s"] - 1) for r in rows]
            summary[name][ref] = {"median_p95_change_pct": median(change),
                                  "regression_cells": sum(c > 0 for c in change)}
        target = [r for r in rows if r["rate"] == .18 and r["bursty"]]
        summary[name]["target_bursty_mean"] = {
            m: float(np.mean([r[name][m] for r in target]))
            for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}
    write_json(a.out, {"interpretation": "Train-only diagnostics; oracle uses unavailable "
                                         "service knowledge; not deployable evidence",
                       "summary": summary, "rows": rows})
    for name, value in summary.items():
        print(name, value)


if __name__ == "__main__":
    main()
