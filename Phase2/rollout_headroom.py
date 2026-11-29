"""Train-only headroom diagnostic for one-step rollout (lookahead) routing.

At each arrival, try each worker for the current request, continue the next
H arrivals with the base capability policy, and keep the worker whose
rollout has the lowest tail loss  sum(max(0, r - T)) + 0.1 * sum(r)  over the
current and rolled-out requests. Variants:

- ``oracle``: future arrivals AND true service times are known (upper bound);
- ``known-arrivals``: future arrivals known, service times are predictions.

Neither is deployable; a deployable version must sample future arrivals.
"""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import RATES, load_all, mixed_trace
import tail_capability_policy as cap
from tail_externality_critic import _summary


def _waits(queue, now):
    w = np.zeros(3)
    for j in range(3):
        for start, finish, est in queue[j]:
            if finish > now:
                w[j] += max(0., est - max(0., now - start))
    return w


def _assign(queue, available, j, now, est, true):
    start = max(now, available[j])
    finish = start + true
    available[j] = finish
    queue[j].append((start, finish, est))
    return finish


def rollout_replay(data, theta, target, horizon, variant, tail_T):
    arrivals, estimate, actual, long_output, caps = data
    outcome = actual if variant == "oracle" else estimate
    n = len(arrivals)
    queue = [[], [], []]
    available = np.zeros(3)
    response = np.empty(n)
    for i, now in enumerate(arrivals):
        for j in range(3):
            queue[j] = [job for job in queue[j] if job[1] > now]
        best, best_loss = None, np.inf
        for first in range(3):
            q = [list(x) for x in queue]
            av = available.copy()
            if variant != "oracle":
                # The model cannot see true finish times of running jobs.
                q = [[(s, s + e if s <= now else s + e, e) for s, f, e in x] for x in q]
                av = np.array([max([now] + [f for _, f, _ in x]) for x in q])
            loss = 0.
            f = _assign(q, av, first, now, estimate[i, first], outcome[i, first])
            r = f - now
            loss += max(0., r - tail_T) + .1 * r
            for k in range(i + 1, min(n, i + 1 + horizon)):
                t = arrivals[k]
                w = _waits(q, t)
                j = int(np.argmin(cap.features(estimate[k], w, long_output[k], target,
                                               caps) @ theta))
                f = _assign(q, av, j, t, estimate[k, j], outcome[k, j])
                r = f - t
                loss += max(0., r - tail_T) + .1 * r
            if loss < best_loss:
                best, best_loss = first, loss
        finish = _assign(queue, available, best, now, estimate[i, best], actual[i, best])
        response[i] = finish - now
    return _summary(response)


STATE = {}


def cell_job(job):
    if "samples" not in STATE:
        STATE.update(zip(("samples", "folds", "hardware", "metadata"),
                         load_all(*job["paths"])))
    samples, folds, hardware, metadata = (STATE[k] for k in
                                          ("samples", "folds", "hardware", "metadata"))
    h, seed, rate, bursty = job["fold"], job["seed"], job["rate"], job["bursty"]
    held = folds[h]
    theta, target = np.asarray(job["model"]["weights"]), job["model"]["target_s"]
    prior = service_prior(set(samples) - held, metadata, samples, hardware, "ridge")
    trace = mixed_trace(held, metadata, 400, seed, rate, bursty)
    frame = trace_data(held, seed, rate, bursty, metadata, hardware, prior, samples,
                       trace=trace)
    pf = (*frame, cap.capabilities(hardware))
    row = {"fold": h, "seed": seed, "rate": rate, "bursty": bursty,
           "ect": cap.replay(pf, cap.BASE), "cap": cap.replay(pf, theta, target)}
    for variant in ("oracle", "known-arrivals"):
        row[variant] = rollout_replay(pf, theta, target, job["horizon"], variant, target)
    return row


def main():
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[907, 919])
    parser.add_argument("--workers", type=int, default=15)
    a = parser.parse_args()
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    jobs = [{"paths": paths, "fold": h, "seed": seed, "rate": rate, "bursty": bursty,
             "model": fitted[h]["models"]["cap_tauinf"], "horizon": a.horizon}
            for h in range(4) for seed in a.seeds for rate in RATES
            for bursty in (False, True)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(cell_job, jobs))
    summary = {}
    for name in ("cap", "oracle", "known-arrivals"):
        summary[name] = {}
        for ref in ("ect", "cap"):
            ch = [100 * (r[name]["p95_s"] / r[ref]["p95_s"] - 1) for r in rows]
            summary[name][ref] = (round(median(ch), 2), sum(c > 0 for c in ch))
        tgt = [r for r in rows if r["rate"] == .18 and r["bursty"]]
        summary[name]["target"] = {m: round(float(np.mean([r[name][m] for r in tgt])), 3)
                                   for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}
    write_json(a.out, {"interpretation": "Train-only rollout headroom; oracle variants use "
                                         "unavailable future knowledge",
                       "horizon": a.horizon, "summary": summary, "rows": rows})
    for k, v in summary.items():
        print(k, v)


if __name__ == "__main__":
    main()
