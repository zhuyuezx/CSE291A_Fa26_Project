"""Nested train-only screen of per-worker queue ordering with aging.

See QUEUE_ORDER_GATE.md. Routing is the per-fold early-binding capability
score. Each worker serves its committed queue by ``estimate - alpha * waited``
(nonpreemptive). ``(alpha, backlog)`` is chosen per fold on inner training
traces only, then evaluated on the held fold's 48 standard cells.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import (RATES, SEEDS, baseline_goodserve,
                                        load_all, mixed_trace)
import tail_capability_policy as cap
from tail_externality_critic import _summary

ALPHAS = (0.05, 0.1, 0.2, 0.5, 1., 2., math.inf)
BACKLOGS = ("total", "ahead")
STATE = {}


def aging_replay(data, theta, tail_target, alpha=math.inf, backlog="total"):
    """Early binding; each worker serves its queue by est - alpha * waited.

    ``alpha = inf`` is FIFO and reproduces ``tail_capability_policy.replay``.
    """
    arrivals, estimate, actual, long_output, capability = data
    n = len(arrivals)
    running = [None, None, None]      # (start, finish, est)
    queued = [[], [], []]             # (est, enqueue_time, index)
    response = np.full(n, np.nan)

    def key(job, t):
        est, enq, index = job
        if math.isinf(alpha):
            return (enq, index)
        return (est - alpha * (t - enq), index)

    def advance(t):
        for j in range(3):
            while True:
                if running[j] is not None and running[j][1] <= t:
                    free = running[j][1]
                    running[j] = None
                else:
                    break
                if queued[j]:
                    k = min(range(len(queued[j])), key=lambda m: key(queued[j][m], free))
                    est, _, i = queued[j].pop(k)
                    running[j] = (free, free + actual[i, j], est)
                    response[i] = running[j][1] - arrivals[i]

    for i, now in enumerate(arrivals):
        advance(now)
        waits = np.zeros(3)
        for j in range(3):
            if running[j] is not None:
                waits[j] += max(0., running[j][2] - (now - running[j][0]))
            if backlog == "total" or math.isinf(alpha):
                waits[j] += sum(q[0] for q in queued[j])
            else:
                mine = estimate[i, j]
                waits[j] += sum(q[0] for q in queued[j]
                                if q[0] - alpha * (now - q[1]) <= mine)
        j = int(np.argmin(cap.features(estimate[i], waits, long_output[i], tail_target,
                                       capability) @ theta))
        if running[j] is None and not queued[j]:
            running[j] = (now, now + actual[i, j], estimate[i, j])
            response[i] = running[j][1] - now
        else:
            queued[j].append((estimate[i, j], now, i))
    advance(math.inf)
    return _summary(response)


def tail_loss(row, ref):
    p95 = row["p95_s"] / ref["p95_s"]
    p99 = max(0., row["p99_s"] / ref["p99_s"] - 1.02)
    tail = max(0., row["tail5_mean_s"] / ref["tail5_mean_s"] - 1.02)
    mean = max(0., row["mean_s"] / ref["mean_s"] - 1.03)
    slo = max(0., ref["slo_fraction"] - row["slo_fraction"])
    return p95 + .5 * p99 + .5 * tail + .2 * mean + 2. * slo


def _load(args):
    if "samples" not in STATE:
        STATE.update(zip(("samples", "folds", "hardware", "metadata"),
                         load_all(args["old"], args["plan"], args["root"], args["data"])))
    return STATE


def _frames(state, keys, exclude, requests, seeds=SEEDS):
    samples, hardware, metadata = state["samples"], state["hardware"], state["metadata"]
    prior = service_prior(set(samples) - exclude, metadata, samples, hardware, "ridge")
    caps = cap.capabilities(hardware)
    for seed in seeds:
        for rate in RATES:
            for bursty in (False, True):
                trace = mixed_trace(keys, metadata, requests, seed, rate, bursty)
                frame = trace_data(keys, seed, rate, bursty, metadata, hardware,
                                   prior, samples, trace=trace)
                yield (seed, rate, bursty), trace, frame, (*frame, caps)


def fold_job(args):
    state = _load(args)
    held = args["held"]
    folds, hardware = state["folds"], state["hardware"]
    model = args["model"]
    theta, target = np.asarray(model["weights"]), model["target_s"]
    configs = [(a, b) for a in ALPHAS for b in BACKLOGS if not (math.isinf(a) and b == "ahead")]
    losses = {c: [] for c in configs}
    ratios = {c: [] for c in configs}
    for inner_index, inner in enumerate(folds):
        if inner_index == held:
            continue
        for _, trace, frame, pf in _frames(state, inner, folds[held] | inner,
                                           args["train_requests"]):
            ref = min((cap.replay(pf, cap.BASE), baseline_goodserve(trace, frame, hardware)),
                      key=lambda row: row["p95_s"])
            fifo = aging_replay(pf, theta, target, math.inf, "total")
            for c in configs:
                row = aging_replay(pf, theta, target, *c)
                losses[c].append(tail_loss(row, ref))
                ratios[c].append([row[m] / fifo[m] for m in ("p95_s", "p99_s", "mean_s")])
    inner = {f"{a}|{b}": float(np.mean(v) + .5 * np.mean(np.maximum(0., np.asarray(v) - 1.03)))
             for (a, b), v in losses.items()}
    if args["selection"] == "multi":
        means = {c: np.mean(ratios[c], axis=0) for c in configs if c[1] == "total"}
        feasible = [c for c, r in means.items() if r[0] <= 1.00 and r[1] <= 1.02]
        chosen = min(feasible, key=lambda c: (means[c][2], -c[0]))
        inner = {f"{c[0]}|{c[1]}": means[c].tolist() for c in means}
    else:
        chosen = min(configs, key=lambda c: inner[f"{c[0]}|{c[1]}"])
    runs = []
    for key, trace, frame, pf in _frames(state, folds[held], folds[held], args["eval_requests"],
                                         tuple(args["eval_seeds"])):
        row = {"seed": key[0], "rate": key[1], "pattern": "bursty" if key[2] else "steady",
               "ect": cap.replay(pf, cap.BASE),
               "goodserve": baseline_goodserve(trace, frame, hardware),
               "cap_tauinf": cap.replay(pf, theta, target),
               "Q": aging_replay(pf, theta, target, *chosen)}
        for c in configs:
            row[f"grid_{c[0]}|{c[1]}"] = aging_replay(pf, theta, target, *c)
        runs.append(row)
    return held, {"chosen": f"{chosen[0]}|{chosen[1]}", "inner_loss": inner, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--train-requests", type=int, default=300)
    parser.add_argument("--eval-requests", type=int, default=400)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--selection", choices=("tail", "multi"), default="tail")
    a = parser.parse_args()
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    base = {"old": a.old_measurements, "plan": a.new_plan, "root": a.new_root,
            "data": a.data, "train_requests": a.train_requests,
            "eval_requests": a.eval_requests, "eval_seeds": a.eval_seeds,
            "selection": a.selection}
    with ProcessPoolExecutor(4) as pool:
        folds = dict(pool.map(fold_job, [dict(base, held=h,
                                                model=fitted[h]["models"]["cap_tauinf"])
                                           for h in range(4)]))
    rows = [r for h in range(4) for r in folds[h]["runs"]]
    summary = {}
    for name in ["Q"] + sorted(k for k in rows[0] if k.startswith("grid_")):
        summary[name] = {}
        for ref in ("ect", "goodserve", "cap_tauinf"):
            change = [100 * (r[name]["p95_s"] / r[ref]["p95_s"] - 1) for r in rows]
            summary[name][ref] = (round(median(change), 2), sum(c > 0 for c in change))
            if ref == "cap_tauinf":
                for m in ("p99_s", "mean_s"):
                    ch = [100 * (r[name][m] / r[ref][m] - 1) for r in rows]
                    summary[name][f"cap_tauinf_{m}_median_change_pct"] = round(median(ch), 2)
        target = [r for r in rows if r["rate"] == .18 and r["pattern"] == "bursty"]
        summary[name]["target"] = {m: round(float(np.mean([r[name][m] for r in target])), 3)
                                   for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}
    target = [r for r in rows if r["rate"] == .18 and r["pattern"] == "bursty"]
    summary["cap_tauinf_target"] = {m: round(float(np.mean([r["cap_tauinf"][m] for r in target])), 3)
                                    for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}
    write_json(a.out, {"interpretation": "Train-only nested screen; not physical evidence",
                       "gate": "QUEUE_ORDER_GATE.md",
                       "chosen_by_fold": [folds[h]["chosen"] for h in range(4)],
                       "summary": summary, "folds": folds})
    print("chosen by fold", [folds[h]["chosen"] for h in range(4)])
    for name, value in summary.items():
        print(name, value)


if __name__ == "__main__":
    main()
