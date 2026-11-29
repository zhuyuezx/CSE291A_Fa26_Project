"""Nested train-only cross-fold screen of bounded-commitment capability routing.

Protocol mirrors tail_shape_development.py: for each held fold, fit on 300-
request traces from the other three folds (service prior excludes the held and
inner fold), then evaluate 400-request traces of the held fold. For every tau
the 14 score coefficients are refitted; (tau, mode) is chosen per fold by
inner training loss only. ECT with pure late binding (tau=0, wait and
work-conserving modes) are prespecified, parameter-free baselines. No frozen final-test request or outcome is read.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from late_binding_policy import fit, lb_replay
from online_experiment import write_json
from representative_tail_screen import (RATES, SEEDS, baseline_goodserve,
                                        load_all, mixed_trace)
from tail_capability_policy import BASE, capabilities

CONFIGS = ((math.inf, "wait"),) + tuple((t, m) for m in ("wait", "conserve")
                                        for t in (0., 5., 15., 30.))


def label(tau, mode):
    return "cap_tauinf" if math.isinf(tau) else f"cap_{mode}{tau:g}"
STATE = {}


def _load(args):
    if "samples" not in STATE:
        STATE.update(zip(("samples", "folds", "hardware", "metadata"),
                         load_all(args["old"], args["plan"], args["root"], args["data"])))
    return STATE


def _frames(state, keys, exclude, requests, output_mode):
    samples, hardware, metadata = state["samples"], state["hardware"], state["metadata"]
    prior = service_prior(set(samples) - exclude, metadata, samples, hardware, output_mode)
    caps = capabilities(hardware)
    out = []
    for seed in SEEDS:
        for rate in RATES:
            for bursty in (False, True):
                trace = mixed_trace(keys, metadata, requests, seed, rate, bursty)
                frame = trace_data(keys, seed, rate, bursty, metadata, hardware,
                                   prior, samples, trace=trace)
                out.append(((seed, rate, bursty), trace, frame, (*frame, caps)))
    return out


def fit_job(args):
    state = _load(args)
    held, tau, mode = args["held"], args["tau"], args["mode"]
    folds, hardware = state["folds"], state["hardware"]
    training, references = [], []
    for inner_index, inner in enumerate(folds):
        if inner_index == held:
            continue
        for _, trace, frame, pf in _frames(state, inner, folds[held] | inner,
                                           args["train_requests"], args["output_mode"]):
            ect = lb_replay(pf, BASE)
            goodserve = baseline_goodserve(trace, frame, hardware)
            training.append(pf)
            references.append(min((ect, goodserve), key=lambda row: row["p95_s"]))
    model = fit(training, references, np.random.default_rng(2601125 + held), tau,
                args["candidates"], mode)
    return held, label(tau, mode), model


def eval_job(args):
    state = _load(args)
    held, models = args["held"], args["models"]
    folds, hardware = state["folds"], state["hardware"]
    runs = []
    for key, trace, frame, pf in _frames(state, folds[held], folds[held],
                                         args["eval_requests"], args["output_mode"]):
        row = {"seed": key[0], "rate": key[1], "pattern": "bursty" if key[2] else "steady",
               "ect": lb_replay(pf, BASE),
               "ect_wait0": lb_replay(pf, BASE, 50., 0., mode="wait"),
               "ect_conserve0": lb_replay(pf, BASE, 50., 0., mode="conserve"),
               "goodserve": baseline_goodserve(trace, frame, hardware)}
        for name, model in models.items():
            tau = math.inf if model["tau_s"] is None else model["tau_s"]
            row[name] = lb_replay(pf, np.asarray(model["weights"]), model["target_s"],
                                  tau, capture=True, mode=model["mode"])
        runs.append(row)
    return held, runs


def develop(args, workers):
    jobs = [dict(args, held=h, tau=t, mode=m) for h in range(4) for t, m in CONFIGS]
    models = {h: {} for h in range(4)}
    with ProcessPoolExecutor(workers) as pool:
        for held, name, model in pool.map(fit_job, jobs):
            models[held][name] = model
            print(f"fold {held} {name} inner loss {model['train_loss']:.4f}", flush=True)
        evaluated = dict(pool.map(eval_job, [dict(args, held=h, models=models[h])
                                             for h in range(4)]))
    folds = []
    for held in range(4):
        selected = min(models[held], key=lambda name: models[held][name]["train_loss"])
        for row in evaluated[held]:
            row["selected"] = row[selected]
        folds.append({"fold": held, "selected": selected,
                      "models": models[held],
                      "runs": evaluated[held]})
    rows = [row for fold in folds for row in fold["runs"]]
    candidates = (["selected"] + [label(t, m) for t, m in CONFIGS]
                  + ["ect_wait0", "ect_conserve0"])
    summary = {}
    for cand in candidates:
        summary[cand] = {}
        for ref in ("ect", "ect_conserve0", "ect_wait0", "cap_tauinf", "goodserve"):
            change = [100 * (r[cand]["p95_s"] / r[ref]["p95_s"] - 1) for r in rows]
            summary[cand][ref] = {"median_p95_change_pct": median(change),
                                  "regression_cells": sum(c > 0 for c in change)}
        target = [r for r in rows if r["rate"] == .18 and r["pattern"] == "bursty"]
        summary[cand]["target_bursty_mean"] = {
            m: float(np.mean([r[cand][m] for r in target]))
            for m in ("p95_s", "p99_s", "mean_s", "tail5_mean_s", "slo_fraction")}
    return {"interpretation": "Train-ID-only simulated nested cross-fold development; "
                              "repeated prompts; not physical evidence",
            "configs": [label(t, m) for t, m in CONFIGS], "candidates": args["candidates"],
            "train_requests": args["train_requests"], "eval_requests": args["eval_requests"],
            "output_prior_selection": args["output_mode"],
            "selected_by_fold": [f["selected"] for f in folds],
            "summary": summary, "folds": folds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=120)
    parser.add_argument("--train-requests", type=int, default=300)
    parser.add_argument("--eval-requests", type=int, default=400)
    parser.add_argument("--output-mode", choices=("class-median", "ridge"), default="ridge")
    parser.add_argument("--workers", type=int, default=15)
    a = parser.parse_args()
    args = {"old": a.old_measurements, "plan": a.new_plan, "root": a.new_root,
            "data": a.data, "candidates": a.candidates,
            "train_requests": a.train_requests, "eval_requests": a.eval_requests,
            "output_mode": a.output_mode}
    result = develop(args, a.workers)
    write_json(a.out, result)
    for cand, rows in result["summary"].items():
        print(cand, {k: (round(v["median_p95_change_pct"], 2), v["regression_cells"])
                     if "median_p95_change_pct" in v else
                     {m: round(x, 3) for m, x in v.items()} for k, v in rows.items()})
    print("selected by fold", result["selected_by_fold"])


if __name__ == "__main__":
    main()
