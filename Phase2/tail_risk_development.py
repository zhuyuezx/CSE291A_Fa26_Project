"""Nested train-only screen of the risk-aware score (see TAIL_RISK_GATE.md).

Per held fold: refit (a) the frozen protocol's capability score with the
original 120-candidate random search and two training seeds (`cap_tauinf`),
(b) ablation O: 14 capability weights, ES, four seeds, and (c) primary R:
16 weights, ES, four seeds. Evaluate on the held fold's 12 traces of 400
requests (identical to the late-binding screen). No final-test data is read.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import (RATES, SEEDS, baseline_goodserve,
                                        load_all, mixed_trace)
import tail_capability_policy as cap
from tail_risk_policy import class_output_std, es_fit, replay, sigma_matrix

TRAIN_SEEDS_ES = (811, 823, 837, 853)
STATE = {}


def _load(args):
    if "samples" not in STATE:
        STATE.update(zip(("samples", "folds", "hardware", "metadata"),
                         load_all(args["old"], args["plan"], args["root"], args["data"])))
    return STATE


def _frames(state, keys, exclude, requests, seeds, output_mode):
    samples, hardware, metadata = state["samples"], state["hardware"], state["metadata"]
    train_ids = set(samples) - exclude
    prior = service_prior(train_ids, metadata, samples, hardware, output_mode)
    std = class_output_std(train_ids, metadata, samples)
    caps = cap.capabilities(hardware)
    out = []
    for seed in seeds:
        for rate in RATES:
            for bursty in (False, True):
                trace = mixed_trace(keys, metadata, requests, seed, rate, bursty)
                frame = trace_data(keys, seed, rate, bursty, metadata, hardware,
                                   prior, samples, trace=trace)
                sig = sigma_matrix(trace, metadata, hardware, std)
                out.append(((seed, rate, bursty), trace, frame, (*frame, caps, sig)))
    return out


def fit_job(args):
    state = _load(args)
    held, config = args["held"], args["config"]
    folds, hardware = state["folds"], state["hardware"]
    seeds = SEEDS if config == "cap_tauinf" else TRAIN_SEEDS_ES
    training, references = [], []
    for inner_index, inner in enumerate(folds):
        if inner_index == held:
            continue
        for _, trace, frame, rf in _frames(state, inner, folds[held] | inner,
                                           args["train_requests"], seeds,
                                           args["output_mode"]):
            ect = replay(rf, cap.BASE)
            goodserve = baseline_goodserve(trace, frame, hardware)
            references.append(min((ect, goodserve), key=lambda row: row["p95_s"]))
            training.append(rf if config != "cap_tauinf" else rf[:5])
    rng = np.random.default_rng(2601125 + held)
    if config == "cap_tauinf":
        model = cap.fit(training, references, rng, args["candidates"], stable=True)
    else:
        model = es_fit(training, references, rng, width=16 if config == "R" else 14,
                       generations=args["generations"])
    model["config"] = config
    return held, config, model


def eval_job(args):
    state = _load(args)
    held, models = args["held"], args["models"]
    folds, hardware = state["folds"], state["hardware"]
    runs = []
    for key, trace, frame, rf in _frames(state, folds[held], folds[held],
                                         args["eval_requests"], SEEDS,
                                         args["output_mode"]):
        row = {"seed": key[0], "rate": key[1], "pattern": "bursty" if key[2] else "steady",
               "ect": replay(rf, cap.BASE),
               "goodserve": baseline_goodserve(trace, frame, hardware)}
        for name, model in models.items():
            row[name] = replay(rf, np.asarray(model["weights"]), model["target_s"],
                               capture=True)
        runs.append(row)
    return held, runs


def develop(args, workers):
    configs = ("cap_tauinf", "O", "R")
    models = {h: {} for h in range(4)}
    with ProcessPoolExecutor(workers) as pool:
        for held, config, model in pool.map(
                fit_job, [dict(args, held=h, config=c) for h in range(4) for c in configs]):
            models[held][config] = model
            print(f"fold {held} {config} inner loss {model['train_loss']:.4f}", flush=True)
        evaluated = dict(pool.map(eval_job, [dict(args, held=h, models=models[h])
                                             for h in range(4)]))
    rows = [row for h in range(4) for row in evaluated[h]]
    summary = {}
    for cand in ("R", "O", "cap_tauinf"):
        summary[cand] = {}
        for ref in ("ect", "goodserve", "cap_tauinf", "O"):
            change = [100 * (r[cand]["p95_s"] / r[ref]["p95_s"] - 1) for r in rows]
            summary[cand][ref] = {"median_p95_change_pct": median(change),
                                  "regression_cells": sum(c > 0 for c in change)}
        target = [r for r in rows if r["rate"] == .18 and r["pattern"] == "bursty"]
        summary[cand]["target_bursty_mean"] = {
            m: float(np.mean([r[cand][m] for r in target]))
            for m in ("p95_s", "p99_s", "mean_s", "tail5_mean_s", "slo_fraction")}
    return {"interpretation": "Train-ID-only simulated nested cross-fold development; "
                              "repeated prompts; not physical evidence",
            "gate": "TAIL_RISK_GATE.md; applies to R only",
            "summary": summary,
            "folds": [{"fold": h, "models": models[h], "runs": evaluated[h]}
                      for h in range(4)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=120)
    parser.add_argument("--train-requests", type=int, default=300)
    parser.add_argument("--eval-requests", type=int, default=400)
    parser.add_argument("--output-mode", choices=("class-median", "ridge"), default="ridge")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--generations", type=int, default=40)
    a = parser.parse_args()
    args = {"old": a.old_measurements, "plan": a.new_plan, "root": a.new_root,
            "data": a.data, "candidates": a.candidates,
            "train_requests": a.train_requests, "eval_requests": a.eval_requests,
            "output_mode": a.output_mode, "generations": a.generations}
    result = develop(args, a.workers)
    write_json(a.out, result)
    for cand, rows in result["summary"].items():
        print(cand, rows)


if __name__ == "__main__":
    main()
