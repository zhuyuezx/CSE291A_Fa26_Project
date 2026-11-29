"""Nested gate for the progress-aware backlog (see PROGRESS_BACKLOG_GATE.md)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

import numpy as np

from online_experiment import write_json
from progress_backlog import progress_replay
from representative_tail_screen import RATES, SEEDS, baseline_goodserve, load_all, mixed_trace
import tail_capability_policy as cap
from dispatch_tail_search import trace_data
from dispatch_policy_learning import service_prior

STATE = {}


def _state(paths):
    if "samples" not in STATE:
        STATE.update(zip(("samples", "folds", "hardware", "metadata"), load_all(*paths)))
    return STATE


def _build_keys(state, keys, exclude, seed, rate, bursty, requests):
    from fit_queue_prior import predicted_output
    from progress_backlog import WORKERS, ConditionalLength, job_arrays
    samples, hardware, metadata = state["samples"], state["hardware"], state["metadata"]
    train = set(samples) - exclude
    prior = service_prior(train, metadata, samples, hardware, "ridge")
    trace = mixed_trace(keys, metadata, requests, seed, rate, bursty)
    frame = trace_data(keys, seed, rate, bursty, metadata, hardware, prior, samples, trace=trace)
    pf = (*frame, cap.capabilities(hardware))
    prefill, per_token, length = job_arrays(trace, metadata, samples, hardware)
    items = [metadata[r.workload] for r in trace]
    extra = (prefill, per_token, length, [x["cls"] for x in items],
             [x["max_tokens"] for x in items], ConditionalLength(train, metadata, samples),
             np.asarray([1. / hardware[w]["decode_tps"] for w in WORKERS]),
             np.asarray([predicted_output(prior, x, x["max_tokens"]) for x in items]))
    return trace, frame, pf, extra


def objective(theta, traces, references, target):
    losses = []
    for (pf, extra), ref in zip(traces, references):
        row = progress_replay(pf, theta, target, extra, "progress")
        p95 = row["p95_s"] / ref["p95_s"]
        p99 = max(0., row["p99_s"] / ref["p99_s"] - 1.02)
        tail = max(0., row["tail5_mean_s"] / ref["tail5_mean_s"] - 1.02)
        mean = max(0., row["mean_s"] / ref["mean_s"] - 1.03)
        slo = max(0., ref["slo_fraction"] - row["slo_fraction"])
        losses.append(p95 + .5 * p99 + .5 * tail + .2 * mean + 2. * slo)
    losses = np.asarray(losses)
    return float(np.mean(losses) + .5 * np.mean(np.maximum(0., losses - 1.03)))


def fit(traces, references, rng, candidates=120):
    """Same constrained random search as tail_capability_policy.fit."""
    target = float(np.median([cap.replay(pf, cap.BASE)["p95_s"] for pf, _ in traces]))
    seeds = [cap.BASE.copy(),
             np.r_[(.5, 1., 0., 0., 0., 0., 0., 0., .1, 0., 0., 0.), 0., 0.],
             np.r_[(1., .7, 0., 0., 0., 0., 0., 0., .1, 0., 0., 0.), 0., 0.]]
    for s in seeds:
        s[8] = .1
    scored = [(objective(t, traces, references, target), t.copy()) for t in seeds]
    best_loss, best = min(scored, key=lambda r: r[0])
    scale = np.array((.8, .8, .3, .3, .5, .5, .5, 2., .2, .2, .4, .4, 3., 3.))
    for index in range(candidates):
        if index < candidates // 3:
            proposal = seeds[index % len(seeds)] + rng.normal(size=cap.WIDTH) * scale
        else:
            temperature = .5 * (1 - index / candidates) + .08
            proposal = best + rng.normal(size=cap.WIDTH) * scale * temperature
        proposal[:2] = np.clip(proposal[:2], .05, 3.)
        proposal[7] = np.clip(proposal[7], -5., 0.)
        proposal[[2, 3, 5, 10]] = np.maximum(0., proposal[[2, 3, 5, 10]])
        proposal[8] = max(.1, proposal[8])
        proposal[12:] = np.clip(proposal[12:], 0., 10.)
        loss = objective(proposal, traces, references, target)
        if loss < best_loss:
            best_loss, best = loss, proposal
    return {"weights": best.tolist(), "target_s": target, "train_loss": best_loss}


def fold_job(job):
    state = _state(job["paths"])
    held = job["held"]
    folds = state["folds"]
    traces, references = [], []
    for inner_index, inner in enumerate(folds):
        if inner_index == held:
            continue
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace, frame, pf, extra = _build_keys(state, inner, folds[held] | inner,
                                                          seed, rate, bursty, 300)
                    ref = min((cap.replay(pf, cap.BASE),
                               baseline_goodserve(trace, frame, state["hardware"])),
                              key=lambda r: r["p95_s"])
                    traces.append((pf, extra))
                    references.append(ref)
    model = fit(traces, references, np.random.default_rng(2601125 + held))
    frozen = job["frozen"]
    rows = []
    for seed in job["eval_seeds"]:
        for rate in RATES:
            for bursty in (False, True):
                trace, frame, pf, extra = _build_keys(state, folds[held], folds[held],
                                                      seed, rate, bursty, 400)
                ft, fw = frozen["target_s"], np.asarray(frozen["weights"])
                rows.append({
                    "fold": held, "seed": seed, "rate": rate, "bursty": bursty,
                    "ect": cap.replay(pf, cap.BASE),
                    "goodserve": baseline_goodserve(trace, frame, state["hardware"]),
                    "cap_tauinf": cap.replay(pf, fw, ft),
                    "P0": progress_replay(pf, fw, ft, extra, "progress"),
                    "P": progress_replay(pf, np.asarray(model["weights"]), model["target_s"],
                                         extra, "progress")})
    return held, model, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[941, 953])
    a = parser.parse_args()
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    jobs = [{"paths": paths, "held": h, "frozen": fitted[h]["models"]["cap_tauinf"],
             "eval_seeds": a.eval_seeds} for h in range(4)]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(fold_job, jobs))
    rows = [r for _, _, rr in results for r in rr]
    summary = {}
    for name in ("P", "P0", "cap_tauinf"):
        summary[name] = {}
        for ref in ("ect", "goodserve", "cap_tauinf"):
            ch = [100 * (r[name]["p95_s"] / r[ref]["p95_s"] - 1) for r in rows]
            summary[name][ref] = (round(median(ch), 2), sum(c > 0 for c in ch))
        tgt = [r for r in rows if r["rate"] == .18 and r["bursty"]]
        summary[name]["target"] = {m: round(float(np.mean([r[name][m] for r in tgt])), 3)
                                   for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}
    write_json(a.out, {"gate": "PROGRESS_BACKLOG_GATE.md", "eval_seeds": a.eval_seeds,
                       "summary": summary,
                       "models": {h: m for h, m, _ in results}, "rows": rows})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
