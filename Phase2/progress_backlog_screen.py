"""Diagnostic screen of the progress-aware backlog estimate (train-only).

Replays the per-fold capability score with the frozen ('plain'), the
progress-aware, and the oracle running-job backlog, and reports the share of
the ECT-to-golden gap each closes on the given cells.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from fit_queue_prior import predicted_output
from online_experiment import write_json
from progress_backlog import WORKERS, ConditionalLength, job_arrays, progress_replay
from representative_tail_screen import RATES, load_all, mixed_trace
import tail_capability_policy as cap

STATE = {}


def build(state, held, seed, rate, bursty):
    samples, hardware, metadata = state["samples"], state["hardware"], state["metadata"]
    train = set(samples) - held
    prior = service_prior(train, metadata, samples, hardware, "ridge")
    trace = mixed_trace(held, metadata, 400, seed, rate, bursty)
    frame = trace_data(held, seed, rate, bursty, metadata, hardware, prior, samples, trace=trace)
    pf = (*frame, cap.capabilities(hardware))
    prefill, per_token, length = job_arrays(trace, metadata, samples, hardware)
    items = [metadata[r.workload] for r in trace]
    extra = (prefill, per_token, length, [x["cls"] for x in items],
             [x["max_tokens"] for x in items], ConditionalLength(train, metadata, samples),
             np.asarray([1. / hardware[w]["decode_tps"] for w in WORKERS]),
             np.asarray([predicted_output(prior, x, x["max_tokens"]) for x in items]))
    return pf, extra


def cell(job):
    if "samples" not in STATE:
        STATE.update(zip(("samples", "folds", "hardware", "metadata"), load_all(*job["paths"])))
    h, seed, rate, bursty = job["key"]
    pf, extra = build(STATE, STATE["folds"][h], seed, rate, bursty)
    theta, target = np.asarray(job["model"]["weights"]), job["model"]["target_s"]
    out = {"key": list(job["key"]), "ect": cap.replay(pf, cap.BASE),
           "cap_check": cap.replay(pf, theta, target)}
    for mode in ("plain", "progress", "oracle-running"):
        out[mode] = progress_replay(pf, theta, target, extra, mode)
        out["ect_" + mode] = progress_replay(pf, cap.BASE, 50., extra, mode)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "golden", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    a = parser.parse_args()
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    golden = {(r["fold"], r["seed"], r["rate"], r["bursty"]): r
              for r in json.loads(a.golden.read_text(encoding="utf-8"))["rows"]}
    paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    jobs = [{"paths": paths, "key": k, "model": fitted[k[0]]["models"]["cap_tauinf"]}
            for k in golden]
    with ProcessPoolExecutor(15) as pool:
        rows = list(pool.map(cell, jobs))
    mismatch = sum(r["plain"] != r["cap_check"] for r in rows)
    summary = {"plain_vs_frozen_replay_mismatches": mismatch}
    for name in ("plain", "progress", "oracle-running", "ect_progress", "ect_oracle-running"):
        closed, vs_ect, vs_cap = [], [], []
        for r in rows:
            g = golden[tuple(r["key"])]
            gap = g["ect"]["p95_s"] - g["golden_guarded"]["p95_s"]
            vs_ect.append(100 * (r[name]["p95_s"] / r["ect"]["p95_s"] - 1))
            vs_cap.append(100 * (r[name]["p95_s"] / r["plain"]["p95_s"] - 1))
            if gap > 1e-6:
                closed.append((r["ect"]["p95_s"] - r[name]["p95_s"]) / gap)
        summary[name] = {"median_p95_vs_ect_pct": round(median(vs_ect), 2),
                         "median_p95_vs_cap_pct": round(median(vs_cap), 2),
                         "cells_worse_than_cap": sum(x > 0 for x in vs_cap),
                         "median_gap_closed": round(median(closed), 3)}
    write_json(a.out, {"interpretation": "Train-only diagnostic on already-inspected cells",
                       "summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
