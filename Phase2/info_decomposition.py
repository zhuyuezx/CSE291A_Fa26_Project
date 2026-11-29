"""Which information closes the gap to golden? Train-only decomposition.

On the 48 fresh cells (seeds 907/919), replay the per-fold capability score
with four information sets: neither, oracle new-request service only (A),
oracle backlog only (B: each worker's true remaining committed work), and
both. Reports the fraction of the ECT-to-golden_guarded gap each one closes,
using the golden values saved by golden_gap.py for the same cells.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import load_all, mixed_trace
import tail_capability_policy as cap
from tail_externality_critic import _summary

STATE = {}


def info_replay(data, theta, target, oracle_new, oracle_backlog, part="all"):
    arrivals, estimate, actual, long_output, caps = data
    queue = [[], [], []]
    available = np.zeros(3)
    response = np.empty(len(arrivals))
    for i, now in enumerate(arrivals):
        if oracle_backlog and part == "all":
            waits = np.maximum(0., available - now)
        elif oracle_backlog:
            # part == "running": true remainder of the running job, queued jobs estimated;
            # part == "queued": running job estimated, queued jobs at true duration.
            waits = np.zeros(3)
            for j in range(3):
                queue[j] = [x for x in queue[j] if x[1] > now]
                for s, f, e in queue[j]:
                    if s <= now:
                        waits[j] += (f - now) if part == "running" else max(0., e - (now - s))
                    else:
                        waits[j] += e if part == "running" else (f - s)
        else:
            waits = np.zeros(3)
            for j in range(3):
                queue[j] = [x for x in queue[j] if x[1] > now]
                waits[j] = sum(max(0., e - max(0., now - s)) for s, f, e in queue[j])
        service = actual[i] if oracle_new else estimate[i]
        j = int(np.argmin(cap.features(service, waits, long_output[i], target, caps) @ theta))
        start = max(now, available[j])
        available[j] = start + actual[i, j]
        queue[j].append((start, available[j], estimate[i, j]))
        response[i] = available[j] - now
    return _summary(response)


def cell(job):
    if "samples" not in STATE:
        STATE.update(zip(("samples", "folds", "hardware", "metadata"), load_all(*job["paths"])))
    samples, folds, hardware, metadata = (STATE[k] for k in
                                          ("samples", "folds", "hardware", "metadata"))
    h, seed, rate, bursty = job["key"]
    held = folds[h]
    theta, target = np.asarray(job["model"]["weights"]), job["model"]["target_s"]
    prior = service_prior(set(samples) - held, metadata, samples, hardware, "ridge")
    trace = mixed_trace(held, metadata, 400, seed, rate, bursty)
    pf = (*trace_data(held, seed, rate, bursty, metadata, hardware, prior, samples,
                      trace=trace), cap.capabilities(hardware))
    out = {"key": list(job["key"])}
    for name, a, b in (("none", False, False), ("new", True, False),
                       ("backlog", False, True), ("both", True, True)):
        out[name] = info_replay(pf, theta, target, a, b)
    out["backlog_running"] = info_replay(pf, theta, target, False, True, "running")
    out["backlog_queued"] = info_replay(pf, theta, target, False, True, "queued")
    out["ect"] = cap.replay(pf, cap.BASE)
    out["ect_backlog"] = info_replay(pf, cap.BASE, 50., False, True)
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
    summary = {}
    for name in ("none", "new", "backlog", "backlog_running", "backlog_queued", "both",
                 "ect_backlog"):
        closed, change = [], []
        for r in rows:
            g = golden[tuple(r["key"])]
            gap = g["ect"]["p95_s"] - g["golden_guarded"]["p95_s"]
            change.append(100 * (r[name]["p95_s"] / r["ect"]["p95_s"] - 1))
            if gap > 1e-6:
                closed.append((r["ect"]["p95_s"] - r[name]["p95_s"]) / gap)
        summary[name] = {"median_p95_vs_ect_pct": round(median(change), 2),
                         "median_gap_closed": round(median(closed), 3)}
    write_json(a.out, {"interpretation": "Train-only information decomposition; oracle "
                                         "inputs are unavailable to a real router",
                       "summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
