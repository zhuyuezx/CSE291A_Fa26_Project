"""How close do online routers get to the best feasible (golden) schedule?

Train-only, on the 48 fresh development cells (seeds 907/919 by default).
For every 400-request trace:

- ``lower_bound``: no-queue p95 (each request on its fastest worker, no
  contention). Not attainable; a hard floor for any router.
- ``golden_unconstrained``: best-found hindsight assignment minimizing p95
  with all future arrivals and true service times known.
- ``golden_guarded``: the same, but SLO misses, mean, p99 and slowest-20 mean
  may not be worse than ECT's (so p95 cannot be bought by hurting others).
- online routers: ECT, GoodServe, the per-fold capability prior, and the
  capability score given perfect current-request service (``cap_oracle``).

Golden values are best-found by simulated annealing from several starts,
so they are upper bounds on the true optimum; the search budget is doubled
on each trace to report convergence. Assignment-only, matching the routers'
action space (FIFO per worker, whole requests, no migration).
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
from oracle_search import evaluate, run
from representative_tail_screen import RATES, baseline_goodserve, load_all, mixed_trace
import tail_capability_policy as cap

STATE = {}
KEYS = ("p95_s", "p99_s", "mean_s", "slo_misses", "top_20_mean_s")


def _metrics(routes, arrivals, actual):
    m = evaluate(routes, arrivals, actual)
    return {k: m[k] for k in KEYS}


def cell_job(job):
    if "samples" not in STATE:
        STATE.update(zip(("samples", "folds", "hardware", "metadata"), load_all(*job["paths"])))
    samples, folds, hardware, metadata = (STATE[k] for k in
                                          ("samples", "folds", "hardware", "metadata"))
    h, seed, rate, bursty = job["fold"], job["seed"], job["rate"], job["bursty"]
    held = folds[h]
    theta, target = np.asarray(job["model"]["weights"]), job["model"]["target_s"]
    prior = service_prior(set(samples) - held, metadata, samples, hardware, "ridge")
    trace = mixed_trace(held, metadata, 400, seed, rate, bursty)
    frame = trace_data(held, seed, rate, bursty, metadata, hardware, prior, samples, trace=trace)
    arrivals, estimate, actual, long_output = frame
    caps = cap.capabilities(hardware)
    pf = (*frame, caps)
    arr, act = arrivals.tolist(), actual.tolist()
    ect_route = cap.replay(pf, cap.BASE, 50., capture=True)["route_sequence"]
    cap_route = cap.replay(pf, theta, target, capture=True)["route_sequence"]
    orc_route = cap.replay((arrivals, actual, actual, long_output, caps), theta, target,
                           capture=True)["route_sequence"]
    ect = _metrics(ect_route, arr, act)
    row = {"fold": h, "seed": seed, "rate": rate, "bursty": bursty,
           "lower_bound": {"p95_s": float(np.sort(actual.min(axis=1))[math.ceil(.95 * len(actual)) - 1])},
           "ect": ect, "cap": _metrics(cap_route, arr, act),
           "cap_oracle": _metrics(orc_route, arr, act),
           "goodserve": baseline_goodserve(trace, frame, hardware)}
    plan = {"requests": [{"arrival_s": t} for t in arr]}
    starts = [list(ect_route), list(cap_route), list(orc_route)]
    for name, constrained, guard in (("golden_unconstrained", False, False),
                                     ("golden_guarded", True, True)):
        found = {}
        for budget in (job["iterations"], 2 * job["iterations"]):
            best, _ = run(plan, act, starts, ect, budget, constrained, tail_guard=guard)
            found[budget] = {k: best[k] for k in ("p95_s", "p99_s", "mean_s", "slo_misses",
                                                  "top_20_mean_s")}
        row[name] = found[2 * job["iterations"]]
        row[name + "_half_budget_p95_s"] = found[job["iterations"]]["p95_s"]
        if job.get("save_routes"):
            row[name + "_routes"] = best["routes"]
    if job.get("save_routes"):
        row["ect_routes"] = list(ect_route)
        row["cap_routes"] = list(cap_route)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[907, 919])
    parser.add_argument("--iterations", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--save-routes", action="store_true")
    a = parser.parse_args()
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    jobs = [{"paths": paths, "fold": h, "seed": s, "rate": r, "bursty": b,
             "model": fitted[h]["models"]["cap_tauinf"], "iterations": a.iterations,
             "save_routes": a.save_routes}
            for h in range(4) for s in a.seeds for r in RATES for b in (False, True)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(cell_job, jobs))
    names = ("lower_bound", "golden_unconstrained", "golden_guarded", "cap_oracle",
             "cap", "goodserve", "ect")
    summary = {}
    for name in names:
        change = [100 * (r[name]["p95_s"] / r["ect"]["p95_s"] - 1) for r in rows]
        summary[name] = {"median_p95_vs_ect_pct": round(median(change), 2),
                         "mean_p95_s": round(float(np.mean([r[name]["p95_s"] for r in rows])), 2)}
    for name in ("cap", "cap_oracle", "goodserve"):
        closure = []
        for r in rows:
            gap = r["ect"]["p95_s"] - r["golden_guarded"]["p95_s"]
            if gap > 1e-6:
                closure.append((r["ect"]["p95_s"] - r[name]["p95_s"]) / gap)
        summary[name]["median_guarded_gap_closed"] = round(median(closure), 3) if closure else None
    conv = [100 * (r["golden_guarded"]["p95_s"] / r["golden_guarded_half_budget_p95_s"] - 1)
            for r in rows]
    summary["search_convergence_guarded_median_pct_from_doubling"] = round(median(conv), 3)
    conv = [100 * (r["golden_unconstrained"]["p95_s"] /
                   r["golden_unconstrained_half_budget_p95_s"] - 1) for r in rows]
    summary["search_convergence_unconstrained_median_pct_from_doubling"] = round(median(conv), 3)
    for rate in RATES:
        for b in (False, True):
            sub = [r for r in rows if r["rate"] == rate and r["bursty"] == b]
            summary[f"cell_{rate}_{'bursty' if b else 'steady'}_mean_p95"] = {
                n: round(float(np.mean([r[n]["p95_s"] for r in sub])), 2) for n in names}
    write_json(a.out, {"interpretation": "Train-only; golden schedules are best-found hindsight "
                                         "assignments (upper bounds on the optimum)",
                       "iterations": [a.iterations, 2 * a.iterations],
                       "summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
