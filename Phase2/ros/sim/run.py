"""Simulation study: replay every method on one fleet over folds, seeds, loads and arrival patterns.

Each cell = (held-out fold, seed, load, bursty) x scenario. Requests come from the held-out fold;
the RO pool and the ridge prior are built from the other folds. ECT and GoodServe use ridge
service estimates; the methods in --methods use out-of-fold embedding lengths (--oof). A method
name ending in "-oracle" uses the true service times instead (upper bound). --mix draws the trace
from another class mix (classes absent from the training pool are dropped), while RO-S still samples
its futures from the declared mix, so the router never sees the new mix.

usage: python -m ros.sim.run --old-measurements ... --device C1=cpu:C1 ... --seeds 1171 1181 --out x.json
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from ros.common import write_json
from ros.sim.engine import SLOTS, replay, replay_order, summarize
from ros.sim.fleet import RATES, availability, build_state, build_trace, event_availability, predicted_lengths, service_time
from ros.sim.policies import BETA, ect_policy, future_pool, goodserve_policy, make_policies, rog_policy
from ros.workload import CLASS_QUOTAS

STATE = {}          # per-process cache of the loaded measurements
ORACLE = "-oracle"


def metrics(rows):
    s = summarize(rows, 25.)
    v = sorted(r["e2e_s"] for r in rows)
    k = math.ceil(.05 * len(v))
    return {"p95_s": s["p95_e2e_s"], "mean_s": s["mean_e2e_s"], "p99_s": v[math.ceil(.99 * len(v)) - 1],
            "tail5_mean_s": sum(v[-k:]) / k, "slo_fraction": s["deadline_fraction"]}


def change(rows, cand, ref):
    """Median p95 change (%) of cand vs ref over cells, and the number of cells where cand is worse."""
    ch = [100 * (r[cand]["p95_s"] / r[ref]["p95_s"] - 1) for r in rows]
    return (round(median(ch), 2), sum(c > 0 for c in ch))


def cell(job):
    if "samples" not in STATE:
        s, f, h, m, scale, devices = build_state(job["args"])
        STATE.update(samples=s, folds=f, hardware=h, metadata=m, scale=scale, names=[n for n, _ in devices])
    samples, hardware, metadata = STATE["samples"], STATE["hardware"], STATE["metadata"]
    hold, seed, rate, bursty = job["key"]
    scenario, oof = job["scenario"], job["oof"]
    held = STATE["folds"][hold]
    train = sorted(set(samples) - held)
    S_pool, p = future_pool(train, metadata, hardware, oof)
    offered = rate * STATE["scale"] * (job["leave_rate_factor"] if scenario == "leave" else 1.)
    trace, estimate, actual = build_trace(STATE, held, held, seed, offered, bursty, 400, job["quotas"])
    lhat = predicted_lengths({r.workload for r in trace}, metadata, oof)
    look = {w: {r.workload: service_time(metadata[r.workload], lhat[r.workload], hardware[w]) for r in trace}
            for w in SLOTS}
    look_ridge = {w: {r.workload: float(estimate[i, j]) for i, r in enumerate(trace)} for j, w in enumerate(SLOTS)}
    realized = [{w: float(actual[i, j]) for j, w in enumerate(SLOTS)} for i in range(len(trace))]
    fastest = max(SLOTS, key=lambda w: hardware[w]["decode_tps"])
    churn = SLOTS[job["churn_slot"]] if job.get("churn_slot") is not None else fastest
    if scenario == "churn":       # staged events, e.g. leave:L4B@120 leave:C3@240 (device names from --device)
        slot_of = dict(zip(STATE["names"], SLOTS))
        avail = event_availability([(kind, slot_of[name], int(at)) for kind, rest in
                                    (e.split(":") for e in job["events"]) for name, at in [rest.split("@")]])
    else:
        avail = availability(scenario, churn)
    seed_t = (seed, hold, int(1000 * rate), int(bursty))
    ctx = dict(trace=trace, look=look, S_pool=S_pool, p=p, rate=offered, seed=seed_t)
    pol = make_policies(ctx, avail)
    rog_ref = replay(trace, realized, look, rog_policy(avail, S_pool, p, offered, seed_t, BETA, []))
    out = {"key": list(job["key"]), "scenario": scenario,
           "ect": metrics(replay(trace, realized, look_ridge, ect_policy(avail))),
           "goodserve": metrics(replay(trace, realized, look_ridge, goodserve_policy(avail, hardware)))}
    if any(n.endswith(ORACLE) for n in job["methods"]):
        look_true = {w: {} for w in SLOTS}
        for i, r in enumerate(trace):
            for w in SLOTS:
                look_true[w].setdefault(r.workload, realized[i][w])
        pol_or = make_policies(dict(ctx, look=look_true), avail)
    slot_of = dict(zip(STATE["names"], SLOTS))
    for name in job["methods"]:
        if name.startswith("always-"):                 # always-<device name> -> that device's slot
            policy = pol[f"always-{slot_of[name[len('always-'):]]}"]
        else:
            policy = pol_or[name[:-len(ORACLE)]] if name.endswith(ORACLE) else pol[name]
        rows = replay_order(trace, realized, policy)
        out[name] = metrics(rows)
        if name == "ro-g":      # the two engines must agree on RO-G
            out["consistency_s"] = max(abs(a["e2e_s"] - b["e2e_s"]) for a, b in zip(rows, rog_ref))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for field in ("old-measurements", "new-plan", "new-root", "data", "oof", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", action="append", required=True, help="SLOT=cpu:Cx or SLOT=<GPU journal>")
    parser.add_argument("--scenarios", nargs="+", default=["fixed"], choices=["fixed", "join", "leave", "churn"])
    parser.add_argument("--events", nargs="+", default=[], metavar="KIND:DEVICE@INDEX",
                        help="staged churn for scenario 'churn', e.g. leave:L4B@120 leave:C3@240")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=["ro-g", "ro-s"])
    parser.add_argument("--churn-slot", type=int, help="slot index that joins/leaves (default: fastest decode)")
    parser.add_argument("--leave-rate-factor", type=float, default=.56)
    parser.add_argument("--mix", metavar="FILE:NAME", help="trace class mix from a mixes.json (default: declared mix)")
    parser.add_argument("--rates", type=float, nargs="+", default=list(RATES),
                        help="loads per CPU-fleet capacity unit; the middle one is the target cell")
    a = parser.parse_args()
    a.cpu_paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    oof = json.loads(a.oof.read_text(encoding="utf-8"))["predictions_log1p"]
    quotas = CLASS_QUOTAS
    if a.mix:
        path, name = a.mix.rsplit(":", 1)
        quotas = {k: v for k, v in json.loads(Path(path).read_text(encoding="utf-8"))[name].items()
                  if k in CLASS_QUOTAS}
    with ProcessPoolExecutor(15) as pool:
        jobs = [{"args": a, "key": (hd, s, r, b), "scenario": sc, "oof": oof, "methods": a.methods,
                 "churn_slot": a.churn_slot, "leave_rate_factor": a.leave_rate_factor, "events": a.events,
                 "quotas": quotas}
                for sc in a.scenarios for hd in range(4) for s in a.seeds for r in a.rates for b in (False, True)]
        rows = list(pool.map(cell, jobs))
    result = {"devices": a.device, "seeds": a.seeds, "mix": quotas, "rates": a.rates,
              "consistency_max_s": max(r.get("consistency_s", 0.) for r in rows), "results": {}}
    for sc in a.scenarios:
        sub = [r for r in rows if r["scenario"] == sc]
        target_rate = a.rates[len(a.rates) // 2]
        tgt = [r for r in sub if abs(r["key"][2] - target_rate) < 1e-9 and r["key"][3]]     # target cell: middle load, bursty
        res = {}
        for v in a.methods:
            res[v] = {"vs_ect": change(sub, v, "ect"), "vs_goodserve": change(sub, v, "goodserve"),
                      "vs_rog": change(sub, v, "ro-g") if v != "ro-g" and "ro-g" in a.methods else None,
                      "target": {m: round(float(np.mean([r[v][m] for r in tgt])), 3)
                                 for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}}
        res["ect_target"] = {m: round(float(np.mean([r["ect"][m] for r in tgt])), 3)
                             for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}
        result["results"][sc] = res
    result["rows"] = rows
    result = json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    write_json(a.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
