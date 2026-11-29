"""UNIFIED_GATE.md: guarded rollout (RO-G) on every fleet, fixed / join / leave.

--mode dev   : fixed scenario, development seeds, every beta (selection input)
--mode eval  : one beta, fresh seeds, chosen scenarios, with ECT and GoodServe
               restricted to available devices (plus prior and EPI when fixed)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import fleet_sim_gate as fsg
from online_experiment import write_json
from progress_backlog import progress_replay
from progress_backlog_development import _build_keys
from representative_tail_screen import RATES
from rollout_gate import future_pool, K, H
from simulate import replay as simulate_replay
from sita_gate import change, metrics, predicted_lengths, service
import tail_capability_policy as cap

SLOTS = fsg.SLOTS
CHURN_AT = 200
LEAVE_RATE_FACTOR = .56
STATE = {}


def availability(scenario, fastest):
    def avail(index):
        if scenario == "join" and index < CHURN_AT:
            return [w for w in SLOTS if w != fastest]
        if scenario == "leave" and index >= CHURN_AT:
            return [w for w in SLOTS if w != fastest]
        return list(SLOTS)
    return avail


def indexed(fn):
    counter = [0]

    def choose(request, completion, predicted):
        i = counter[0]
        counter[0] += 1
        return fn(i, request, completion, predicted)
    return choose


def ect_policy(avail):
    return indexed(lambda i, r, comp, pred: min(avail(i), key=comp.get))


def goodserve_policy(avail, hardware):
    def fn(i, r, comp, pred):
        names = avail(i)
        eligible = [w for w in names if comp[w] <= 25.]
        if not eligible:
            return min(names, key=comp.get)
        return min(eligible, key=lambda w: (hardware[w]["decode_tps"], comp[w]))
    return indexed(fn)


def rog_policy(avail, S_pool, p, rate, seed, beta, timings):
    col = {w: j for j, w in enumerate(SLOTS)}

    def fn(i, r, comp, pred):
        started = time_now()
        names = avail(i)
        best = min(comp[w] for w in names)
        cands = [w for w in names if comp[w] <= (1. + beta) * best]
        if len(cands) == 1:
            timings.append(time_now() - started)
            return cands[0]
        rng = np.random.default_rng([*seed, i])
        offsets = np.cumsum(rng.exponential(1. / rate, (K, H)), axis=1)
        sizes = S_pool[rng.choice(len(S_pool), (K, H), p=p)][:, :, [col[w] for w in names]]
        wait = np.asarray([max(0., comp[w] - pred[w]) for w in names])
        rows = np.arange(K)
        costs = {}
        for w in cands:
            d0 = names.index(w)
            B = np.tile(wait, (K, 1))
            B[:, d0] += pred[w]
            cost = B[:, d0] ** 2
            for h in range(H):
                t = offsets[:, h]
                c_all = np.maximum(B - t[:, None], 0.) + sizes[:, h, :]
                j = c_all.argmin(axis=1)
                c = c_all[rows, j]
                B[rows, j] = t + c
                cost = cost + c ** 2
            costs[w] = cost.mean()
        timings.append(time_now() - started)
        return min(costs, key=costs.get)
    return indexed(fn)


def time_now():
    import time
    return time.perf_counter()


def cell(job):
    if "samples" not in STATE:
        s, f, h, m, scale, _ = fsg.build_state(job["args"])
        STATE.update(samples=s, folds=f, hardware=h, metadata=m, scale=scale)
    hardware, metadata = STATE["hardware"], STATE["metadata"]
    hold, seed, rate, bursty = job["key"]
    scenario = job["scenario"]
    held = STATE["folds"][hold]
    oof = job["oof"]
    S_pool, p = future_pool(sorted(set(STATE["samples"]) - held), metadata, hardware, oof)
    offered = rate * STATE["scale"] * (job["leave_rate_factor"] if scenario == "leave" else 1.)
    trace, frame, pf, extra = _build_keys(STATE, held, held, seed, offered, bursty, 400)
    arrivals, estimate, actual, long_output, caps = pf
    lengths = predicted_lengths({r.workload for r in trace}, metadata, oof)
    emb_len = np.asarray([lengths[r.workload] for r in trace])
    emb_est = np.asarray([[service(metadata[r.workload], emb_len[i], hardware[w]) for w in SLOTS]
                          for i, r in enumerate(trace)])
    realized = [{w: float(actual[i, j]) for j, w in enumerate(SLOTS)} for i in range(len(trace))]
    look_emb = {w: {r.workload: float(emb_est[i, j]) for i, r in enumerate(trace)} for j, w in enumerate(SLOTS)}
    look_ridge = {w: {r.workload: float(estimate[i, j]) for i, r in enumerate(trace)} for j, w in enumerate(SLOTS)}
    fastest = max(SLOTS, key=lambda w: hardware[w]["decode_tps"])
    churn = SLOTS[job["churn_slot"]] if job.get("churn_slot") is not None else fastest
    avail = availability(scenario, churn)
    out = {"key": list(job["key"]), "scenario": scenario,
           "ect": metrics(simulate_replay(trace, realized, look_ridge, ect_policy(avail))),
           "goodserve": metrics(simulate_replay(trace, realized, look_ridge, goodserve_policy(avail, hardware)))}
    for beta in job["betas"]:
        timings = []
        rows = simulate_replay(trace, realized, look_emb,
                               rog_policy(avail, S_pool, p, offered, (seed, hold, int(1000 * rate), int(bursty)),
                                          beta, timings))
        out[f"rog_{beta}"] = metrics(rows)
        out[f"rog_{beta}_decision_ms"] = 1000 * float(np.median(timings))
    if scenario == "fixed" and job["reference"]:
        theta, target = np.asarray(job["model"]["weights"]), job["model"]["target_s"]
        emb_pf = (arrivals, emb_est, actual, long_output, caps)
        out.update(cap_tauinf=cap.replay(pf, theta, target),
                   ect_EP=progress_replay(emb_pf, cap.BASE, 50., (*extra[:7], emb_len), "progress"),
                   ect_capreplay=cap.replay(pf, cap.BASE))
    return out


def summarize_rows(rows, cand):
    tgt = [r for r in rows if abs(r["key"][2] - .18) < 1e-9 and r["key"][3]]
    names = [cand, "ect", "goodserve"] + [n for n in ("cap_tauinf", "ect_EP") if n in rows[0]]
    target = {n: {m: round(float(np.mean([r[n][m] for r in tgt])), 3)
                  for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")} for n in names}
    summary = {f"vs_{ref}": change(rows, cand, ref) for ref in names[1:]}
    s, e = target[cand], target["ect"]
    gate = {"item1": all(summary[f"vs_{r}"][0] <= -3 and summary[f"vs_{r}"][1] <= 12 for r in ("ect", "goodserve")),
            "item2": s["p99_s"] <= 1.03 * e["p99_s"] and s["mean_s"] <= 1.03 * e["mean_s"]
                     and s["slo_fraction"] >= e["slo_fraction"] - .02}
    gate["pass"] = all(gate.values())
    return summary, target, gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "oof", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", action="append", required=True)
    parser.add_argument("--mode", choices=("dev", "eval"), required=True)
    parser.add_argument("--betas", type=float, nargs="+", default=[.1, .25, .5, 1.])
    parser.add_argument("--scenarios", nargs="+", default=["fixed"])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--churn-slot", type=int, help="Device index (0-2, --device order) that joins/leaves; default fastest")
    parser.add_argument("--leave-rate-factor", type=float, default=LEAVE_RATE_FACTOR)
    a = parser.parse_args()
    a.cpu_paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    oof = json.loads(a.oof.read_text(encoding="utf-8"))["predictions_log1p"]
    jobs = [{"args": a, "key": (hd, s, r, b), "scenario": sc, "betas": a.betas, "oof": oof,
             "reference": a.mode == "eval", "model": fitted[hd]["models"]["cap_tauinf"],
             "churn_slot": a.churn_slot, "leave_rate_factor": a.leave_rate_factor}
            for sc in a.scenarios for hd in range(4) for s in a.seeds for r in RATES for b in (False, True)]
    with ProcessPoolExecutor(15) as pool:
        rows = list(pool.map(cell, jobs))
    result = {"gate": "UNIFIED_GATE.md", "mode": a.mode, "devices": a.device, "seeds": a.seeds, "results": {}}
    for sc in a.scenarios:
        sub = [r for r in rows if r["scenario"] == sc]
        for beta in a.betas:
            cand = f"rog_{beta}"
            summary, target, gate = summarize_rows(sub, cand)
            result["results"][f"{sc}|{beta}"] = {
                "summary": summary, "target": target, "gate": gate,
                "decision_ms_median": float(np.median([r[f"{cand}_decision_ms"] for r in sub]))}
        if sc == "fixed" and "ect_capreplay" in sub[0]:
            result["results"]["fixed_ect_consistency_max_rel"] = max(
                abs(r["ect"]["p95_s"] / r["ect_capreplay"]["p95_s"] - 1) for r in sub)
    result["rows"] = rows
    result = json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    write_json(a.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
