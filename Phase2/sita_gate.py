"""SITA-E gate (SITA_GATE.md): size-interval assignment with predicted lengths.

Uses the slot-mapped fleet simulator of fleet_sim_gate.py. Cutoffs equalize
device utilization on training IDs outside the held fold, weighted to the
trace class mix. alpha is chosen on development seeds, then evaluated on
fresh seeds against ECT, GoodServe, the frozen capability prior and EPI.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

import fleet_sim_gate as fsg
from online_experiment import write_json
from progress_backlog import progress_replay
from progress_backlog_development import _build_keys
from representative_tail_screen import FINAL_CLASS_QUOTAS, RATES, baseline_goodserve
from simulate import replay as simulate_replay, summarize
import tail_capability_policy as cap

SLOTS = fsg.SLOTS
ALPHAS = (.1, .25, .5, 1., 2., math.inf)
STATE = {}


def metrics(rows):
    s = summarize(rows, 25.)
    v = sorted(r["e2e_s"] for r in rows)
    k = math.ceil(.05 * len(v))
    return {"p95_s": s["p95_e2e_s"], "mean_s": s["mean_e2e_s"], "p99_s": v[math.ceil(.99 * len(v)) - 1],
            "tail5_mean_s": sum(v[-k:]) / k, "slo_fraction": s["deadline_fraction"]}


def predicted_lengths(keys, metadata, oof):
    return {k: min(metadata[k]["max_tokens"], max(1., float(np.expm1(oof[k])))) for k in keys}


def service(item, length, hw):
    return item["prompt_tokens"] / hw["prefill_tps"] + length / hw["decode_tps"] + hw["health_rtt_s"]


def cutoffs(train_keys, metadata, hardware, oof):
    """Equal-utilization size intervals; devices ordered slowest decode first."""
    order = sorted(SLOTS, key=lambda w: hardware[w]["decode_tps"])
    lengths = predicted_lengths(train_keys, metadata, oof)
    counts = Counter(metadata[k]["cls"] for k in train_keys)
    total_q = sum(FINAL_CLASS_QUOTAS.values())
    weight = {c: FINAL_CLASS_QUOTAS.get(c, 0) / total_q / (counts[c] / len(train_keys)) for c in counts}
    keys = sorted(train_keys, key=lambda k: lengths[k])
    w = np.asarray([weight[metadata[k]["cls"]] for k in keys])
    load = {d: np.concatenate(([0.], np.cumsum(w * [service(metadata[k], lengths[k], hardware[d]) for k in keys])))
            for d in order}
    n = len(keys)
    best = (math.inf, 0, 0)
    for i in range(1, n - 1):
        a = load[order[0]][i]
        if a > best[0]:
            break
        for j in range(i + 1, n):
            b = load[order[1]][j] - load[order[1]][i]
            c = load[order[2]][n] - load[order[2]][j]
            worst = max(a, b, c)
            if worst < best[0]:
                best = (worst, i, j)
            if b > best[0]:
                break
    _, i, j = best
    return order, (lengths[keys[i - 1]], lengths[keys[j - 1]])


def sita_choose(order, cuts, lengths, alpha):
    def choose(request, completion, _predicted):
        L = lengths[request.workload]
        pref = order[0] if L <= cuts[0] else order[1] if L <= cuts[1] else order[2]
        best = min(completion, key=completion.get)
        return pref if completion[pref] <= (1. + alpha) * completion[best] else best
    return choose


def cell(job):
    if "samples" not in STATE:
        s, f, h, m, scale, _ = fsg.build_state(job["args"])
        STATE.update(samples=s, folds=f, hardware=h, metadata=m, scale=scale)
    hardware, metadata = STATE["hardware"], STATE["metadata"]
    h, seed, rate, bursty = job["key"]
    held = STATE["folds"][h]
    oof = job["oof"]
    order, cuts = cutoffs(sorted(set(STATE["samples"]) - held), metadata, hardware, oof)
    trace, frame, pf, extra = _build_keys(STATE, held, held, seed, rate * STATE["scale"], bursty, 400)
    arrivals, estimate, actual, long_output, caps = pf
    lengths = predicted_lengths({r.workload for r in trace}, metadata, oof)
    emb_len = np.asarray([lengths[r.workload] for r in trace])
    emb_est = np.asarray([[service(metadata[r.workload], emb_len[i], hardware[w]) for w in SLOTS]
                          for i, r in enumerate(trace)])
    realized = [{w: float(actual[i, j]) for j, w in enumerate(SLOTS)} for i in range(len(trace))]
    lookup_emb = {w: {r.workload: float(emb_est[i, j]) for i, r in enumerate(trace)} for j, w in enumerate(SLOTS)}
    lookup_ridge = {w: {r.workload: float(estimate[i, j]) for i, r in enumerate(trace)} for j, w in enumerate(SLOTS)}
    out = {"key": list(job["key"]), "cuts": list(cuts), "order": order,
           "ect": cap.replay(pf, cap.BASE),
           "ect_simcheck": metrics(simulate_replay(trace, realized, lookup_ridge, "ect"))}
    for alpha in job["alphas"]:
        rows = simulate_replay(trace, realized, lookup_emb, sita_choose(order, cuts, lengths, alpha))
        out[f"sita_{alpha}"] = metrics(rows)
    if job["full"]:
        theta, target = np.asarray(job["model"]["weights"]), job["model"]["target_s"]
        emb_pf = (arrivals, emb_est, actual, long_output, caps)
        out.update(goodserve=baseline_goodserve(trace, frame, hardware),
                   cap_tauinf=cap.replay(pf, theta, target),
                   ect_EP=progress_replay(emb_pf, cap.BASE, 50., (*extra[:7], emb_len), "progress"))
    return out


def run(a, seeds, alphas, full, fitted, oof):
    jobs = [{"args": a, "key": (h, s, r, b), "alphas": alphas, "full": full, "oof": oof,
             "model": fitted[h]["models"]["cap_tauinf"]}
            for h in range(4) for s in seeds for r in RATES for b in (False, True)]
    with ProcessPoolExecutor(15) as pool:
        return list(pool.map(cell, jobs))


def change(rows, cand, ref):
    ch = [100 * (r[cand]["p95_s"] / r[ref]["p95_s"] - 1) for r in rows]
    return (round(median(ch), 2), sum(c > 0 for c in ch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "oof", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", action="append", required=True)
    parser.add_argument("--best-existing", choices=("cap_tauinf", "ect_EP"), required=True)
    parser.add_argument("--dev-seeds", type=int, nargs="+", default=[811, 823])
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[1031, 1033])
    a = parser.parse_args()
    a.cpu_paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    oof = json.loads(a.oof.read_text(encoding="utf-8"))["predictions_log1p"]
    dev = run(a, a.dev_seeds, ALPHAS, False, fitted, oof)
    dev_summary = {str(al): change(dev, f"sita_{al}", "ect") for al in ALPHAS}
    alpha = min(ALPHAS, key=lambda al: (dev_summary[str(al)][0], dev_summary[str(al)][1]))
    ev = run(a, a.eval_seeds, (alpha,), True, fitted, oof)
    cand = f"sita_{alpha}"
    simcheck = [abs(r["ect_simcheck"]["p95_s"] / r["ect"]["p95_s"] - 1) for r in ev]
    summary = {f"SITA_vs_{ref}": change(ev, cand, ref) for ref in ("ect", "goodserve", "cap_tauinf", "ect_EP")}
    tgt = [r for r in ev if abs(r["key"][2] - .18) < 1e-9 and r["key"][3]]
    target = {n: {m: round(float(np.mean([r[n][m] for r in tgt])), 3) for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}
              for n in (cand, "ect", "goodserve", "cap_tauinf", "ect_EP")}
    s, e = target[cand], target["ect"]
    gate = {"item1": all(summary[f"SITA_vs_{r}"][0] <= -3 and summary[f"SITA_vs_{r}"][1] <= 12
                         for r in ("ect", "goodserve", a.best_existing)),
            "item2": s["p99_s"] <= 1.03 * e["p99_s"] and s["mean_s"] <= 1.03 * e["mean_s"]
                     and s["slo_fraction"] >= e["slo_fraction"] - .02}
    gate["pass"] = all(gate.values())
    out = {"gate": "SITA_GATE.md", "devices": a.device, "dev_seeds": a.dev_seeds, "eval_seeds": a.eval_seeds,
           "dev_alpha_summary": dev_summary, "chosen_alpha": str(alpha),
           "simulator_consistency_ect_p95_max_rel_diff": max(simcheck),
           "example_cuts": ev[0]["cuts"], "example_order": ev[0]["order"],
           "summary": summary, "target": target, "gate_items": gate, "rows": ev}
    out = json.loads(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    write_json(a.out, out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
