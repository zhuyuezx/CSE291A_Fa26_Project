"""RO-E gate (ROLLOUT_GATE.md): rollout planning over sampled futures, ECT base policy.

No true future is used: futures are sampled (exponential interarrivals at the
offered rate; sizes from training IDs outside the held fold, weighted to the
trace class mix; embedding service estimates). K, H and the squared cost are
fixed in the gate document.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

import fleet_sim_gate as fsg
from online_experiment import write_json
from progress_backlog import progress_replay
from progress_backlog_development import _build_keys
from representative_tail_screen import FINAL_CLASS_QUOTAS, RATES, baseline_goodserve
from simulate import replay as simulate_replay
from sita_gate import change, metrics, predicted_lengths, service
import tail_capability_policy as cap

SLOTS = fsg.SLOTS
K, H = 16, 20
STATE = {}


def future_pool(train_keys, metadata, hardware, oof):
    lengths = predicted_lengths(train_keys, metadata, oof)
    counts = Counter(metadata[k]["cls"] for k in train_keys)
    total = sum(FINAL_CLASS_QUOTAS.values())
    w = np.asarray([FINAL_CLASS_QUOTAS.get(metadata[k]["cls"], 0) / total / (counts[metadata[k]["cls"]] / len(train_keys))
                    for k in train_keys])
    S = np.asarray([[service(metadata[k], lengths[k], hardware[d]) for d in SLOTS] for k in train_keys])
    return S, w / w.sum()


def rollout_choose(S_pool, p, rate, seed, timings):
    counter = [0]

    def choose(request, completion, predicted):
        started = time.perf_counter()
        rng = np.random.default_rng([*seed, counter[0]])
        counter[0] += 1
        wait = np.asarray([max(0., completion[d] - predicted[d]) for d in SLOTS])
        offsets = np.cumsum(rng.exponential(1. / rate, (K, H)), axis=1)
        sizes = S_pool[rng.choice(len(S_pool), (K, H), p=p)]          # K, H, D
        costs = []
        for d0, name in enumerate(SLOTS):
            B = np.tile(wait, (K, 1))
            B[:, d0] += predicted[name]
            cost = B[:, d0] ** 2
            rows = np.arange(K)
            for h in range(H):
                t = offsets[:, h]
                comp = np.maximum(B - t[:, None], 0.) + sizes[:, h, :]
                j = comp.argmin(axis=1)
                c = comp[rows, j]
                B[rows, j] = t + c
                cost = cost + c ** 2
            costs.append(cost.mean())
        timings.append(time.perf_counter() - started)
        return SLOTS[int(np.argmin(costs))]
    return choose


def cell(job):
    if "samples" not in STATE:
        s, f, h, m, scale, _ = fsg.build_state(job["args"])
        STATE.update(samples=s, folds=f, hardware=h, metadata=m, scale=scale)
    hardware, metadata = STATE["hardware"], STATE["metadata"]
    h, seed, rate, bursty = job["key"]
    held = STATE["folds"][h]
    oof = job["oof"]
    S_pool, p = future_pool(sorted(set(STATE["samples"]) - held), metadata, hardware, oof)
    offered = rate * STATE["scale"]
    trace, frame, pf, extra = _build_keys(STATE, held, held, seed, offered, bursty, 400)
    arrivals, estimate, actual, long_output, caps = pf
    lengths = predicted_lengths({r.workload for r in trace}, metadata, oof)
    emb_len = np.asarray([lengths[r.workload] for r in trace])
    emb_est = np.asarray([[service(metadata[r.workload], emb_len[i], hardware[w]) for w in SLOTS]
                          for i, r in enumerate(trace)])
    realized = [{w: float(actual[i, j]) for j, w in enumerate(SLOTS)} for i in range(len(trace))]
    lookup_emb = {w: {r.workload: float(emb_est[i, j]) for i, r in enumerate(trace)} for j, w in enumerate(SLOTS)}
    timings = []
    rows = simulate_replay(trace, realized, lookup_emb,
                           rollout_choose(S_pool, p, offered, (seed, h, int(1000 * rate), int(bursty)), timings))
    out = {"key": list(job["key"]), "ro": metrics(rows),
           "ect_emb": metrics(simulate_replay(trace, realized, lookup_emb, "ect")),
           "ect": cap.replay(pf, cap.BASE),
           "decision_ms_median": 1000 * float(np.median(timings))}
    if job["full"]:
        theta, target = np.asarray(job["model"]["weights"]), job["model"]["target_s"]
        emb_pf = (arrivals, emb_est, actual, long_output, caps)
        out.update(goodserve=baseline_goodserve(trace, frame, hardware),
                   cap_tauinf=cap.replay(pf, theta, target),
                   ect_EP=progress_replay(emb_pf, cap.BASE, 50., (*extra[:7], emb_len), "progress"))
    return out


def run(a, seeds, full, fitted, oof):
    jobs = [{"args": a, "key": (h, s, r, b), "full": full, "oof": oof, "model": fitted[h]["models"]["cap_tauinf"]}
            for h in range(4) for s in seeds for r in RATES for b in (False, True)]
    with ProcessPoolExecutor(15) as pool:
        return list(pool.map(cell, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "oof", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", action="append", required=True)
    parser.add_argument("--best-existing", choices=("cap_tauinf", "ect_EP"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--full", action="store_true", help="Also compute GoodServe, prior and EPI (gate run)")
    a = parser.parse_args()
    a.cpu_paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    oof = json.loads(a.oof.read_text(encoding="utf-8"))["predictions_log1p"]
    rows = run(a, a.seeds, a.full, fitted, oof)
    refs = ("ect", "ect_emb") + (("goodserve", "cap_tauinf", "ect_EP") if a.full else ())
    summary = {f"RO_vs_{r}": change(rows, "ro", r) for r in refs}
    summary["decision_ms_median"] = float(np.median([r["decision_ms_median"] for r in rows]))
    out = {"gate": "ROLLOUT_GATE.md", "devices": a.device, "seeds": a.seeds, "K": K, "H": H, "summary": summary}
    if a.full:
        tgt = [r for r in rows if abs(r["key"][2] - .18) < 1e-9 and r["key"][3]]
        target = {n: {m: round(float(np.mean([r[n][m] for r in tgt])), 3) for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}
                  for n in ("ro", "ect", "goodserve", "cap_tauinf", "ect_EP")}
        s, e = target["ro"], target["ect"]
        gate = {"item1": all(summary[f"RO_vs_{r}"][0] <= -3 and summary[f"RO_vs_{r}"][1] <= 12
                             for r in ("ect", "goodserve", a.best_existing)),
                "item2": s["p99_s"] <= 1.03 * e["p99_s"] and s["mean_s"] <= 1.03 * e["mean_s"]
                         and s["slo_fraction"] >= e["slo_fraction"] - .02,
                "compute": summary["decision_ms_median"] <= 50}
        gate["pass"] = all(gate.values())
        out.update(target=target, gate_items=gate)
    out["rows"] = rows
    out = json.loads(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    write_json(a.out, out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
