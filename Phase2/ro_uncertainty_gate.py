"""RO_UNCERTAINTY_GATE.md: rollout with length uncertainty (RO-U) vs RO-G, ECT, GoodServe.

Same cells, scenarios and baselines as unified_gate.py. RO-U needs each
device's queue contents, so it runs on replay_state(), a copy of
simulate.replay that also passes the queue state to the policy; ECT is
replayed through both functions and must match exactly.
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

import fleet_sim_gate as fsg
from online_experiment import write_json
from progress_backlog_development import _build_keys
from representative_tail_screen import RATES
from rollout_gate import K, H, future_pool
from simulate import Job, remaining_work, replay as simulate_replay
from sita_gate import change, metrics, predicted_lengths, service
from unified_gate import availability, ect_policy, goodserve_policy, rog_policy

SLOTS = fsg.SLOTS
BETA = .25
CHURN_AT = 200
STATE = {}


def replay_state(requests, realized, estimates, policy):
    """simulate.replay with policy(index, request, est_completion, predicted, queues, now)."""
    endpoints = tuple(estimates)
    queues = {name: deque() for name in endpoints}
    rows = []
    for index, (request, actual) in enumerate(zip(requests, realized)):
        now = request.arrival_s
        predicted = {name: estimates[name][request.workload] for name in endpoints}
        est, act = {}, {}
        for name, queue in queues.items():
            while queue and queue[0].finish_s <= now:
                queue.popleft()
            queued = tuple((job.workload, max(0.0, now - job.start_s)) for job in queue)
            est[name] = remaining_work(queued, estimates[name]) + predicted[name]
            act[name] = (queue[-1].finish_s - now if queue else 0.0) + actual[name]
        winner = policy(index, request, est, predicted, queues, now)
        completion = act[winner]
        wait = completion - actual[winner]
        queues[winner].append(Job(now + wait, now + completion, request.workload))
        rows.append({"request_id": index, "arrival_s": now, "workload": request.workload,
                     "endpoint": winner, "queue_s": wait, "service_s": actual[winner], "e2e_s": completion})
    return rows


def residual_pools(train_keys, samples, metadata, oof):
    by_class = {}
    for k in train_keys:
        true = median(r["output_tokens"] for r in samples[k].values())
        by_class.setdefault(metadata[k]["cls"], []).append(math.log1p(true) - oof[k])
    pooled = np.asarray([v for vals in by_class.values() for v in vals])
    return {c: (np.asarray(v) if len(v) >= 20 else pooled) for c, v in by_class.items()}, pooled


def rou_policy(avail, metadata, oof, residuals, pooled, hardware, pool, rate, seed, beta):
    pool_meta, pool_p = pool
    pool_log = np.asarray([oof_v for _, _, _, oof_v in pool_meta])
    pool_cap = np.asarray([cap for _, _, cap, _ in pool_meta], float)
    pool_prompt = np.asarray([pt for _, pt, _, _ in pool_meta], float)
    pool_cls = [c for c, _, _, _ in pool_meta]
    pool_res = [residuals.get(c, pooled) for c in pool_cls]

    def svc(prompt, L, hw):
        return prompt / hw["prefill_tps"] + L / hw["decode_tps"] + hw["health_rtt_s"]

    def fn(i, request, comp, pred, queues, now):
        names = avail(i)
        best = min(comp[w] for w in names)
        cands = [w for w in names if comp[w] <= (1. + beta) * best]
        if len(cands) == 1:
            return cands[0]
        rng = np.random.default_rng([*seed, i])

        def lengths(w, n):
            m = metadata[w]
            eps = rng.choice(residuals.get(m["cls"], pooled), n)
            return np.clip(np.expm1(oof[w] + eps), 1., m["max_tokens"])

        D = len(names)
        B = np.zeros((K, D))
        for j, name in enumerate(names):
            hw = hardware[name]
            for job in queues[name]:
                m = metadata[job.workload]
                total = svc(m["prompt_tokens"], lengths(job.workload, K), hw)
                elapsed = now - job.start_s
                if elapsed > 0:
                    for _ in range(20):
                        bad = total <= elapsed
                        if not bad.any():
                            break
                        total[bad] = svc(m["prompt_tokens"], lengths(job.workload, int(bad.sum())), hw)
                    rem = np.where(total > elapsed, total - elapsed, .1 * elapsed)
                else:
                    rem = total
                B[:, j] += rem
        new_L = lengths(request.workload, K)
        m_new = metadata[request.workload]
        new_svc = np.stack([svc(m_new["prompt_tokens"], new_L, hardware[n]) for n in names], axis=1)
        offsets = np.cumsum(rng.exponential(1. / rate, (K, H)), axis=1)
        idx = rng.choice(len(pool_meta), (K, H), p=pool_p)
        eps = np.asarray([[rng.choice(pool_res[x]) for x in row] for row in idx])
        Lf = np.clip(np.expm1(pool_log[idx] + eps), 1., pool_cap[idx])
        sizes = np.stack([svc(pool_prompt[idx], Lf, hardware[n]) for n in names], axis=2)
        rows = np.arange(K)
        costs = {}
        for w in cands:
            d0 = names.index(w)
            Bc = B.copy()
            Bc[:, d0] += new_svc[:, d0]
            cost = Bc[:, d0] ** 2
            for h in range(H):
                t = offsets[:, h]
                c_all = np.maximum(Bc - t[:, None], 0.) + sizes[:, h, :]
                j = c_all.argmin(axis=1)
                c = c_all[rows, j]
                Bc[rows, j] = t + c
                cost = cost + c ** 2
            costs[w] = cost.mean()
        return min(costs, key=costs.get)
    return fn


def cell(job):
    if "samples" not in STATE:
        s, f, h, m, scale, _ = fsg.build_state(job["args"])
        STATE.update(samples=s, folds=f, hardware=h, metadata=m, scale=scale)
    samples, hardware, metadata = STATE["samples"], STATE["hardware"], STATE["metadata"]
    hold, seed, rate, bursty = job["key"]
    scenario = job["scenario"]
    held = STATE["folds"][hold]
    oof = job["oof"]
    train = sorted(set(samples) - held)
    S_pool, p = future_pool(train, metadata, hardware, oof)
    residuals, pooled = residual_pools(train, samples, metadata, oof)
    pool_meta = [(metadata[k]["cls"], metadata[k]["prompt_tokens"], metadata[k]["max_tokens"], oof[k]) for k in train]
    offered = rate * STATE["scale"] * (job["leave_rate_factor"] if scenario == "leave" else 1.)
    trace, frame, pf, extra = _build_keys(STATE, held, held, seed, offered, bursty, 400)
    arrivals, estimate, actual, long_output, caps = pf
    lengths = predicted_lengths({r.workload for r in trace}, metadata, oof)
    emb_est = np.asarray([[service(metadata[r.workload], lengths[r.workload], hardware[w]) for w in SLOTS]
                          for r in trace])
    realized = [{w: float(actual[i, j]) for j, w in enumerate(SLOTS)} for i in range(len(trace))]
    look_emb = {w: {r.workload: float(emb_est[i, j]) for i, r in enumerate(trace)} for j, w in enumerate(SLOTS)}
    look_ridge = {w: {r.workload: float(estimate[i, j]) for i, r in enumerate(trace)} for j, w in enumerate(SLOTS)}
    fastest = max(SLOTS, key=lambda w: hardware[w]["decode_tps"])
    churn = SLOTS[job["churn_slot"]] if job.get("churn_slot") is not None else fastest
    avail = availability(scenario, churn)
    seed_t = (seed, hold, int(1000 * rate), int(bursty))
    ect_rows = simulate_replay(trace, realized, look_ridge, ect_policy(avail))
    ect_state = replay_state(trace, realized, look_ridge, lambda i, r, c, pr, q, n: min(avail(i), key=c.get))
    out = {"key": list(job["key"]), "scenario": scenario,
           "ect": metrics(ect_rows),
           "ect_consistency": max(abs(a["e2e_s"] - b["e2e_s"]) for a, b in zip(ect_rows, ect_state)),
           "goodserve": metrics(simulate_replay(trace, realized, look_ridge, goodserve_policy(avail, hardware))),
           "rog": metrics(simulate_replay(trace, realized, look_emb,
                                          rog_policy(avail, S_pool, p, offered, seed_t, BETA, []))),
           "rou": metrics(replay_state(trace, realized, look_emb,
                                       rou_policy(avail, metadata, oof, residuals, pooled, hardware,
                                                  (pool_meta, p), offered, seed_t, BETA)))}
    return out


def summarize(rows, cand="rou"):
    tgt = [r for r in rows if abs(r["key"][2] - .18) < 1e-9 and r["key"][3]]
    names = [cand, "ect", "goodserve", "rog"]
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
    parser.add_argument("--scenarios", nargs="+", default=["fixed", "join", "leave"])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--churn-slot", type=int)
    parser.add_argument("--leave-rate-factor", type=float, default=.56)
    a = parser.parse_args()
    a.cpu_paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    oof = json.loads(a.oof.read_text(encoding="utf-8"))["predictions_log1p"]
    jobs = [{"args": a, "key": (hd, s, r, b), "scenario": sc, "oof": oof,
             "churn_slot": a.churn_slot, "leave_rate_factor": a.leave_rate_factor}
            for sc in a.scenarios for hd in range(4) for s in a.seeds for r in RATES for b in (False, True)]
    with ProcessPoolExecutor(15) as pool:
        rows = list(pool.map(cell, jobs))
    result = {"gate": "RO_UNCERTAINTY_GATE.md", "devices": a.device, "seeds": a.seeds,
              "ect_consistency_max_abs_s": max(r["ect_consistency"] for r in rows), "results": {}}
    for sc in a.scenarios:
        summary, target, gate = summarize([r for r in rows if r["scenario"] == sc])
        result["results"][sc] = {"summary": summary, "target": target, "gate": gate}
    result["rows"] = rows
    result = json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    write_json(a.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
