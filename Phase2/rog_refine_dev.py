"""RO-X development screen (development seeds only; no gate, no claim).

New rollout methods against frozen RO-G. All keep the beta=0.25 guard, the
training future pool, the ECT base policy inside rollouts and common random
numbers per decision. Only quantities a live router observes are used.

- rog  : frozen RO-G. Running job remainder = estimate - elapsed time.
- roP  : Progress. The router sees how many tokens the running job has
         streamed (d). Remaining tokens: Lhat - d while d < Lhat, then the
         training-class conditional E[L - d | L > d]; times the observed
         per-token time.
- roUP : RO-U + Progress. Lengths of the new, queued and future requests are
         sampled (embedding prediction + training-class residual); the running
         job's total length is sampled conditioned on L > d.
- roC  : CVaR objective. Same rollout as RO-G, but the cost is the mean of
         the worst 10% of all sampled completion times (the new request and
         the H future ones in all K futures), i.e. a direct p95-type target.
- roPC : roP waits + roC objective.
- roR  : Robust length. The new request is priced at the class residual's
         75th percentile in the guard and in the rollout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import numpy as np

import fleet_sim_gate as fsg
from online_experiment import write_json
from progress_backlog_development import _build_keys
from representative_tail_screen import RATES
from ro_uncertainty_gate import replay_state, residual_pools
from rollout_gate import future_pool
from simulate import replay as simulate_replay
from sita_gate import change, metrics, predicted_lengths, service
from unified_gate import availability, ect_policy, goodserve_policy

SLOTS = fsg.SLOTS
BETA, K, H, CVAR = .25, 16, 20, .9
METHODS = {"rog": dict(waits="plain", obj="sq", new="point"),
           "roP": dict(waits="progress", obj="sq", new="point"),
           "roUP": dict(waits="sampled", obj="sq", new="sampled"),
           "roC": dict(waits="plain", obj="cvar", new="point"),
           "roPC": dict(waits="progress", obj="cvar", new="point"),
           "roR": dict(waits="plain", obj="sq", new="q75")}
STATE = {}


def cost_of(completions, obj):
    """completions: K x (H+1) array."""
    if obj == "sq":
        return float((completions ** 2).sum(axis=1).mean())
    flat = np.sort(completions.ravel())
    return float(flat[int(math.floor(CVAR * len(flat))):].mean())


def rollout(names, cands, wait, new_svc, sizes, offsets, obj):
    """wait: K x D, new_svc: K x D, sizes: K x H x D, offsets: K x H."""
    rows = np.arange(wait.shape[0])
    costs = {}
    for w in cands:
        d0 = names.index(w)
        B = wait.copy()
        B[:, d0] += new_svc[:, d0]
        comps = [B[:, d0].copy()]
        for h in range(offsets.shape[1]):
            t = offsets[:, h]
            c_all = np.maximum(B - t[:, None], 0.) + sizes[:, h, :]
            j = c_all.argmin(axis=1)
            c = c_all[rows, j]
            B[rows, j] = t + c
            comps.append(c)
        costs[w] = cost_of(np.stack(comps, axis=1), obj)
    return min(costs, key=costs.get)


def method_policy(cfg, avail, ctx):
    hw, meta, look = ctx["hardware"], ctx["metadata"], ctx["look"]
    prefill, per_token, length, model = ctx["prefill"], ctx["per_token"], ctx["length"], ctx["model"]
    index, lhat, oof = ctx["index"], ctx["lhat"], ctx["oof"]
    residuals, pooled = ctx["residuals"], ctx["pooled"]
    pool_keys, p = ctx["pool_keys"], ctx["p"]
    pool_res = [residuals.get(meta[k]["cls"], pooled) for k in pool_keys]
    pool_log = np.asarray([oof[k] for k in pool_keys])
    pool_cap = np.asarray([meta[k]["max_tokens"] for k in pool_keys], float)
    pool_prompt = np.asarray([meta[k]["prompt_tokens"] for k in pool_keys], float)
    S_point = ctx["S_pool"]

    def svc(prompt, L, w):
        return prompt / hw[w]["prefill_tps"] + L / hw[w]["decode_tps"] + hw[w]["health_rtt_s"]

    def progress_state(w, job, now):
        j, k = SLOTS.index(w), index[job.workload]
        elapsed = now - job.start_s
        if elapsed < prefill[k, j]:
            return None, prefill[k, j] - elapsed, per_token[k, j]
        return min(length[k], (elapsed - prefill[k, j]) / per_token[k, j]), 0., per_token[k, j]

    def point_remainder(w, job, now):
        d, pre_left, tok = progress_state(w, job, now)
        m = meta[job.workload]
        if d is None:
            return pre_left + lhat[job.workload] / hw[w]["decode_tps"]
        left = lhat[job.workload] - d if d < lhat[job.workload] else model.remaining(m["cls"], d, m["max_tokens"])
        return max(0., left) * tok

    def fn(i, request, comp, pred, queues, now):
        names = avail(i)
        D = len(names)
        rng = np.random.default_rng([*ctx["seed"], i])
        m_new = meta[request.workload]

        def sample_len(key, n):
            m = meta[key]
            eps = rng.choice(residuals.get(m["cls"], pooled), n)
            return np.clip(np.expm1(oof[key] + eps), 1., m["max_tokens"])

        # backlog per device (K x D)
        if cfg["waits"] == "plain":
            wait = np.tile(np.asarray([max(0., comp[w] - pred[w]) for w in names], float), (K, 1))
        elif cfg["waits"] == "progress":
            wait = np.tile(np.asarray([sum(look[w][job.workload] if job.start_s > now else point_remainder(w, job, now)
                                           for job in queues[w]) for w in names], float), (K, 1))
        else:
            wait = np.zeros((K, D))
            for jd, w in enumerate(names):
                for job in queues[w]:
                    m = meta[job.workload]
                    if job.start_s > now:
                        wait[:, jd] += svc(m["prompt_tokens"], sample_len(job.workload, K), w)
                        continue
                    d, pre_left, tok = progress_state(w, job, now)
                    L = sample_len(job.workload, K)
                    if d is None:
                        wait[:, jd] += pre_left + L / hw[w]["decode_tps"]
                        continue
                    for _ in range(20):
                        bad = L <= d
                        if not bad.any():
                            break
                        L[bad] = sample_len(job.workload, int(bad.sum()))
                    left = np.where(L > d, L - d, np.maximum(1., .1 * d))
                    wait[:, jd] += np.minimum(left, max(1., m["max_tokens"] - d)) * tok
        # new request service (K x D)
        if cfg["new"] == "point":
            new = np.tile(np.asarray([pred[w] for w in names], float), (K, 1))
        elif cfg["new"] == "q75":
            L = ctx["q75"](request.workload)
            new = np.tile([svc(m_new["prompt_tokens"], L, w) for w in names], (K, 1))
        else:
            L = sample_len(request.workload, K)
            new = np.stack([svc(m_new["prompt_tokens"], L, w) for w in names], axis=1)
        point_total = wait.mean(axis=0) + new.mean(axis=0)
        best = point_total.min()
        cands = [w for w, c in zip(names, point_total) if c <= (1. + BETA) * best]
        if len(cands) == 1:
            return cands[0]
        offsets = np.cumsum(rng.exponential(1. / ctx["rate"], (K, H)), axis=1)
        idx = rng.choice(len(pool_keys), (K, H), p=p)
        if cfg["new"] == "sampled":
            eps = np.asarray([[rng.choice(pool_res[x]) for x in row] for row in idx])
            Lf = np.clip(np.expm1(pool_log[idx] + eps), 1., pool_cap[idx])
            sizes = np.stack([svc(pool_prompt[idx], Lf, w) for w in names], axis=2)
        else:
            sizes = S_point[idx][:, :, [SLOTS.index(w) for w in names]]
        return rollout(names, cands, wait, new, sizes, offsets, cfg["obj"])
    return fn


def cell(job):
    if "samples" not in STATE:
        s, f, h, m, scale, _ = fsg.build_state(job["args"])
        STATE.update(samples=s, folds=f, hardware=h, metadata=m, scale=scale)
    samples, hardware, metadata = STATE["samples"], STATE["hardware"], STATE["metadata"]
    hold, seed, rate, bursty = job["key"]
    scenario, oof = job["scenario"], job["oof"]
    held = STATE["folds"][hold]
    train = sorted(set(samples) - held)
    S_pool, p = future_pool(train, metadata, hardware, oof)
    residuals, pooled = residual_pools(train, samples, metadata, oof)
    offered = rate * STATE["scale"] * (job["leave_rate_factor"] if scenario == "leave" else 1.)
    trace, frame, pf, extra = _build_keys(STATE, held, held, seed, offered, bursty, 400)
    arrivals, estimate, actual, long_output, caps = pf
    prefill, per_token, length, _, _, model, _, _ = extra
    lhat = predicted_lengths({r.workload for r in trace}, metadata, oof)
    emb_est = np.asarray([[service(metadata[r.workload], lhat[r.workload], hardware[w]) for w in SLOTS] for r in trace])
    realized = [{w: float(actual[i, j]) for j, w in enumerate(SLOTS)} for i in range(len(trace))]
    look_emb = {w: {r.workload: float(emb_est[i, j]) for i, r in enumerate(trace)} for j, w in enumerate(SLOTS)}
    look_ridge = {w: {r.workload: float(estimate[i, j]) for i, r in enumerate(trace)} for j, w in enumerate(SLOTS)}
    fastest = max(SLOTS, key=lambda w: hardware[w]["decode_tps"])
    churn = SLOTS[job["churn_slot"]] if job.get("churn_slot") is not None else fastest
    avail = availability(scenario, churn)
    index = {}
    for i, r in enumerate(trace):
        index.setdefault(r.workload, i)
    e75 = {c: float(np.quantile(v, .75)) for c, v in residuals.items()}
    p75 = float(np.quantile(pooled, .75))

    def q75(w):
        m = metadata[w]
        return float(np.clip(np.expm1(oof[w] + e75.get(m["cls"], p75)), 1., m["max_tokens"]))
    ctx = dict(hardware=hardware, metadata=metadata, look=look_emb, prefill=prefill, per_token=per_token,
               length=length, model=model, index=index, lhat=lhat, oof=oof, residuals=residuals, pooled=pooled,
               pool_keys=train, p=p, S_pool=S_pool, rate=offered, q75=q75,
               seed=(seed, hold, int(1000 * rate), int(bursty)))
    out = {"key": list(job["key"]), "scenario": scenario,
           "ect": metrics(simulate_replay(trace, realized, look_ridge, ect_policy(avail))),
           "goodserve": metrics(simulate_replay(trace, realized, look_ridge, goodserve_policy(avail, hardware)))}
    for name in job["methods"]:
        out[name] = metrics(replay_state(trace, realized, look_emb, method_policy(METHODS[name], avail, ctx)))
    return out


def target(rows, name):
    tgt = [r for r in rows if abs(r["key"][2] - .18) < 1e-9 and r["key"][3]]
    return {m: round(float(np.mean([r[name][m] for r in tgt])), 3) for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "oof", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", action="append", required=True)
    parser.add_argument("--scenarios", nargs="+", default=["fixed"])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--churn-slot", type=int)
    parser.add_argument("--leave-rate-factor", type=float, default=.56)
    a = parser.parse_args()
    a.cpu_paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    oof = json.loads(a.oof.read_text(encoding="utf-8"))["predictions_log1p"]
    jobs = [{"args": a, "key": (hd, s, r, b), "scenario": sc, "oof": oof, "methods": a.methods,
             "churn_slot": a.churn_slot, "leave_rate_factor": a.leave_rate_factor}
            for sc in a.scenarios for hd in a.folds for s in a.seeds for r in RATES for b in (False, True)]
    with ProcessPoolExecutor(15) as pool:
        rows = list(pool.map(cell, jobs))
    result = {"screen": "rog_refine_dev.py RO-X (development seeds)", "devices": a.device, "seeds": a.seeds, "results": {}}
    for sc in a.scenarios:
        sub = [r for r in rows if r["scenario"] == sc]
        res = {v: {"vs_ect": change(sub, v, "ect"), "vs_goodserve": change(sub, v, "goodserve"),
                   "vs_rog": change(sub, v, "rog") if v != "rog" and "rog" in a.methods else None,
                   "target": target(sub, v)} for v in a.methods}
        res["ect_target"] = target(sub, "ect")
        result["results"][sc] = res
    result["rows"] = rows
    result = json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    write_json(a.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
