"""RO-S and RO-V development screen (development seeds only; no gate, no claim).

replay_order(): event-driven copy of simulate.replay in which the router keeps
each worker's waiting list and may insert a new request at any position
(nonpreemptive; whole-request routing; the worker pulls the head of its list
when it finishes). With end-of-list insertion it must equal simulate.replay
exactly; ECT and RO-G are replayed both ways as a check.

- rog : frozen RO-G (beta 0.25 guard, K=16, H=20 rollout, squared cost).
- roS : Sequence. RO-G's rollout over devices, and inside the chosen device's
        waiting list the insertion position that minimizes the new request's
        squared completion plus the increase in squared response
        (age + completion) of every request it overtakes. Aging is built in:
        an old request is expensive to overtake.
- roV : Value-learned. A gradient-boosted model predicts, for each guarded
        candidate device, the realized relative advantage of that action
        over the next H'=30 requests under ECT continuation, learned from
        hindsight replays of *training-fold* traffic only (true outcomes of
        training IDs, separate trace seeds, random churn). Decision = argmin.
- roSV: roV device choice + roS insertion.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import fleet_sim_gate as fsg
from online_experiment import write_json
from progress_backlog_development import _build_keys
from representative_tail_screen import RATES
from rollout_gate import future_pool
from simulate import replay as simulate_replay
from sita_gate import change, metrics, predicted_lengths, service
from unified_gate import availability, ect_policy, rog_policy, goodserve_policy

SLOTS = fsg.SLOTS
BETA, K, H, HV = .25, 16, 20, 30
TRAIN_SEEDS = (7001, 7013, 7019, 7027)
STATE = {}


# ---------------------------------------------------------------- simulator
def replay_order(trace, realized, policy):
    n = len(trace)
    running = {d: None for d in SLOTS}           # (k, start, finish)
    pending = {d: [] for d in SLOTS}
    start, finish, dev = [0.] * n, [0.] * n, [None] * n

    def advance(t):
        for d in SLOTS:
            while running[d] is not None and running[d][2] <= t:
                f = running[d][2]
                if pending[d]:
                    k = pending[d].pop(0)
                    running[d] = (k, f, f + realized[k][d])
                    start[k], finish[k] = f, f + realized[k][d]
                else:
                    running[d] = None
    for i, r in enumerate(trace):
        now = r.arrival_s
        advance(now)
        d, pos = policy(i, r, running, pending, now)
        dev[i] = d
        if running[d] is None:
            running[d] = (i, now, now + realized[i][d])
            start[i], finish[i] = now, now + realized[i][d]
        else:
            pending[d].insert(len(pending[d]) if pos is None else pos, i)
    advance(math.inf)
    return [{"request_id": i, "arrival_s": r.arrival_s, "workload": r.workload, "endpoint": dev[i],
             "queue_s": start[i] - r.arrival_s, "service_s": realized[i][dev[i]], "e2e_s": finish[i] - r.arrival_s}
            for i, r in enumerate(trace)]


def est_waits(trace, look, running, pending, now, names):
    out = {}
    for d in names:
        w = 0.
        if running[d] is not None:
            k, s, _ = running[d]
            w += max(0., look[d][trace[k].workload] - (now - s))
        w += sum(look[d][trace[k].workload] for k in pending[d])
        out[d] = w
    return out


def rollout_costs(names, cands, wait, new, S_pool, p, rate, rng):
    col = [SLOTS.index(w) for w in names]
    offsets = np.cumsum(rng.exponential(1. / rate, (K, H)), axis=1)
    sizes = S_pool[rng.choice(len(S_pool), (K, H), p=p)][:, :, col]
    rows = np.arange(K)
    W = np.asarray([wait[w] for w in names], float)
    costs = {}
    for w in cands:
        d0 = names.index(w)
        B = np.tile(W, (K, 1))
        B[:, d0] += new[w]
        cost = B[:, d0] ** 2
        for h in range(H):
            t = offsets[:, h]
            c_all = np.maximum(B - t[:, None], 0.) + sizes[:, h, :]
            j = c_all.argmin(axis=1)
            c = c_all[rows, j]
            B[rows, j] = t + c
            cost = cost + c ** 2
        costs[w] = float(cost.mean())
    return costs


def best_position(trace, look, running, pending, now, d, s_new, q=2., m=None):
    """Position minimizing new completion^q + overtaken jobs' extra response^q; returns the squared-cost delta."""
    run = 0. if running[d] is None else max(0., look[d][trace[running[d][0]].workload] - (now - running[d][1]))
    ests = [look[d][trace[k].workload] for k in pending[d]]
    ages = [now - trace[k].arrival_s for k in pending[d]]
    base = np.cumsum([0.] + ests)                      # completion-from-now of each queued job's predecessor sum
    resp = [ages[j] + run + base[j + 1] for j in range(len(ests))]
    best_cost, best_pos, best_sq = None, len(ests), None
    tail_q = tail_sq = 0.
    # scan from the end so the overtaken set grows incrementally
    lowest = 0 if m is None else max(0, len(ests) - m)      # overtake at most m queued requests
    for pos in range(len(ests), lowest - 1, -1):
        if pos < len(ests):
            tail_q += (resp[pos] + s_new) ** q - resp[pos] ** q
            tail_sq += (resp[pos] + s_new) ** 2 - resp[pos] ** 2
        cost = (run + base[pos] + s_new) ** q + tail_q
        if best_cost is None or cost < best_cost - 1e-9:
            best_cost, best_pos, best_sq = cost, pos, (run + base[pos] + s_new) ** 2 + tail_sq
    end_cost = (run + base[-1] + s_new) ** 2
    return best_pos, best_sq - end_cost


# ---------------------------------------------------------------- policies
def make_policies(ctx, avail):
    trace, look = ctx["trace"], ctx["look"]

    def ect(i, r, running, pending, now):
        names = avail(i)
        wait = est_waits(trace, look, running, pending, now, names)
        return min(names, key=lambda d: wait[d] + look[d][r.workload]), None

    def guard(i, r, running, pending, now, beta=BETA):
        names = avail(i)
        wait = est_waits(trace, look, running, pending, now, names)
        new = {d: look[d][r.workload] for d in names}
        best = min(wait[d] + new[d] for d in names)
        return names, wait, new, [d for d in names if wait[d] + new[d] <= (1. + beta) * best]

    def ect_seq(i, r, running, pending, now):           # ablation: ECT device + RO-S queue placement, no rollout
        names = avail(i)
        wait = est_waits(trace, look, running, pending, now, names)
        d = min(names, key=lambda x: wait[x] + look[x][r.workload])
        return d, best_position(trace, look, running, pending, now, d, look[d][r.workload], 4., 1)[0]

    def rog(i, r, running, pending, now, seq=False, q=2., m=None, beta=BETA):
        names, wait, new, cands = guard(i, r, running, pending, now, beta)
        if len(cands) == 1 and not seq:
            return cands[0], None
        rng = np.random.default_rng([*ctx["seed"], i])
        costs = (rollout_costs(names, cands, wait, new, ctx["S_pool"], ctx["p"], ctx["rate"], rng)
                 if len(cands) > 1 else {cands[0]: 0.})
        if not seq:
            return min(costs, key=costs.get), None
        pos = {}
        for d in cands:
            pos[d], delta = best_position(trace, look, running, pending, now, d, new[d], q, m)
            costs[d] += delta
        d = min(costs, key=costs.get)
        return d, pos[d]

    def value(i, r, running, pending, now, seq=False):
        names, wait, new, cands = guard(i, r, running, pending, now)
        if len(cands) == 1:
            d = cands[0]
        else:
            X = np.asarray([features(r, wait, new, running, pending, names, d, ctx) for d in cands])
            d = cands[int(np.argmin(ctx["model"].predict(X)))]
        if not seq:
            return d, None
        return d, best_position(trace, look, running, pending, now, d, new[d])[0]

    return {"ect": ect, "rog": rog, "roS": lambda *a: rog(*a, seq=True),
            "roS3": lambda *a: rog(*a, seq=True, q=3.), "roS4": lambda *a: rog(*a, seq=True, q=4.),
            "roS6": lambda *a: rog(*a, seq=True, q=6.), "roS8": lambda *a: rog(*a, seq=True, q=8.),
            "roS4m1": lambda *a: rog(*a, seq=True, q=4., m=1), "roS4m2": lambda *a: rog(*a, seq=True, q=4., m=2),
            "roS6m2": lambda *a: rog(*a, seq=True, q=6., m=2),
            "roV": value, "roSV": lambda *a: value(*a, seq=True),
            "ectE": ect, "ectS": ect_seq, "roE": lambda *a: rog(*a, beta=1e9)}


def features(r, wait, new, running, pending, names, a, ctx):
    md = ctx["metadata"][r.workload]
    comp = {d: wait[d] + new[d] for d in names}
    cmin = min(comp.values())
    x = []
    for d in SLOTS:
        on = d in names
        x += [float(on), wait.get(d, 0.) if on else 0., new.get(d, 0.) if on else 0.,
              float(len(pending[d]) + (running[d] is not None)) if on else 0., float(d == a)]
    x += [comp[a], comp[a] - cmin, comp[a] / max(cmin, 1e-3), math.log1p(ctx["lhat"][r.workload]),
          math.log1p(md["prompt_tokens"]), ctx["rate"]]
    return x


# ---------------------------------------------------------------- RO-V training
def forward_cost(trace, realized, look, snapshot, i, a, avail, horizon):
    """Hindsight cost of placing request i on a, then ECT for the next requests (true outcomes)."""
    jobs = {d: list(v) for d, v in snapshot.items()}       # (start, finish_true, est)
    total = 0.
    for m in range(i, min(len(trace), i + horizon + 1)):
        r = trace[m]
        t = r.arrival_s
        if m == i:
            d = a
        else:
            names = avail(m)
            best, d = None, None
            for x in names:
                w = 0.
                for s, f, e in jobs[x]:
                    if f > t:
                        w += e if s > t else max(0., e - (t - s))
                c = w + look[x][r.workload]
                if best is None or c < best:
                    best, d = c, x
        last = max([f for _, f, _ in jobs[d]] + [t])
        f = last + realized[m][d]
        jobs[d].append((last, f, look[d][r.workload]))
        total += (f - t) ** 2
    return total


def train_fold(job):
    if "samples" not in STATE:
        s, f, h, m, scale, _ = fsg.build_state(job["args"])
        STATE.update(samples=s, folds=f, hardware=h, metadata=m, scale=scale)
    samples, hardware, metadata = STATE["samples"], STATE["hardware"], STATE["metadata"]
    hold, oof = job["hold"], job["oof"]
    held = STATE["folds"][hold]
    train = sorted(set(samples) - held)
    S_pool, p = future_pool(train, metadata, hardware, oof)
    rng = np.random.default_rng([hold, 99])
    X, Y = [], []
    for seed in TRAIN_SEEDS:
        for rate in RATES:
            for bursty in (False, True):
                scen = rng.choice(["fixed", "fixed", "join", "leave"])
                churn = SLOTS[int(rng.integers(3))]
                offered = rate * STATE["scale"]
                trace, frame, pf, extra = _build_keys(STATE, train, held, seed, offered, bursty, 400)
                actual = pf[2]
                lhat = predicted_lengths({r.workload for r in trace}, metadata, oof)
                look = {w: {r.workload: service(metadata[r.workload], lhat[r.workload], hardware[w]) for r in trace}
                        for w in SLOTS}
                realized = [{w: float(actual[i, j]) for j, w in enumerate(SLOTS)} for i in range(len(trace))]
                avail = availability(scen, churn)
                ctx = dict(trace=trace, look=look, metadata=metadata, lhat=lhat, S_pool=S_pool, p=p,
                           rate=offered, seed=(seed, hold, int(1000 * rate), int(bursty), 5))
                pol = make_policies(ctx, avail)
                records = []

                def recorder(i, r, running, pending, now):
                    names = avail(i)
                    wait = est_waits(trace, look, running, pending, now, names)
                    new = {d: look[d][r.workload] for d in names}
                    best = min(wait[d] + new[d] for d in names)
                    cands = [d for d in names if wait[d] + new[d] <= (1. + BETA) * best]
                    if len(cands) > 1:
                        snap = {}
                        for d in SLOTS:
                            lst = []
                            if running[d] is not None:
                                k, s, f = running[d]
                                lst.append((s, f, look[d][trace[k].workload]))
                                t0 = f
                                for k2 in pending[d]:
                                    lst.append((t0, t0 + realized[k2][d], look[d][trace[k2].workload]))
                                    t0 += realized[k2][d]
                            snap[d] = lst
                        records.append((i, snap, cands,
                                        [features(r, wait, new, running, pending, names, d, ctx) for d in cands]))
                    return pol["rog"](i, r, running, pending, now)
                replay_order(trace, realized, recorder)
                for i, snap, cands, feats in records:
                    costs = np.asarray([forward_cost(trace, realized, look, snap, i, d, avail, HV) for d in cands])
                    adv = (costs - costs.mean()) / (costs.mean() + 1.)
                    X.extend(feats)
                    Y.extend(adv.tolist())
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, max_leaf_nodes=31, random_state=hold)
    model.fit(np.asarray(X), np.asarray(Y))
    return hold, model, len(Y)


# ---------------------------------------------------------------- evaluation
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
    offered = rate * STATE["scale"] * (job["leave_rate_factor"] if scenario == "leave" else 1.)
    trace, frame, pf, extra = _build_keys(STATE, held, held, seed, offered, bursty, 400)
    estimate, actual = pf[1], pf[2]
    lhat = predicted_lengths({r.workload for r in trace}, metadata, oof)
    look = {w: {r.workload: service(metadata[r.workload], lhat[r.workload], hardware[w]) for r in trace} for w in SLOTS}
    look_ridge = {w: {r.workload: float(estimate[i, j]) for i, r in enumerate(trace)} for j, w in enumerate(SLOTS)}
    realized = [{w: float(actual[i, j]) for j, w in enumerate(SLOTS)} for i in range(len(trace))]
    fastest = max(SLOTS, key=lambda w: hardware[w]["decode_tps"])
    churn = SLOTS[job["churn_slot"]] if job.get("churn_slot") is not None else fastest
    avail = availability(scenario, churn)
    seed_t = (seed, hold, int(1000 * rate), int(bursty))
    ctx = dict(trace=trace, look=look, metadata=metadata, lhat=lhat, S_pool=S_pool, p=p, rate=offered,
               seed=seed_t, model=job["model"])
    pol = make_policies(ctx, avail)
    rog_ref = simulate_replay(trace, realized, look, rog_policy(avail, S_pool, p, offered, seed_t, BETA, []))
    out = {"key": list(job["key"]), "scenario": scenario,
           "ect": metrics(simulate_replay(trace, realized, look_ridge, ect_policy(avail))),
           "goodserve": metrics(simulate_replay(trace, realized, look_ridge, goodserve_policy(avail, hardware)))}
    if any(n.endswith("_or") for n in job["methods"]):     # oracle: true service times as the estimates
        look_true = {w: {} for w in SLOTS}
        for i, r in enumerate(trace):
            for w in SLOTS:
                look_true[w].setdefault(r.workload, realized[i][w])
        pol_or = make_policies(dict(ctx, look=look_true), avail)
    for name in job["methods"]:
        rows = replay_order(trace, realized, pol_or[name[:-3]] if name.endswith("_or") else pol[name])
        out[name] = metrics(rows)
        if name == "rog":
            out["consistency_s"] = max(abs(a["e2e_s"] - b["e2e_s"]) for a, b in zip(rows, rog_ref))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "oof", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", action="append", required=True)
    parser.add_argument("--scenarios", nargs="+", default=["fixed"])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=["rog", "roS", "roV", "roSV"])
    parser.add_argument("--churn-slot", type=int)
    parser.add_argument("--leave-rate-factor", type=float, default=.56)
    a = parser.parse_args()
    a.cpu_paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    oof = json.loads(a.oof.read_text(encoding="utf-8"))["predictions_log1p"]
    models, ntrain = {h: None for h in range(4)}, {}
    with ProcessPoolExecutor(15) as pool:
        if any(m in a.methods for m in ("roV", "roSV")):
            for hold, model, n in pool.map(train_fold, [{"args": a, "hold": h, "oof": oof} for h in range(4)]):
                models[hold], ntrain[hold] = model, n
        jobs = [{"args": a, "key": (hd, s, r, b), "scenario": sc, "oof": oof, "methods": a.methods,
                 "model": models[hd], "churn_slot": a.churn_slot, "leave_rate_factor": a.leave_rate_factor}
                for sc in a.scenarios for hd in range(4) for s in a.seeds for r in RATES for b in (False, True)]
        rows = list(pool.map(cell, jobs))
    result = {"screen": "rox2_dev.py RO-S / RO-V (development seeds)", "devices": a.device, "seeds": a.seeds,
              "training_decisions": ntrain,
              "consistency_max_s": max(r.get("consistency_s", 0.) for r in rows), "results": {}}
    for sc in a.scenarios:
        sub = [r for r in rows if r["scenario"] == sc]
        tgt = [r for r in sub if abs(r["key"][2] - .18) < 1e-9 and r["key"][3]]
        res = {}
        for v in a.methods:
            res[v] = {"vs_ect": change(sub, v, "ect"), "vs_goodserve": change(sub, v, "goodserve"),
                      "vs_rog": change(sub, v, "rog") if v != "rog" else None,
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
