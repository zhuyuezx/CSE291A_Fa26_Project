"""Simulated routing policies.

Two calling conventions, one per replay engine:
- ect_policy / goodserve_policy / rog_policy pick a device from predicted completion times
  (engine.replay, FIFO queues);
- make_policies() returns policies that see the running and waiting jobs and may also pick a
  queue position (engine.replay_order). These include RO-S and the ablation variants.
"""

from collections import Counter

import numpy as np

from ros.sim.fleet import SLOTS, predicted_lengths, service_time
from ros.workload import CLASS_QUOTAS

BETA, K, H = .25, 16, 20       # RO-G guard; rollout: K sampled futures of H requests


def indexed(fn):
    counter = [0]

    def choose(request, completion, predicted):
        i = counter[0]
        counter[0] += 1
        return fn(i, request, completion, predicted)
    return choose


def time_now():
    import time
    return time.perf_counter()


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


def future_pool(train_keys, metadata, hardware, oof):
    lengths = predicted_lengths(train_keys, metadata, oof)
    counts = Counter(metadata[k]["cls"] for k in train_keys)
    total = sum(CLASS_QUOTAS.values())
    w = np.asarray([CLASS_QUOTAS.get(metadata[k]["cls"], 0) / total / (counts[metadata[k]["cls"]] / len(train_keys))
                    for k in train_keys])
    S = np.asarray([[service_time(metadata[k], lengths[k], hardware[d]) for d in SLOTS] for k in train_keys])
    return S, w / w.sum()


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

    turn = [0]

    def round_robin(i, r, running, pending, now):
        names = avail(i)
        turn[0] += 1
        return names[(turn[0] - 1) % len(names)], None

    def least_outstanding(i, r, running, pending, now):     # fewest running + waiting requests
        return min(avail(i), key=lambda d: len(pending[d]) + (running[d] is not None)), None

    def always(slot):                                       # one device only (falls back to ECT if it is absent)
        def fn(i, r, running, pending, now):
            return (slot, None) if slot in avail(i) else ect(i, r, running, pending, now)
        return fn

    return {**{f"always-{d}": always(d) for d in SLOTS},
            "round-robin": round_robin,
            "least-outstanding": least_outstanding,
            "ect-embed": ect,                                   # ECT with embedding lengths
            "ect-queue": ect_seq,                               # ECT device + RO-S queue placement
            "ro-e": lambda *a: rog(*a, beta=1e9),               # rollout without the guard
            "ro-g": rog,
            "ro-s-unlimited": lambda *a: rog(*a, seq=True, q=4.),
            "ro-s": lambda *a: rog(*a, seq=True, q=4., m=1)}
