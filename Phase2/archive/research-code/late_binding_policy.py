"""Bounded-commitment (late-binding) dispatch for the direct capability score.

A request is committed to its best-scoring available worker only when that
worker is observably idle (no unfinished committed job), or when ``tau > 0``
and the worker's estimated committed backlog is at most ``tau`` seconds. An
overrunning job has zero *estimated* remaining work but is still observably
busy, so ``tau = 0`` is true late binding rather than a forecast. Otherwise it
waits in a central FIFO pending list and is re-scored at every later event
(arrival, completion, or a backlog crossing ``tau``). Pending requests are
scanned in arrival order, so the oldest request gets the first chance at each
event. ``tau = inf`` reproduces early binding exactly.

Each request still runs entirely on one worker, and a committed request never
migrates. The score itself is unchanged; ``tau`` only bounds how much
estimated work a new request may be committed behind.
"""

import math

import numpy as np

from tail_capability_policy import BASE, WIDTH, features, replay as early_replay
from tail_externality_critic import _summary


EPS = 1e-9


def _reference_lb_replay(data, theta, tail_target=50., tau=math.inf, capture=False,
                         mode="wait"):
    """``mode='wait'`` holds a request until its best-scoring worker is
    committable; ``mode='conserve'`` commits to the best-scoring worker among
    those currently committable (work conserving)."""
    if mode not in ("wait", "conserve"):
        raise ValueError(mode)
    if math.isinf(tau):
        return early_replay(data, theta, tail_target, capture)
    arrivals, estimate, actual, long_output, capability = data
    n = len(arrivals)
    jobs = [[], [], []]                  # committed: [start, finish, estimate]
    free_at = np.zeros(3)
    response = np.full(n, np.nan)
    routes = np.full(n, -1)
    pending = []
    nxt, now = 0, 0.

    def waits(t):
        w = np.zeros(3)
        for j in range(3):
            jobs[j] = [job for job in jobs[j] if job[1] > t]
            for start, _, est in jobs[j]:
                w[j] += max(0., est - (t - start)) if start <= t else est
        return w

    while nxt < n or pending:
        while nxt < n and arrivals[nxt] <= now + EPS:
            pending.append(nxt)
            nxt += 1
        progressed = True
        while progressed and pending:
            progressed = False
            for k, i in enumerate(pending):
                w = waits(now)
                scores = features(estimate[i], w, long_output[i], tail_target,
                                  capability) @ theta
                ready = np.array([not jobs[x] or (tau > 0 and w[x] <= tau + EPS)
                                  for x in range(3)])
                if mode == "conserve":
                    if not ready.any():
                        continue
                    j = int(np.argmin(np.where(ready, scores, np.inf)))
                else:
                    j = int(np.argmin(scores))
                if ready[j]:
                    start = max(now, free_at[j])
                    finish = start + actual[i, j]
                    free_at[j] = finish
                    jobs[j].append([start, finish, estimate[i, j]])
                    response[i] = finish - arrivals[i]
                    routes[i] = j
                    pending.pop(k)
                    progressed = True
                    break
        events = []
        if nxt < n:
            events.append(arrivals[nxt])
        w = waits(now)
        for j in range(3):
            events.extend(job[1] for job in jobs[j] if job[1] > now)
            if pending and w[j] > tau:
                events.append(now + (w[j] - tau))
        future = [t for t in events if t > now + EPS]
        if not future:
            if pending and not events:
                raise RuntimeError("Late-binding replay stalled with pending work")
            now += 1e-3
            continue
        now = min(future)
    result = _summary(response)
    if capture:
        result["routes"] = [int(np.sum(routes == j)) for j in range(3)]
    return result


def _batch_scores(service, waits, long_output, tail_target, capability, theta):
    """Scores for many pending requests sharing one backlog vector.

    Row-for-row identical to ``features(...) @ theta`` from the capability
    policy; ``service`` is (P, 3), ``waits`` is (3,), ``long_output`` is (P,).
    """
    q = waits[None, :]
    L = long_output[:, None].astype(float)
    total = service + q
    fastest = service.min(axis=1, keepdims=True)
    least_wait = float(np.min(waits))
    cols = (service, np.broadcast_to(q, service.shape), service * q / tail_target,
            np.maximum(0., total - tail_target), L * service, L * q,
            service - fastest, np.broadcast_to((q < .001).astype(float), service.shape),
            np.broadcast_to(q * q / tail_target, service.shape),
            service * service / tail_target,
            np.broadcast_to(q - least_wait, service.shape), L * (service - fastest),
            (1. - L) * capability[None, :, 1], L * capability[None, :, 0])
    return np.stack(cols, axis=-1) @ theta


def lb_replay(data, theta, tail_target=50., tau=math.inf, capture=False,
              mode="wait"):
    """Vectorized bounded-commitment replay, equivalent to the reference scan.

    ``mode='wait'`` holds a request until its best-scoring worker is
    committable; ``mode='conserve'`` commits to the best-scoring worker among
    those currently committable (work conserving). Pending requests are
    considered in arrival order: the earliest committable one commits first.
    """
    if mode not in ("wait", "conserve"):
        raise ValueError(mode)
    if math.isinf(tau):
        return early_replay(data, theta, tail_target, capture)
    arrivals, estimate, actual, long_output, capability = data
    theta = np.asarray(theta, float)
    n = len(arrivals)
    jobs = [[], [], []]
    free_at = np.zeros(3)
    response = np.full(n, np.nan)
    routes = np.full(n, -1)
    pending = []
    nxt, now = 0, 0.

    def state(t):
        w = np.zeros(3)
        busy = np.zeros(3, bool)
        for j in range(3):
            jobs[j] = [job for job in jobs[j] if job[1] > t]
            busy[j] = bool(jobs[j])
            for start, _, est in jobs[j]:
                w[j] += max(0., est - (t - start)) if start <= t else est
        return w, busy

    while nxt < n or pending:
        while nxt < n and arrivals[nxt] <= now + EPS:
            pending.append(nxt)
            nxt += 1
        while pending:
            w, busy = state(now)
            ready = ~busy | ((tau > 0) & (w <= tau + EPS))
            if not ready.any():
                break
            idx = np.asarray(pending)
            scores = _batch_scores(estimate[idx], w, long_output[idx], tail_target,
                                   capability, theta)
            if mode == "conserve":
                choice = np.argmin(np.where(ready[None, :], scores, np.inf), axis=1)
                ok = np.ones(len(idx), bool)
            else:
                choice = np.argmin(scores, axis=1)
                ok = ready[choice]
            hits = np.flatnonzero(ok)
            if not len(hits):
                break
            k = int(hits[0])
            i, j = int(idx[k]), int(choice[k])
            start = max(now, free_at[j])
            finish = start + actual[i, j]
            free_at[j] = finish
            jobs[j].append([start, finish, estimate[i, j]])
            response[i] = finish - arrivals[i]
            routes[i] = j
            pending.pop(k)
        events = [arrivals[nxt]] if nxt < n else []
        w, _ = state(now)
        for j in range(3):
            events.extend(job[1] for job in jobs[j] if job[1] > now)
            if pending and w[j] > tau:
                events.append(now + (w[j] - tau))
        future = [t for t in events if t > now + EPS]
        if not future:
            if pending and not events:
                raise RuntimeError("Late-binding replay stalled with pending work")
            now += 1e-3
            continue
        now = min(future)
    result = _summary(response)
    if capture:
        result["routes"] = [int(np.sum(routes == j)) for j in range(3)]
    return result


def objective(theta, traces, references, target, tau, mode="wait"):
    losses = []
    for data, ref in zip(traces, references):
        row = lb_replay(data, theta, target, tau, mode=mode)
        p95 = row["p95_s"] / ref["p95_s"]
        p99 = max(0., row["p99_s"] / ref["p99_s"] - 1.02)
        tail = max(0., row["tail5_mean_s"] / ref["tail5_mean_s"] - 1.02)
        mean = max(0., row["mean_s"] / ref["mean_s"] - 1.03)
        slo = max(0., ref["slo_fraction"] - row["slo_fraction"])
        losses.append(p95 + .5 * p99 + .5 * tail + .2 * mean + 2. * slo)
    losses = np.asarray(losses)
    return float(np.mean(losses) + .5 * np.mean(np.maximum(0., losses - 1.03)))


def fit(traces, references, rng, tau, candidates=120, mode="wait"):
    """Same constrained random search as the frozen capability fit, with tau fixed."""
    target = float(np.median([early_replay(data, BASE)["p95_s"] for data in traces]))
    seeds = [BASE.copy(),
             np.r_[(.5, 1., 0., 0., 0., 0., 0., 0., .1, 0., 0., 0.), 0., 0.],
             np.r_[(1., .7, 0., 0., 0., 0., 0., 0., .1, 0., 0., 0.), 0., 0.]]
    for seed in seeds:
        seed[8] = .1
    scored = [(objective(theta, traces, references, target, tau, mode), theta.copy())
              for theta in seeds]
    best_loss, best = min(scored, key=lambda row: row[0])
    scale = np.array((.8, .8, .3, .3, .5, .5, .5, 2., .2, .2, .4, .4, 3., 3.))
    for index in range(candidates):
        if index < candidates // 3:
            proposal = seeds[index % len(seeds)] + rng.normal(size=WIDTH) * scale
        else:
            temperature = .5 * (1 - index / candidates) + .08
            proposal = best + rng.normal(size=WIDTH) * scale * temperature
        proposal[:2] = np.clip(proposal[:2], .05, 3.)
        proposal[7] = np.clip(proposal[7], -5., 0.)
        proposal[[2, 3, 5, 10]] = np.maximum(0., proposal[[2, 3, 5, 10]])
        proposal[8] = max(.1, proposal[8])
        proposal[12:] = np.clip(proposal[12:], 0., 10.)
        loss = objective(proposal, traces, references, target, tau, mode)
        if loss < best_loss:
            best_loss, best = loss, proposal
    return {"weights": best.tolist(), "target_s": target,
            "tau_s": None if math.isinf(tau) else tau, "mode": mode,
            "train_loss": best_loss, "parameter_count": WIDTH + 1,
            "monotone_backlog": True, "capability_features": True}
