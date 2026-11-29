"""Train-only counterfactual critic for a fast, whole-trace tail router.

Every action label replays the *entire remaining development trace* after
forcing one assignment. The continuation is a fixed, non-oracle ECT rule.
The fitted policy sees only current request and queue features at dispatch.
No final-test request or outcome is read here.
"""

import math
from statistics import median

import numpy as np


BASE = np.array([1., 0., 0., 0., 0., 0.])
SLO = 25.


def _rank(values, q):
    return float(np.partition(values, math.ceil(q * len(values)) - 1)[
        math.ceil(q * len(values)) - 1])


def _summary(response):
    return {"p95_s": _rank(response, .95), "p99_s": _rank(response, .99),
            "mean_s": float(np.mean(response)),
            "tail5_mean_s": float(np.mean(np.sort(response)[-math.ceil(.05 * len(response)):])),
            "slo_fraction": float(np.mean(response <= SLO))}


def _visible(queue, now):
    waits = np.empty(3)
    for j in range(3):
        queue[j] = [job for job in queue[j] if job[1] > now]
        waits[j] = sum(max(0., job[2] - max(0., now - job[0])) for job in queue[j])
    return waits


def features(service, waits, long_output):
    """Shared-device features; no endpoint identity or unavailable future data."""
    total = service + waits
    shortest = float(np.min(service))
    other_wait = np.asarray([(sum(waits) - waits[j]) / 2 for j in range(3)])
    other_service = np.asarray([(sum(service) - service[j]) / 2 for j in range(3)])
    return np.column_stack((
        total, service, waits, np.maximum(0., total - SLO),
        np.maximum(0., total - 35.), service * waits / SLO,
        long_output * service, long_output * waits,
        service - shortest, other_wait, other_service,
        (service - other_service) * long_output,
        waits * other_service / SLO,
    ))


def _choose(service, waits, long_output, policy=None, alpha=1.):
    local = service + waits
    if policy is None:
        return int(np.argmin(local))
    x = features(service, waits, long_output)
    correction = ((x - policy["center"]) / policy["scale"]) @ policy["weights"]
    return int(np.argmin(local + alpha * correction))


def _step(i, data, queue, available, policy=None, alpha=1., forced=None):
    arrivals, estimate, actual, long_output = data
    now = arrivals[i]
    waits = _visible(queue, now)
    worker = (forced if forced is not None else
              _choose(estimate[i], waits, long_output[i], policy, alpha))
    start = max(now, available[worker])
    finish = start + actual[i, worker]
    available[worker] = finish
    queue[worker].append((start, finish, estimate[i, worker]))
    return finish - now, worker, waits


def replay(data, policy=None, alpha=1., capture=False):
    queue = [[], [], []]
    available = np.zeros(3)
    response = np.empty(len(data[0]))
    route = []
    for i in range(len(response)):
        response[i], worker, _ = _step(i, data, queue, available, policy, alpha)
        if capture:
            route.append(worker)
    result = _summary(response)
    if capture:
        result["routes"] = [route.count(j) for j in range(3)]
    return result


def _tail_cost(response, target):
    # CVaR-style positive-part loss protects the whole tail rather than
    # moving a few requests just across the p95 order statistic.
    return float(.05 * np.sum(response) +
                 2. * np.maximum(0., response - target).sum() +
                 .5 * np.maximum(0., response - max(target * 1.35, SLO)).sum() +
                 2. * np.maximum(0., response - SLO).sum())


def action_labels(data, target, stride=4):
    """Counterfactual cost of each action from an ECT-generated prefix."""
    arrivals, estimate, actual, long_output = data
    n = len(arrivals)
    queue = [[], [], []]
    available = np.zeros(3)
    rows = []
    for i in range(n):
        if i % stride == 0:
            copy_queue = [jobs.copy() for jobs in queue]
            waits = _visible(copy_queue, arrivals[i])
            x = features(estimate[i], waits, long_output[i])
            local = estimate[i] + waits
            cost = []
            for forced in range(3):
                future_queue = [jobs.copy() for jobs in queue]
                future_available = available.copy()
                future_response = np.empty(n - i)
                for k in range(i, n):
                    future_response[k - i], _, _ = _step(
                        k, data, future_queue, future_available,
                        forced=forced if k == i else None)
                cost.append(_tail_cost(future_response, target))
            # Train only action *differences* within each state. The current
            # ECT score is the low-variance prior; the critic learns residual
            # future harm, including the current request's tail cost.
            y = np.asarray(cost) - local
            rows.append((x - x.mean(axis=0), y - y.mean()))
        _step(i, data, queue, available)
    return rows


def fit(traces, stride=4, regularization=100.):
    baselines = [replay(data) for data in traces]
    target = median(row["p95_s"] for row in baselines)
    rows = [item for data in traces for item in action_labels(data, target, stride)]
    x = np.vstack([row[0] for row in rows])
    y = np.concatenate([row[1] for row in rows])
    scale = np.maximum(x.std(axis=0), 1e-6)
    z = x / scale
    weights = np.linalg.solve(z.T @ z + regularization * np.eye(z.shape[1]), z.T @ y)
    return {"center": np.zeros(x.shape[1]).tolist(), "scale": scale.tolist(),
            "weights": weights.tolist(), "target_s": target,
            "states": len(rows), "regularization": regularization}


def screen(traces, validation, stride=4, regularization=100.):
    policy = fit(traces, stride, regularization)
    alphas = (0., .125, .25, .5, 1.)
    training = {alpha: [replay(data, policy, alpha) for data in traces] for alpha in alphas}
    baseline = training[0.]

    def loss(rows):
        ratios = [row["p95_s"] / ref["p95_s"] for row, ref in zip(rows, baseline)]
        guards = [max(0., row["p99_s"] / ref["p99_s"] - 1.02) +
                  max(0., row["tail5_mean_s"] / ref["tail5_mean_s"] - 1.02)
                  for row, ref in zip(rows, baseline)]
        return float(np.mean(ratios) + .5 * np.mean(guards) +
                     .5 * np.mean(np.maximum(0., np.asarray(ratios) - 1.03)))

    selected = min(alphas, key=lambda value: (loss(training[value]), value))
    policy["alpha"] = selected
    heldout = [{"baseline": replay(data), "critic": replay(data, policy, selected)}
               for data in validation]
    return policy, heldout
