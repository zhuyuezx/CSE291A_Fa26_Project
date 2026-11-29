"""A low-cost, distribution-aware capacity-price routing hypothesis.

The prior learns which device has scarce capability for *future tail-critical*
request shapes. At dispatch, assigning a job to that device pays a shadow
price proportional to the time it occupies scarce capacity and the chance a
new request arrives while it is occupied. This is a development hypothesis,
not an established improvement or a claim of research novelty.
"""

import math
from statistics import median

import numpy as np

from tail_externality_critic import _summary, _visible


SLO = 25.


def shadow_price(service, target=SLO):
    """Learn each device's expected tail-relevant loss if it were unavailable.

    The input is a prior-only representative set of request-shape predictions,
    not future test arrivals or outcomes. No device-specific free parameter is
    fitted, so a newly joined device can be priced from its hardware profile.
    """
    service = np.asarray(service, dtype=float)
    if service.ndim != 2 or service.shape[1] != 3 or np.any(service <= 0):
        raise ValueError("Expected a positive request-by-three-device matrix")
    fastest = np.min(service, axis=1)
    risk_weight = 1. / (1. + np.exp(np.clip(-(fastest - target) / 5., -30., 30.)))
    scarcity = np.empty(3)
    for j in range(3):
        alternative = np.min(np.delete(service, j, axis=1), axis=1)
        scarcity[j] = np.mean((alternative - fastest) * risk_weight)
    return scarcity


def replay(data, price, beta=0., tail_weight=0., rate=.18, capture=False):
    arrivals, estimate, actual, _ = data
    queue = [[], [], []]
    available = np.zeros(3)
    response = np.empty(len(arrivals))
    routes = []
    for i, now in enumerate(arrivals):
        waits = _visible(queue, now)
        service = estimate[i]
        total = waits + service
        arrivals_during = np.exp(-rate * waits) * (-np.expm1(-rate * service))
        score = (total + tail_weight * np.maximum(0., total - SLO) +
                 beta * price * arrivals_during)
        worker = int(np.argmin(score))
        start = max(now, available[worker])
        finish = start + actual[i, worker]
        available[worker] = finish
        queue[worker].append((start, finish, service[worker]))
        response[i] = finish - now
        if capture:
            routes.append(worker)
    result = _summary(response)
    if capture:
        result["routes"] = [routes.count(j) for j in range(3)]
    return result


def _loss(rows, references):
    parts = []
    for row, reference in zip(rows, references):
        ratio = row["p95_s"] / reference["p95_s"]
        parts.append(ratio + .5 * max(0., row["p99_s"] / reference["p99_s"] - 1.02) +
                     .5 * max(0., row["tail5_mean_s"] / reference["tail5_mean_s"] - 1.02) +
                     .2 * max(0., row["mean_s"] / reference["mean_s"] - 1.03) +
                     2. * max(0., reference["slo_fraction"] - row["slo_fraction"]))
    return float(np.mean(parts) + .5 * np.mean(np.maximum(0., np.asarray(parts) - 1.03)))


def fit(traces, price):
    reference = [replay(data, price) for data, _ in traces]
    candidates = [(0., 0.)] + [(beta, tail) for beta in (.5, 1., 2., 4., 8., 16.)
                                 for tail in (0., .25, .5, 1., 2.)]
    results = []
    for beta, tail in candidates:
        rows = [replay(data, price, beta, tail, rate) for data, rate in traces]
        results.append((beta, tail, _loss(rows, reference)))
    best = min(results, key=lambda row: (row[2], row[0], row[1]))
    return {"beta": best[0], "tail_weight": best[1],
            "price": price.tolist(), "training_loss": best[2],
            "training_grid": results}
