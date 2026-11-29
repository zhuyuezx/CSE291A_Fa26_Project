"""Tail-aware expected externality of one assignment under a learned demand mix.

This development policy prices the *next* request drawn from a prior class
distribution at several possible arrival gaps. Its cost comes from the
increase in the best achievable future tail loss caused by placing the
current request on a worker. At deployment it would use only current queue
estimates and a small precomputed class-by-device service table.
"""

import math

import numpy as np

from tail_externality_critic import _summary, _visible


SLO = 25.
GAP_SCALES = np.array([.25, .75, 1.5])
GAP_WEIGHTS = np.array([.3, .5, .2])


def future_externality(waits, service, class_service, class_probs, rate):
    """Expected extra future tail excess caused by each possible assignment."""
    gaps = GAP_SCALES / rate
    base = np.maximum(0., waits[None, None, :] - gaps[:, None, None]) + class_service[None, :, :]
    best = np.min(base, axis=2)
    base_loss = np.maximum(0., best - SLO)
    prices = np.zeros(3)
    for j in range(3):
        after_j = np.maximum(0., waits[j] + service[j] - gaps[:, None]) + class_service[None, :, j]
        others = np.min(np.delete(base, j, axis=2), axis=2)
        changed = np.minimum(others, after_j)
        increase = (np.maximum(0., changed - SLO) - base_loss +
                    .05 * (changed - best))
        prices[j] = GAP_WEIGHTS @ (increase @ class_probs)
    return prices


def replay(data, class_service, class_probs, beta=0., tail_weight=0., rate=.18,
           capture=False):
    arrivals, estimate, actual, _ = data
    queue = [[], [], []]
    available = np.zeros(3)
    response = np.empty(len(arrivals))
    routes = []
    for i, now in enumerate(arrivals):
        waits = _visible(queue, now)
        service = estimate[i]
        total = waits + service
        if beta:
            price = future_externality(waits, service, class_service, class_probs, rate)
            score = total + tail_weight * np.maximum(0., total - SLO) + beta * price
        else:
            score = total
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


def fit(traces, class_service, class_probs):
    reference = [replay(data, class_service, class_probs) for data, _ in traces]
    candidates = [(0., 0.)] + [(beta, tail) for beta in (.5, 1., 2., 4., 8.)
                                 for tail in (0., .5, 1., 2.)]
    results = []
    for beta, tail in candidates:
        rows = [replay(data, class_service, class_probs, beta, tail, rate)
                for data, rate in traces]
        parts = []
        for row, baseline in zip(rows, reference):
            ratio = row["p95_s"] / baseline["p95_s"]
            parts.append(ratio + .5 * max(0., row["p99_s"] / baseline["p99_s"] - 1.02) +
                         .5 * max(0., row["tail5_mean_s"] / baseline["tail5_mean_s"] - 1.02) +
                         .2 * max(0., row["mean_s"] / baseline["mean_s"] - 1.03) +
                         2. * max(0., baseline["slo_fraction"] - row["slo_fraction"]))
        loss = float(np.mean(parts) + .5 * np.mean(np.maximum(0., np.asarray(parts) - 1.03)))
        results.append((beta, tail, loss))
    best = min(results, key=lambda row: (row[2], row[0], row[1]))
    return {"beta": best[0], "tail_weight": best[1], "training_loss": best[2],
            "training_grid": results, "class_service": class_service.tolist(),
            "class_probs": class_probs.tolist()}
