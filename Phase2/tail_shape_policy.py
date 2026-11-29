"""A direct, hardware-neutral policy trained on whole-trace tail outcomes.

This candidate scores each available CPU from request service features and
current backlog. It does not call the ECT router. The score coefficients are
fitted by offline full-trace optimization and are hypotheses until validated.
"""

import math

import numpy as np

from tail_externality_critic import _summary, _visible


WIDTH = 12
BASE = np.array((1., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.))


def features(service, waits, long_output, tail_target):
    """Rows correspond to workers; no worker name, ID or future outcome."""
    total = service + waits
    fastest = float(np.min(service))
    least_wait = float(np.min(waits))
    return np.column_stack((
        service, waits, service * waits / tail_target,
        np.maximum(0., total - tail_target),
        long_output * service, long_output * waits,
        service - fastest, (waits < .001).astype(float),
        waits * waits / tail_target, service * service / tail_target,
        waits - least_wait, long_output * (service - fastest),
    ))


def choose(service, waits, long_output, theta, tail_target):
    return int(np.argmin(features(service, waits, long_output, tail_target) @ theta))


def choose_fast(service, waits, long_output, weights, tail_target):
    """Allocation-free scorer for the live router; supports device churn."""
    names = tuple(service)
    fastest = min(service.values())
    least_wait = min(waits.values())
    best_name, best_score = None, float("inf")
    scores = {}
    for name in names:
        s, q = service[name], waits[name]
        total = s + q
        value = (weights[0] * s + weights[1] * q +
                 weights[2] * s * q / tail_target +
                 weights[3] * max(0., total - tail_target) +
                 weights[4] * long_output * s +
                 weights[5] * long_output * q +
                 weights[6] * (s - fastest) +
                 weights[7] * (q < .001) +
                 weights[8] * q * q / tail_target +
                 weights[9] * s * s / tail_target +
                 weights[10] * (q - least_wait) +
                 weights[11] * long_output * (s - fastest))
        scores[name] = value
        if value < best_score:
            best_name, best_score = name, value
    return best_name, scores


def replay(data, theta, tail_target=50., capture=False):
    arrivals, estimate, actual, long_output = data
    queue = [[], [], []]
    available = np.zeros(3)
    response = np.empty(len(arrivals))
    routes = []
    for i, now in enumerate(arrivals):
        waits = _visible(queue, now)
        worker = choose(estimate[i], waits, long_output[i], theta, tail_target)
        start = max(now, available[worker])
        finish = start + actual[i, worker]
        available[worker] = finish
        queue[worker].append((start, finish, estimate[i, worker]))
        response[i] = finish - now
        if capture:
            routes.append(worker)
    result = _summary(response)
    if capture:
        result["routes"] = [routes.count(j) for j in range(3)]
        result["route_sequence"] = routes
    return result


def objective(theta, traces, references, target):
    losses = []
    for data, ref in zip(traces, references):
        row = replay(data, theta, target)
        p95 = row["p95_s"] / ref["p95_s"]
        p99 = max(0., row["p99_s"] / ref["p99_s"] - 1.02)
        tail = max(0., row["tail5_mean_s"] / ref["tail5_mean_s"] - 1.02)
        mean = max(0., row["mean_s"] / ref["mean_s"] - 1.03)
        slo = max(0., ref["slo_fraction"] - row["slo_fraction"])
        losses.append(p95 + .5 * p99 + .5 * tail + .2 * mean + 2. * slo)
    losses = np.asarray(losses)
    return float(np.mean(losses) + .5 * np.mean(np.maximum(0., losses - 1.03)))


def fit(traces, references, rng, candidates=120, stable=False,
        service_monotone=False):
    target = float(np.median([replay(data, BASE)["p95_s"] for data in traces]))
    seeds = [BASE.copy(),
             np.array((1., .5, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.)),
             np.array((.5, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.))]
    if stable:
        for seed in seeds:
            seed[8] = .1
    scored = [(objective(theta, traces, references, target), theta.copy())
              for theta in seeds]
    best_loss, best = min(scored, key=lambda row: row[0])
    history = [{"candidate": i, "loss": value} for i, (value, _) in enumerate(scored)]
    scale = np.array((.8, .8, .3, .3, .5, .5, .5, 2., .2, .2, .4, .4))
    for index in range(candidates):
        if index < candidates // 3:
            proposal = seeds[index % len(seeds)] + rng.normal(size=WIDTH) * scale
        else:
            temperature = .5 * (1 - index / candidates) + .08
            proposal = best + rng.normal(size=WIDTH) * scale * temperature
        # A negative service or backlog coefficient can lead to pathological
        # unbounded preferences outside the development traces.
        proposal[:2] = np.clip(proposal[:2], .05, 3.)
        proposal[7] = np.clip(proposal[7], -5., 5.)
        if stable:
            # All backlog-dependent terms remain nondecreasing in wait.
            # A quadratic queue term eventually dominates service affinity,
            # so a worker cannot become more attractive as its queue grows.
            proposal[[2, 3, 5, 10]] = np.maximum(0., proposal[[2, 3, 5, 10]])
            proposal[8] = max(.1, proposal[8])
            proposal[7] = min(0., proposal[7])
        if service_monotone:
            # For fixed queue state, a worker cannot improve its score by
            # becoming slower. With equal empty queues this chooses the
            # worker with the lowest estimated service time.
            proposal[[4, 6, 9, 11]] = np.maximum(0., proposal[[4, 6, 9, 11]])
        loss = objective(proposal, traces, references, target)
        if loss < best_loss:
            best_loss, best = loss, proposal
            history.append({"candidate": index + len(seeds), "loss": loss})
    return {"weights": best.tolist(), "target_s": target,
            "train_loss": best_loss, "history": history,
            "parameter_count": WIDTH, "monotone_backlog": stable,
            "monotone_service": service_monotone}
