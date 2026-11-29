"""Risk-aware direct capability score (early binding) and a bounded ES fit.

Two device-neutral features are appended to the 14 capability features:
``sigma_ij`` (the request's service-time uncertainty on worker j: class
output-length standard deviation / decode rate) and ``r_j`` (worker j's
backlog uncertainty, sqrt of summed sigma^2 over unfinished committed jobs).
Both coefficients are nonnegative, so a growing queue still cannot improve a
worker's score. See TAIL_RISK_GATE.md.
"""

from statistics import pstdev, median

import numpy as np

from tail_capability_policy import BASE as CAP_BASE, features as cap_features
from tail_externality_critic import _summary


WIDTH = 16
BASE = np.r_[CAP_BASE, 0., 0.]
SCALE = np.array((.8, .8, .3, .3, .5, .5, .5, 2., .2, .2, .4, .4, 3., 3., .5, .5))


def class_output_std(ids, metadata, samples, workers=("C1", "C2", "C3")):
    """Training-only output-length standard deviation per request class."""
    groups = {}
    for key in ids:
        value = median(samples[key][w]["output_tokens"] for w in workers)
        groups.setdefault(metadata[key]["cls"], []).append(value)
    return {kind: (pstdev(values) if len(values) > 1 else 0.)
            for kind, values in groups.items()}


def sigma_matrix(trace, metadata, hardware, class_std, workers=("C1", "C2", "C3")):
    pooled = float(np.mean(list(class_std.values())))
    return np.asarray([[class_std.get(metadata[r.workload]["cls"], pooled) /
                        hardware[w]["decode_tps"] for w in workers] for r in trace])


def features(service, waits, long_output, tail_target, capability, sigma, risk):
    return np.column_stack((cap_features(service, waits, long_output, tail_target,
                                         capability), sigma, risk))


def project(theta):
    theta = theta.copy()
    theta[:2] = np.clip(theta[:2], .05, 3.)
    theta[7] = np.clip(theta[7], -5., 0.)
    theta[[2, 3, 5, 10]] = np.maximum(0., theta[[2, 3, 5, 10]])
    theta[8] = max(.1, theta[8])
    theta[12:14] = np.clip(theta[12:14], 0., 10.)
    if len(theta) > 14:
        theta[14:] = np.clip(theta[14:], 0., 10.)
    return theta


def replay(data, theta, tail_target=50., capture=False):
    """Early-binding replay. ``data`` = (arrivals, estimate, actual,
    long_output, capability, sigma). With 14 weights the risk terms are off."""
    arrivals, estimate, actual, long_output, capability, sigma = data
    theta = np.asarray(theta, float)
    use_risk = len(theta) == WIDTH
    queue = [[], [], []]
    available = np.zeros(3)
    response = np.empty(len(arrivals))
    routes = []
    for i, now in enumerate(arrivals):
        waits, risk = np.zeros(3), np.zeros(3)
        for j in range(3):
            queue[j] = [job for job in queue[j] if job[1] > now]
            for start, _, est, sig in queue[j]:
                waits[j] += max(0., est - max(0., now - start))
                risk[j] += sig * sig
        if use_risk:
            x = features(estimate[i], waits, long_output[i], tail_target,
                         capability, sigma[i], np.sqrt(risk))
        else:
            x = cap_features(estimate[i], waits, long_output[i], tail_target, capability)
        worker = int(np.argmin(x @ theta))
        start = max(now, available[worker])
        finish = start + actual[i, worker]
        available[worker] = finish
        queue[worker].append((start, finish, estimate[i, worker], sigma[i, worker]))
        response[i] = finish - now
        routes.append(worker)
    result = _summary(response)
    if capture:
        result["routes"] = [routes.count(j) for j in range(3)]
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


def es_fit(traces, references, rng, width=WIDTH, population=16, generations=40,
           elite=4):
    """Bounded (mu, lambda) evolution strategy with the same loss and constraints."""
    target = float(np.median([replay(d, CAP_BASE)["p95_s"] for d in traces]))
    base = BASE[:width].copy()
    starts = [base,
              np.r_[(.5, 1., 0., 0., 0., 0., 0., 0., .1, 0., 0., 0.), 0., 0., 0., 0.][:width],
              np.r_[(1., .7, 0., 0., 0., 0., 0., 0., .1, 0., 0., 0.), 0., 0., 0., 0.][:width]]
    starts = [project(s) for s in starts]
    scored = [(objective(s, traces, references, target), s) for s in starts]
    best_loss, best = min(scored, key=lambda row: row[0])
    mean, step = best.copy(), SCALE[:width] * .5
    evaluations = len(starts)
    for _ in range(generations):
        pool = [project(mean + rng.normal(size=width) * step) for _ in range(population)]
        losses = [objective(c, traces, references, target) for c in pool]
        evaluations += population
        order = np.argsort(losses)
        if losses[order[0]] < best_loss:
            best_loss, best = float(losses[order[0]]), pool[order[0]].copy()
        mean = project(np.mean([pool[k] for k in order[:elite]], axis=0))
        step = step * .93
    return {"weights": best.tolist(), "target_s": target, "train_loss": best_loss,
            "parameter_count": width, "evaluations": evaluations,
            "monotone_backlog": True, "capability_features": True,
            "risk_features": width == WIDTH}
