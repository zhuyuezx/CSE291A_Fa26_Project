"""Direct tail policy with device-capability opportunity features.

Two extra features price consuming a fast decoder for a short request or a
fast prefill worker for a long generation. They depend on hardware rates,
not endpoint identities, and are recomputed when the fleet changes.
"""

import numpy as np

from tail_externality_critic import _summary, _visible
from tail_shape_policy import BASE as BASE_SHAPE, features as shape_features


BASE = np.r_[BASE_SHAPE, 0., 0.]
WIDTH = len(BASE)


def capabilities(hardware, workers=("C1", "C2", "C3")):
    prefill = max(hardware[w]["prefill_tps"] for w in workers)
    decode = max(hardware[w]["decode_tps"] for w in workers)
    return np.asarray([[hardware[w]["prefill_tps"] / prefill,
                        hardware[w]["decode_tps"] / decode] for w in workers])


def features(service, waits, long_output, tail_target, capability):
    return np.column_stack((
        shape_features(service, waits, long_output, tail_target),
        (not long_output) * capability[:, 1],
        long_output * capability[:, 0],
    ))


def replay(data, theta, tail_target=50., capture=False):
    arrivals, estimate, actual, long_output, capability = data
    queue = [[], [], []]
    available = np.zeros(3)
    response = np.empty(len(arrivals))
    routes = []
    for i, now in enumerate(arrivals):
        waits = _visible(queue, now)
        scores = features(estimate[i], waits, long_output[i],
                          tail_target, capability) @ theta
        worker = int(np.argmin(scores))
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
        result["response_sequence_s"] = response.tolist()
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


def fit(traces, references, rng, candidates=120, stable=True):
    target = float(np.median([replay(data, BASE)["p95_s"] for data in traces]))
    seeds = [BASE.copy(),
             np.r_[(.5, 1., 0., 0., 0., 0., 0., 0., .1, 0., 0., 0.), 0., 0.],
             np.r_[(1., .7, 0., 0., 0., 0., 0., 0., .1, 0., 0., 0.), 0., 0.]]
    for seed in seeds:
        seed[8] = .1
    scored = [(objective(theta, traces, references, target), theta.copy())
              for theta in seeds]
    best_loss, best = min(scored, key=lambda row: row[0])
    history = [{"candidate": i, "loss": value} for i, (value, _) in enumerate(scored)]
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
        # A nonnegative price represents reserving specialized capacity.
        proposal[12:] = np.clip(proposal[12:], 0., 10.)
        loss = objective(proposal, traces, references, target)
        if loss < best_loss:
            best_loss, best = loss, proposal
            history.append({"candidate": index + len(seeds), "loss": loss})
    return {"weights": best.tolist(), "target_s": target,
            "train_loss": best_loss, "history": history,
            "parameter_count": WIDTH, "monotone_backlog": True,
            "capability_features": True}
