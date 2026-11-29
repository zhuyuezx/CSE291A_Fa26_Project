"""RO-G: choose the device by guarded rollout over sampled futures.

For each new request, devices whose ECT completion time is within (1 + beta) of the best are
candidates. For each candidate, K sampled futures of H later requests (exponential gaps at the
plan's rate, sizes drawn from the RO pool) are routed by ECT, and the candidate with the lowest
mean sum of squared completion times wins. With one candidate this is ECT.
"""

import numpy as np

from ros.routers.base import RouteContext
from ros.routers.baselines import ECT_MODEL, EmbedProgressRouter


class ROGRouter(EmbedProgressRouter):
    def __init__(self, profile, metadata, hardware, predictor, remainder, embedder, policy_name,
                 pool, rate, seed, K=16, H=20, beta=None):
        super().__init__(profile, metadata, ECT_MODEL, hardware, predictor, remainder, embedder,
                         policy_name, use_progress=False)
        rows = pool["rows"]
        self.pool_rows = rows
        weights = np.asarray([r["weight"] for r in rows], float)
        self.pool_p = weights / weights.sum()
        self.rate, self.seed, self.K, self.H = float(rate), int(seed), int(K), int(H)
        self.beta = beta            # guard; None = every device is a candidate
        self.decisions = 0
        self._pool_service = {}

    def reserve(self, workload, request_id=None):
        self.predicted_length(workload)          # embedding outside the router lock
        return super().reserve(workload, request_id)

    def pool_service(self, name):
        if name not in self._pool_service:
            hw = self.hardware[name]
            self._pool_service[name] = np.asarray(
                [r["prompt_tokens"] / hw["prefill_tps"] + r["predicted_length"] / hw["decode_tps"] + hw["health_rtt_s"]
                 for r in self.pool_rows])
        return self._pool_service[name]

    def rollout_costs(self, names, cands, waits, service, decision):
        """Mean over K sampled futures of the summed squared completion times, per candidate."""
        rng = np.random.default_rng([self.seed, decision])
        K, H = self.K, self.H
        offsets = np.cumsum(rng.exponential(1. / self.rate, (K, H)), axis=1)
        idx = rng.choice(len(self.pool_rows), (K, H), p=self.pool_p)
        sizes = np.stack([self.pool_service(n)[idx] for n in names], axis=2)      # K, H, devices
        wait = np.asarray([waits[n] for n in names])
        rows = np.arange(K)
        costs = {}
        for name in cands:
            d0 = names.index(name)
            B = np.tile(wait, (K, 1))           # time each device becomes free, per future
            B[:, d0] += service[name]
            cost = B[:, d0] ** 2
            for h in range(H):
                t = offsets[:, h]
                comp = np.maximum(B - t[:, None], 0.) + sizes[:, h, :]
                j = comp.argmin(axis=1)         # each future request goes to its ECT device
                c = comp[rows, j]
                B[rows, j] = t + c
                cost = cost + c ** 2
            costs[name] = float(cost.mean())
        return costs

    def choose(self, workload, now, service):
        names = list(service)
        waits = {}
        for name in names:
            total = 0.
            for position, job in enumerate(self.queues[name]):
                total += (self.running_remainder(name, job, now)
                          if position == 0 and job.started is not None else job.service_s)
            waits[name] = max(0., total)
        completion = {n: waits[n] + service[n] for n in names}
        best = min(completion.values())
        cands = names if self.beta is None else [n for n in names if completion[n] <= (1. + self.beta) * best]
        decision = self.decisions
        self.decisions += 1
        if len(cands) == 1:
            return cands[0], completion, RouteContext((), now, 0, {"model_scores": {cands[0]: 0.}, "waits": waits})
        costs = self.rollout_costs(names, cands, waits, service, decision)
        worker = min(costs, key=costs.get)
        return worker, completion, RouteContext((), now, 0, {"model_scores": costs, "waits": waits})
