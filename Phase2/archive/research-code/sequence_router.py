"""Live RO-S router (ROX_GATE.md, third round): RO-G device choice + router-side insertion.

The device is chosen by the frozen RO-G rollout (beta guard, K=16, H=20,
squared cost). Inside the chosen device's waiting list the request goes to
the position minimizing

    c_new^q + sum over overtaken requests of [(r_j + s_new)^q - r_j^q],

where r_j = (time since request j reached the router) + (its estimated
completion from now). At most m queued requests may be overtaken, and the
running (or about-to-start) head of a queue is never overtaken. The device
choice adds the squared-cost change of the chosen position to the rollout
cost, exactly as rox2_dev.py does. Frozen: q = 4, m = 1.
"""

import time

import numpy as np

from queue_aware_prior import RouteContext
from rollout_router import RolloutRouter
from router import Job


def insertion(run, ests, ages, s_new, q=4., m=1):
    """Return (position among waiting jobs, squared-cost delta vs appending).

    run  : estimated remainder of the head job (0 if the queue is empty)
    ests : estimated services of the waiting jobs behind the head, in order
    ages : time each waiting job has spent since reaching the router
    """
    base = np.cumsum([0.] + list(ests))
    resp = [ages[j] + run + base[j + 1] for j in range(len(ests))]
    best_cost, best_pos, best_sq = None, len(ests), None
    tail_q = tail_sq = 0.
    lowest = 0 if m is None else max(0, len(ests) - m)
    for pos in range(len(ests), lowest - 1, -1):
        if pos < len(ests):
            tail_q += (resp[pos] + s_new) ** q - resp[pos] ** q
            tail_sq += (resp[pos] + s_new) ** 2 - resp[pos] ** 2
        cost = (run + base[pos] + s_new) ** q + tail_q
        if best_cost is None or cost < best_cost - 1e-9:
            best_cost, best_pos, best_sq = cost, pos, (run + base[pos] + s_new) ** 2 + tail_sq
    return best_pos, best_sq - (run + base[-1] + s_new) ** 2


class SequenceRolloutRouter(RolloutRouter):
    def __init__(self, *args, q=4., m=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.q, self.m = float(q), m
        self.arrived = {}
        self.inserted = 0

    def reserve(self, workload, request_id=None):
        self.predicted_length(workload)          # embedding outside the router lock
        with self.changed:
            available = self.eligible(request_id)
            now = time.monotonic()
            service = self.estimate_service(workload, available)
            name, scores, context, index = self.choose_seq(workload, now, service)
            job = Job(service[name], workload, context=context)
            queue = self.queues[name]
            if index >= len(queue):
                queue.append(job)
            else:
                queue.insert(index, job)
                self.inserted += 1
            self.arrived[id(job)] = now
            self.enqueued(name, job)
            return name, job, scores[name]

    def finished(self, name, job, completed_at):
        self.arrived.pop(id(job), None)
        super().finished(name, job, completed_at)

    def queue_state(self, name, now):
        queue = list(self.queues[name])
        if not queue:
            return 0., [], []
        head = queue[0]
        run = self.running_remainder(name, head, now) if head.started is not None else head.service_s
        waiting = queue[1:]
        return (max(0., run), [j.service_s for j in waiting],
                [now - self.arrived.get(id(j), now) for j in waiting])

    def choose_seq(self, workload, now, service):
        names = list(service)
        waits, states = {}, {}
        for name in names:
            run, ests, ages = self.queue_state(name, now)
            states[name] = (run, ests, ages)
            waits[name] = run + sum(ests)
        completion = {n: waits[n] + service[n] for n in names}
        best = min(completion.values())
        cands = [n for n in names if completion[n] <= (1. + self.beta) * best]
        decision = self.decisions
        self.decisions += 1
        if len(cands) == 1:
            costs = {cands[0]: 0.}
        else:
            rng = np.random.default_rng([self.seed, decision])
            K, H = self.K, self.H
            offsets = np.cumsum(rng.exponential(1. / self.rate, (K, H)), axis=1)
            idx = rng.choice(len(self.pool_rows), (K, H), p=self.pool_p)
            sizes = np.stack([self.pool_service(n)[idx] for n in names], axis=2)
            wait = np.asarray([waits[n] for n in names])
            rows = np.arange(K)
            costs = {}
            for name in cands:
                d0 = names.index(name)
                B = np.tile(wait, (K, 1))
                B[:, d0] += service[name]
                cost = B[:, d0] ** 2
                for h in range(H):
                    t = offsets[:, h]
                    comp = np.maximum(B - t[:, None], 0.) + sizes[:, h, :]
                    j = comp.argmin(axis=1)
                    c = comp[rows, j]
                    B[rows, j] = t + c
                    cost = cost + c ** 2
                costs[name] = float(cost.mean())
        positions = {}
        for name in cands:
            run, ests, ages = states[name]
            positions[name], delta = insertion(run, ests, ages, service[name], self.q, self.m)
            costs[name] += delta
        worker = min(costs, key=costs.get)
        head = 1 if self.queues[worker] else 0               # never overtake the head
        index = head + positions[worker]
        return worker, completion, RouteContext((), now, 0, {"model_scores": costs, "waits": waits,
                                                            "insert_index": index}), index
