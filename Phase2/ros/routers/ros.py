"""RO-S: RO-G's device choice plus a queue position for the new request.

A device's queue is [running head, waiting requests...]. The new request may be inserted before
at most m waiting requests, never before the head. The position minimizes

    (own completion)^q + sum over overtaken requests of [(response + s_new)^q - response^q],

where response = time already waited + estimated completion, so a request that has waited long
is expensive to overtake. A device's score is its rollout cost plus the change in summed squared
completion that the insertion causes.
"""

import time

import numpy as np

from ros.routers.base import Job, RouteContext
from ros.routers.rog import ROGRouter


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
    for pos in range(len(ests), lowest - 1, -1):       # from the end: the overtaken set grows by one
        if pos < len(ests):
            tail_q += (resp[pos] + s_new) ** q - resp[pos] ** q
            tail_sq += (resp[pos] + s_new) ** 2 - resp[pos] ** 2
        cost = (run + base[pos] + s_new) ** q + tail_q
        if best_cost is None or cost < best_cost - 1e-9:
            best_cost, best_pos, best_sq = cost, pos, (run + base[pos] + s_new) ** 2 + tail_sq
    return best_pos, best_sq - (run + base[-1] + s_new) ** 2


class ROSRouter(ROGRouter):
    def __init__(self, *args, q=4., m=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.q, self.m = float(q), m
        self.arrived = {}           # id(job) -> time the job reached the router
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
        """(head remainder, waiting service estimates, waiting ages) of one device's queue."""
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
            costs = self.rollout_costs(names, cands, waits, service, decision)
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


class TrueLengthROSRouter(ROSRouter):
    """Diagnostic upper bound: RO-S with each request's measured output length on each device
    (true_lengths[workload][device]) in place of the prediction. The embedding call still runs, so
    decision time stays comparable; sampled futures keep their predicted sizes."""

    def __init__(self, *args, true_lengths, **kwargs):
        super().__init__(*args, **kwargs)
        self.true_lengths = true_lengths

    def estimate_service(self, workload, available):
        self.predicted_length(workload)
        item, true = self.metadata[workload], self.true_lengths[workload]
        return {name: (item["prompt_tokens"] / self.hardware[name]["prefill_tps"] +
                       true[name] / self.hardware[name]["decode_tps"] + self.hardware[name]["health_rtt_s"])
                for name in available}
