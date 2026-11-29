"""Live bounded-commitment router (late binding) for the direct tail score.

New requests enter a central pending list. Whenever a request arrives, a job
completes, or an estimated backlog falls to ``tau``, the router scans pending
requests in arrival order and commits the first one whose best-scoring
eligible worker is idle (empty router queue), or, when ``tau > 0``, has
estimated committed backlog <= ``tau``. Committed jobs
never migrate; each worker still runs one router request at a time.

This module only adds a subclass, so the frozen routers are unchanged.
``admission_wait_s`` is the time a request spent pending minus the scoring
time of the scan that committed it, so the benchmark's ``router_decision_s``
isolates routing computation, as it does for FIFO.
"""

from dataclasses import dataclass
import math
import time

from dispatch_tail_shape import TailShapeRouter
from router import Job


# Periodic re-check bounds the effect of a missed crossing estimate.
MAX_SLEEP_S = 1.


@dataclass(eq=False)
class Ticket:
    workload: str
    request_id: object
    created: float
    assignment: tuple | None = None
    decision_s: float = 0.


class LateBindingRouter(TailShapeRouter):
    def __init__(self, profile, metadata, model, tau, demands=None,
                 hardware=None, policy_name=None, mode="wait"):
        if not (isinstance(tau, (int, float)) and tau >= 0 and math.isfinite(tau)):
            raise ValueError("tau must be a finite nonnegative number of seconds")
        if mode not in ("wait", "conserve"):
            raise ValueError("mode must be 'wait' or 'conserve'")
        self.mode = mode
        super().__init__(profile, metadata, model, None, demands, hardware,
                         policy_name)
        self.tau = float(tau)
        self.waiting = []

    def _backlogs(self, now, names):
        backlog = {}
        for name in names:
            queue = self.queues[name]
            remaining = sum(job.service_s for job in queue)
            if queue and queue[0].started is not None:
                remaining -= min(queue[0].service_s, now - queue[0].started)
            backlog[name] = max(0., remaining)
        return backlog

    def _match(self):
        """Commit pending tickets in arrival order; caller holds the lock."""
        progressed = True
        while progressed and self.waiting:
            progressed = False
            for index, ticket in enumerate(self.waiting):
                began = time.perf_counter()
                now = time.monotonic()
                available = self.eligible(ticket.request_id)
                service = self.estimate_service(ticket.workload, available)
                name, scores, context = self.choose(ticket.workload, now, service)
                # Observable idleness, not a forecast, defines tau = 0.
                ready = {n for n in scores
                         if not self.queues[n] or
                         (self.tau > 0 and scores[n] - service[n] <= self.tau + 1e-9)}
                model_scores = context.state["model_scores"]
                if self.mode == "conserve" and ready:
                    name = min(ready, key=model_scores.get)
                decision = time.perf_counter() - began
                if name not in ready:
                    continue
                if self.audit is not None:
                    self.audit.append({
                        "request_id": ticket.request_id, "workload": ticket.workload,
                        "endpoint": name, "scores_s": scores,
                        "model_scores": model_scores,
                        "model_version": context.version, "tau_s": self.tau,
                        "mode": self.mode,
                        "pending_before_commit": len(self.waiting),
                        "queues": {key: {"workloads": [job.workload for job in queue],
                                         "elapsed_s": (now - queue[0].started
                                                       if queue and queue[0].started is not None
                                                       else None)}
                                   for key, queue in self.queues.items()},
                    })
                waited = time.perf_counter() - ticket.created - decision
                job = Job(service[name], ticket.workload,
                          admission_wait_s=max(0., waited), context=context)
                self.queues[name].append(job)
                self.enqueued(name, job)
                ticket.assignment = (name, job, scores[name])
                ticket.decision_s = decision
                self.waiting.pop(index)
                self.changed.notify_all()
                progressed = True
                break

    def _sleep_bound(self):
        now = time.monotonic()
        backlog = self._backlogs(now, self.endpoints)
        crossings = [value - self.tau for value in backlog.values() if value > self.tau]
        return min([MAX_SLEEP_S, *crossings]) if crossings else MAX_SLEEP_S

    def reserve(self, workload, request_id=None):
        with self.changed:
            ticket = Ticket(workload, request_id, time.perf_counter())
            self.waiting.append(ticket)
            while ticket.assignment is None:
                self._match()
                if ticket.assignment is None:
                    self.changed.wait(self._sleep_bound())
            return ticket.assignment

    def finished(self, name, job, completed_at):
        super().finished(name, job, completed_at)
        # finish() notifies all waiters after this hook; a woken waiter rematches.
