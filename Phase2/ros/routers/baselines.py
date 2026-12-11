"""Baseline routers.

- GoodServeDispatch: among devices predicted to finish within the SLO, the slowest-decoding one.
- TailShapeRouter ("tail-capability-prior"): a 14-weight linear score fitted offline on the CPU fleet.
- EmbedProgressRouter: the same score with embedding-predicted output lengths and streamed progress
  ("ep-capability"); with ECT_MODEL weights it is ECT on the embedding lengths ("ep-ect").
Plain ECT, FIFO and round robin live in routers.base.Router.
"""

import time

from ros.common import DEADLINE
from ros.routers.base import RouteContext, Router


ECT_MODEL = {"weights": [1., 1.] + [0.] * 10, "target_s": 50., "capability_features": False}  # score = service + wait


def choose_fast(service, waits, long_output, weights, tail_target):
    """Linear score per device from service time s and queue wait q (lower is better)."""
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


class TailShapeRouter(Router):
    def __init__(self, profile, metadata, model, hardware=None, policy_name="tail-capability-prior"):
        super().__init__(profile, policy_name)
        self.metadata = metadata
        self.weights = tuple(model["weights"])
        self.capability = bool(model.get("capability_features", False))
        self.tail_target = float(model["target_s"])
        self.hardware = hardware

    def choose(self, workload, now, service):
        waits = {}
        for name in service:
            queue = self.queues[name]
            remaining = sum(job.service_s for job in queue)
            if queue and queue[0].started is not None:
                remaining -= min(queue[0].service_s, now - queue[0].started)
            waits[name] = max(0., remaining)
        long_output = self.metadata[workload]["max_tokens"] >= 512
        worker, scores = choose_fast(service, waits, long_output,
                                     self.weights[:12], self.tail_target)
        if self.capability:
            max_prefill = max(self.hardware[name]["prefill_tps"] for name in service)
            max_decode = max(self.hardware[name]["decode_tps"] for name in service)
            for name in service:
                scores[name] += (
                    self.weights[12] * (not long_output) *
                    self.hardware[name]["decode_tps"] / max_decode +
                    self.weights[13] * long_output *
                    self.hardware[name]["prefill_tps"] / max_prefill)
            worker = min(scores, key=scores.get)
        completion = {name: waits[name] + service[name] for name in service}
        return worker, completion, RouteContext((), now, 0, {"model_scores": scores})


class GoodServeDispatch(Router):
    def __init__(self, profile, hardware):
        super().__init__(profile, "ect")
        self.hardware = hardware

    def choose(self, workload, now, service):
        fallback, predictions, _ = super().choose(workload, now, service)
        eligible = [w for w in service if predictions[w] <= DEADLINE]
        if not eligible:
            selected = fallback          # nobody meets the SLO: ECT
        else:
            selected = min(eligible, key=lambda w: (self.hardware[w]["decode_tps"], predictions[w]))
        return selected, predictions, None


class EmbedProgressRouter(TailShapeRouter):
    """Service times from the embedding length predictor; the running job's remainder from progress."""
    track_progress = True

    def __init__(self, profile, metadata, model, hardware, predictor, remainder, embedder,
                 policy_name, use_progress=True):
        super().__init__(profile, metadata, model, hardware, policy_name)
        self.predictor, self.remainder, self.embedder = predictor, remainder, embedder
        self.use_progress = use_progress
        self.predicted = {}
        self.embed_seconds = []

    def predicted_length(self, workload):
        if workload not in self.predicted:
            started = time.perf_counter()
            item = self.metadata[workload]
            self.predicted[workload] = self.predictor.predict(self.embedder(item["messages"]), item)
            self.embed_seconds.append(time.perf_counter() - started)
        return self.predicted[workload]

    def estimate_service(self, workload, available):
        item = self.metadata[workload]
        length = self.predicted_length(workload)
        return {name: (item["prompt_tokens"] / self.hardware[name]["prefill_tps"] +
                       length / self.hardware[name]["decode_tps"] + self.hardware[name]["health_rtt_s"])
                for name in available}

    def running_remainder(self, name, job, now):
        """Remaining time of the running job: elapsed-time estimate, or from streamed progress."""
        if not self.use_progress:
            return max(0., job.service_s - (now - job.started))
        item = self.metadata[job.workload]
        hw = self.hardware[name]
        processed, total, decoded = job.progress
        if decoded <= 0:
            left = max(0, (total or item["prompt_tokens"]) - processed)
            return left / hw["prefill_tps"] + self.predicted_length(job.workload) / hw["decode_tps"]
        return self.remainder.remaining(item["cls"], decoded, item["max_tokens"]) / hw["decode_tps"]

    def choose(self, workload, now, service):
        waits = {}
        for name in service:
            queue = self.queues[name]
            total = 0.
            for position, job in enumerate(queue):
                if position == 0 and job.started is not None:
                    total += self.running_remainder(name, job, now)
                else:
                    total += job.service_s
            waits[name] = max(0., total)
        long_output = self.metadata[workload]["max_tokens"] >= 512
        worker, scores = choose_fast(service, waits, long_output, self.weights[:12], self.tail_target)
        if self.capability:
            max_prefill = max(self.hardware[n]["prefill_tps"] for n in service)
            max_decode = max(self.hardware[n]["decode_tps"] for n in service)
            for n in service:
                scores[n] += (self.weights[12] * (not long_output) * self.hardware[n]["decode_tps"] / max_decode +
                              self.weights[13] * long_output * self.hardware[n]["prefill_tps"] / max_prefill)
            worker = min(scores, key=scores.get)
        completion = {n: waits[n] + service[n] for n in service}
        return worker, completion, RouteContext((), now, 0, {"model_scores": scores, "waits": waits})


class PrefetchEmbedProgressRouter(EmbedProgressRouter):
    """Same decisions as EmbedProgressRouter; the embedding HTTP call runs before
    the router lock is taken, so one request's embedding never blocks other
    requests' routing or completion bookkeeping. The call still lies inside
    reserve(), so it is counted in that request's router_decision_s."""

    def reserve(self, workload, request_id=None):
        self.predicted_length(workload)          # cached; outside self.changed
        return super().reserve(workload, request_id)
