"""Live router for candidate EP: embedding length prediction + progress backlog.

Service estimates for new and queued requests use the output length predicted
from the serving model's own prompt embedding (fetched once per request from a
GPU-hosted embedding endpoint and cached). The running job's remainder uses
streamed progress: during prefill, remaining prefill plus the predicted
length; during decode with d tokens streamed, E[L - d | L > d] from the
training class distribution (capped by max_tokens - d) at the device's decode
rate. Scoring is the frozen 14-coefficient capability score; with ECT weights
and capability off, the same class is the information-matched ECT baseline.
"""

from bisect import bisect_right
import json
import math
import time

import numpy as np
import requests

from dispatch_tail_shape import TailShapeRouter
from queue_aware_prior import RouteContext
from tail_shape_policy import choose_fast


def prompt_text(item):
    return "\n".join(m.get("content", "") if isinstance(m.get("content"), str)
                     else json.dumps(m.get("content")) for m in item["messages"])


class LinearLengthPredictor:
    """Applies the exported standardized ridge (length_predictor_final.py)."""

    def __init__(self, model):
        self.classes = model["classes"]
        self.mean = np.asarray(model["mean"])
        self.scale = np.asarray(model["scale"])
        self.coef = np.asarray(model["coef"])
        self.intercept = float(model["intercept"])

    def features(self, embedding, item):
        text = f"class {item['cls']} | cap {item['max_tokens']} | {prompt_text(item)}"
        base = [item["cls"] == c for c in self.classes] + [math.log1p(item["max_tokens"]),
                                                            math.log1p(len(text.split()))]
        return np.asarray(list(embedding) + base, dtype=float)

    def predict(self, embedding, item):
        x = (self.features(embedding, item) - self.mean) / self.scale
        log1p_len = float(x @ self.coef + self.intercept)
        return min(item["max_tokens"], max(1., math.expm1(log1p_len)))


class ClassRemainder:
    """E[L - d | L > d] per class from training labels (sorted lengths)."""

    def __init__(self, lengths_by_class):
        self.sorted = {k: np.sort(np.asarray(v, float)) for k, v in lengths_by_class.items()}
        self.suffix = {k: np.cumsum(v[::-1])[::-1] for k, v in self.sorted.items()}

    def remaining(self, kind, decoded, cap):
        limit = max(1., cap - decoded)
        values = self.sorted.get(kind)
        if values is None or not len(values):
            return limit / 2
        k = bisect_right(values, decoded)
        if k >= len(values):
            return min(limit, max(1., .1 * limit))
        return float(min(limit, self.suffix[kind][k] / (len(values) - k) - decoded))


class HttpEmbedder:
    def __init__(self, template_url, embed_url, timeout=60):
        self.template_url, self.embed_url, self.timeout = template_url, embed_url, timeout

    def __call__(self, messages):
        rendered = requests.post(self.template_url.rstrip("/") + "/apply-template", timeout=self.timeout,
                                 json={"messages": messages,
                                       "chat_template_kwargs": {"enable_thinking": False},
                                       "add_generation_prompt": True}).json()["prompt"]
        data = requests.post(self.embed_url.rstrip("/") + "/embedding", timeout=self.timeout,
                             json={"content": rendered}).json()
        emb = data[0]["embedding"] if isinstance(data, list) else data["embedding"]
        return emb[0] if isinstance(emb[0], list) else emb


class EmbedProgressRouter(TailShapeRouter):
    track_progress = True

    def __init__(self, profile, metadata, model, hardware, predictor, remainder, embedder,
                 policy_name, use_progress=True):
        super().__init__(profile, metadata, model, None, None, hardware, policy_name)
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
