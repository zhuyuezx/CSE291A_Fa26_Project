"""Output-length prediction from the serving model's prompt embedding.

The embedding is the last-token hidden state of the same Qwen3.5-2B GGUF (llama-server with
--embeddings --pooling last) for the chat-templated prompt. A ridge model on that embedding plus
class, cap and prompt length predicts log(1 + output tokens); ros.prep.length_fit trains it.
"""

from bisect import bisect_right
import json
import math

import numpy as np
import requests


def prompt_text(item):
    return "\n".join(m.get("content", "") if isinstance(m.get("content"), str)
                     else json.dumps(m.get("content")) for m in item["messages"])


class LinearLengthPredictor:
    """Applies the exported standardized ridge (data/length-predictor/predictor.json)."""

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
