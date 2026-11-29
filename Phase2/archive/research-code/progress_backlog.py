"""Progress-aware backlog estimate for the running job (train-only screen).

A live router sees how many output tokens the running job has streamed. For
the running job on each worker this estimator uses

- prefill not finished: remaining prefill + E[L] * per-token decode time;
- decoding with d tokens streamed: E[L - d | L > d] * observed per-token time,
  capped by (max_tokens - d), where L follows the training-fold empirical
  output-length distribution of the request's class.

Queued (not started) jobs keep their point estimates. Only information a live
router can observe is used; true lengths enter only the simulated outcomes.
"""

from bisect import bisect_right
from statistics import median

import numpy as np

import tail_capability_policy as cap
from tail_externality_critic import _summary

WORKERS = ("C1", "C2", "C3")


class ConditionalLength:
    """E[L - d | L > d] from a training-only empirical distribution per class."""

    def __init__(self, ids, metadata, samples):
        groups = {}
        for key in ids:
            groups.setdefault(metadata[key]["cls"], []).append(
                median(samples[key][w]["output_tokens"] for w in WORKERS))
        self.sorted = {k: np.sort(np.asarray(v, float)) for k, v in groups.items()}
        self.suffix = {k: np.cumsum(v[::-1])[::-1] for k, v in self.sorted.items()}

    def remaining(self, kind, decoded, cap_tokens):
        values = self.sorted.get(kind)
        limit = max(1., cap_tokens - decoded)
        if values is None or len(values) == 0:
            return limit / 2
        k = bisect_right(values, decoded)
        if k >= len(values):
            return min(limit, max(1., .1 * limit))       # beyond all training lengths
        tail_sum, count = self.suffix[kind][k], len(values) - k
        return float(min(limit, tail_sum / count - decoded))


def job_arrays(trace, metadata, samples, hardware):
    """True per-worker prefill, per-token decode, normalized output length."""
    n = len(trace)
    prefill, per_token, length = np.empty((n, 3)), np.empty((n, 3)), np.empty(n)
    for i, request in enumerate(trace):
        rows = samples[request.workload]
        L = median(rows[w]["output_tokens"] for w in WORKERS)
        length[i] = L
        for j, w in enumerate(WORKERS):
            prefill[i, j] = rows[w]["prefill_ms"] / 1000 + hardware[w]["health_rtt_s"]
            per_token[i, j] = rows[w]["decode_ms"] / max(1, rows[w]["output_tokens"]) / 1000
    return prefill, per_token, length


def progress_replay(data, theta, target, extra, mode="progress", capture=False):
    """``mode``: 'plain' (frozen estimator), 'progress' (this estimator) or
    'oracle-running' (true remainder of the running job; diagnostic)."""
    arrivals, estimate, actual, long_output, caps = data
    prefill, per_token, length, kinds, caps_tokens, model, hardware_tok, pred_len = extra
    queue = [[], [], []]                  # (start, finish, est, i)
    available = np.zeros(3)
    response = np.empty(len(arrivals))
    for i, now in enumerate(arrivals):
        waits = np.zeros(3)
        for j in range(3):
            queue[j] = [x for x in queue[j] if x[1] > now]
            for s, f, e, k in queue[j]:
                if s > now:
                    waits[j] += e
                elif mode == "plain":
                    waits[j] += max(0., e - (now - s))
                elif mode == "oracle-running":
                    waits[j] += f - now
                else:
                    elapsed = now - s
                    if elapsed < prefill[k, j]:
                        waits[j] += (prefill[k, j] - elapsed) + pred_len[k] * hardware_tok[j]
                    else:
                        decoded = min(length[k], (elapsed - prefill[k, j]) / per_token[k, j])
                        observed = per_token[k, j] if decoded >= 1 else hardware_tok[j]
                        waits[j] += model.remaining(kinds[k], decoded, caps_tokens[k]) * observed
        j = int(np.argmin(cap.features(estimate[i], waits, long_output[i], target, caps) @ theta))
        start = max(now, available[j])
        available[j] = start + actual[i, j]
        queue[j].append((start, available[j], estimate[i, j], i))
        response[i] = available[j] - now
    return _summary(response)
