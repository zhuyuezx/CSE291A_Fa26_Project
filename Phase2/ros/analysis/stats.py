"""Paired block-bootstrap comparison of two policies on the same trace."""

import numpy as np


def p95(values):
    """Match workload_baselines.distribution's nearest-rank p95."""
    return float(np.quantile(values, .95, method="inverted_cdf"))


def compare(reference, candidate, seed=291, replicates=4000):
    if not reference or len(reference) != len(candidate):
        raise ValueError("Paired traces must be nonempty and have equal length")
    if any(not row.get("ok") or row.get("turnaround_s") is None
           for row in (*reference, *candidate)):
        raise ValueError("Paired p95 sensitivity requires successful timed requests")
    if any((a["request_id"], a["workload"], a["arrival_s"]) !=
           (b["request_id"], b["workload"], b["arrival_s"])
           for a, b in zip(reference, candidate)):
        raise ValueError("Runs do not have the same ID, workload, and arrival")
    ref = np.asarray([row["turnaround_s"] for row in reference])
    new = np.asarray([row["turnaround_s"] for row in candidate])
    rng = np.random.default_rng(seed)
    result = {"observed_p95_difference_s": p95(new) - p95(ref),
              "candidate_minus_reference": True,
              "p95_definition": "nearest-rank, matching workload_baselines.distribution",
              "request_id_range": [reference[0]["request_id"],
                                   reference[-1]["request_id"]],
              "replicates": replicates,
              "blocks": {}}
    for block_size in (25, 50, 100):
        samples = []
        count = int(np.ceil(len(ref) / block_size))
        for _ in range(replicates):
            starts = rng.integers(0, len(ref), size=count)
            indices = np.concatenate([(start + np.arange(block_size)) % len(ref)
                                      for start in starts])[:len(ref)]
            samples.append(p95(new[indices]) - p95(ref[indices]))
        low, high = np.quantile(samples, [.025, .975])
        result["blocks"][str(block_size)] = {
            "descriptive_95_interval_s": [float(low), float(high)],
            "fraction_candidate_lower": float(np.mean(np.asarray(samples) < 0)),
        }
    return result
