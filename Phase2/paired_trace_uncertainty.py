"""Descriptive paired block-bootstrap sensitivity for a completed trace.

This resamples contiguous request-index blocks. It estimates variation across
the observed trace, not run-to-run EC2 noise or a confidence interval for a
policy's causal effect: queue interactions are not replayed in resamples.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def p95(values):
    """Match workload_baselines.distribution's nearest-rank p95."""
    return float(np.quantile(values, .95, method="inverted_cdf"))


def load(path, start_index, count):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = sorted(data["requests"], key=lambda row: row["request_id"])
    rows = rows[start_index:start_index + count]
    if (len(rows) != count or
            [row["request_id"] for row in rows] !=
            list(range(start_index, start_index + count)) or
            any(not row["ok"] for row in rows)):
        raise ValueError(f"Expected {count} successful requests from {start_index}: {path}")
    return rows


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--prefix-count", type=int, default=1000)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.prefix_count < 100 or args.start_index < 0:
        parser.error("count must be at least 100 and start-index nonnegative")
    result = compare(load(args.reference, args.start_index, args.prefix_count),
                     load(args.candidate, args.start_index, args.prefix_count))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
