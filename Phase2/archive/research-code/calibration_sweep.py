"""Check whether sparse calibration changes routing in a replay."""

import argparse
from itertools import permutations
import json
from pathlib import Path
import random
from statistics import median

from pilot import WORKLOADS, arrivals
from simulate import Request, run


def sweep(profile, rates, seeds, count):
    # Rotate the three laptop repetitions through sparse, extra calibration,
    # and evaluation roles. Each order is shared by both comparable policies.
    if any(len(rows) != 3 or any(not row["ok"] for row in rows)
           for endpoint in profile.values() for rows in endpoint["samples"].values()):
        raise ValueError("this laptop sweep expects exactly three successful repeats per cell")
    for order in permutations(range(3)):
        arranged = {
            name: {"samples": {kind: [rows[i] for i in order]
                               for kind, rows in endpoint["samples"].items()}}
            for name, endpoint in profile.items()
        }
        for rate in rates:
            for pattern in ("poisson", "bursty"):
                for seed in range(seeds):
                    times = arrivals(count, rate, pattern, 3, random.Random(seed))
                    mix = random.Random(seed)
                    trace = [Request(when, mix.choice(WORKLOADS)) for when in times]
                    result = run(arranged, trace, seed, deadline_s=10)
                    sparse, dense = (result[k] for k in ("sparse-ect", "dense-ect"))
                    yield {
                        "sample_order": order,
                        "offered_rps": rate,
                        "pattern": pattern,
                        "seed": seed,
                        "different_routes": sum(a["endpoint"] != b["endpoint"]
                                                for a, b in zip(sparse["requests"], dense["requests"])),
                        "sparse_minus_dense_p95_s": (sparse["summary"]["p95_e2e_s"]
                                                     - dense["summary"]["p95_e2e_s"]),
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rates", nargs="+", type=float, default=[0.15, 0.3, 0.6])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--requests", type=int, default=64)
    args = parser.parse_args()
    if args.seeds < 1 or args.requests < 1 or any(not 0 < r < float("inf") for r in args.rates):
        parser.error("seeds, requests and arrival rates must be positive")
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    rows = list(sweep(profile, args.rates, args.seeds, args.requests))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for pattern in ("poisson", "bursty"):
        for rate in args.rates:
            matching = [r for r in rows if r["pattern"] == pattern and r["offered_rps"] == rate]
            deltas = [r["sparse_minus_dense_p95_s"] for r in matching]
            print(pattern, rate, json.dumps({
                "runs": len(matching),
                "runs_with_different_routes": sum(r["different_routes"] > 0 for r in matching),
                "dense_faster_by_over_10ms": sum(d > .01 for d in deltas),
                "sparse_faster_by_over_10ms": sum(d < -.01 for d in deltas),
                "median_sparse_minus_dense_p95_s": median(deltas),
            }))


if __name__ == "__main__":
    main()
