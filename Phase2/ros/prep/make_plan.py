"""Freeze a 1000-request evaluation plan from the GPU-holdout pool.

Takes the pool's primary rows (declared class quotas, no overlap with any training prompt),
shuffles them with --seed and draws bursty arrivals at --rate requests/s. The plan pins the
pool's SHA-256; an existing plan file is never overwritten with different content.

usage: python -m ros.prep.make_plan --pool data/workloads/gpu-test-holdout/pool.jsonl
    --out data/plans/mixed-trace2.json --rate 0.5493 --seed 2611291 --purpose "..."
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

from ros.common import write_json
from ros.workload import CLASS_QUOTAS

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Phase1" / "harness"))
from run_load import arrivals  # noqa: E402  (Phase1 arrival generator)


def freeze(pool_path, output, rate, seed, purpose):
    pool_bytes = pool_path.read_bytes()
    pool = [json.loads(line) for line in pool_bytes.decode("utf-8").split("\n") if line.strip()]
    primary = [r for r in pool if r.get("meta", {}).get("cohort") == "gpu-holdout"
               and r["meta"].get("holdout_role") == "primary"]
    counts = Counter(r["cls"] for r in primary)
    if counts != Counter(CLASS_QUOTAS) or any(r["split"] != "test" for r in primary):
        raise ValueError(f"Primary GPU-holdout rows do not match the quotas: {dict(counts)}")
    selected = sorted(primary, key=lambda r: r["id"])
    rng = random.Random(seed)
    rng.shuffle(selected)
    times = arrivals(len(selected), rate, "bursty", 2., random.Random(f"{seed}:bursts"))
    scale = (len(selected) - 1) / (rate * (times[-1] - times[0]))
    requests = [{"request_id": i, "arrival_s": (t - times[0]) * scale,
                 "id": row["id"], "class": row["cls"],
                 "prompt_tokens": row["prompt_tokens"], "max_tokens": row["max_tokens"]}
                for i, (t, row) in enumerate(zip(times, selected))]
    plan = {"purpose": purpose, "rate": rate, "seed": seed, "pattern": "bursty",
            "count": len(requests), "quotas": CLASS_QUOTAS,
            "achieved_classes": dict(Counter(r["class"] for r in requests)),
            "dataset_sha256": hashlib.sha256(pool_bytes).hexdigest(),
            "cohort": "gpu-holdout", "requests": requests}
    if len({r["id"] for r in requests}) != 1000:
        raise AssertionError("The plan must have 1000 unique requests")
    if output.exists() and json.loads(output.read_text(encoding="utf-8")) != plan:
        raise ValueError("Refusing to replace a previously frozen evaluation plan")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, plan)
    return {"count": len(requests), "rate": rate, "last_arrival_min": round(requests[-1]["arrival_s"] / 60, 1),
            "plan_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--purpose", required=True)
    args = parser.parse_args()
    print(freeze(args.pool, args.out, args.rate, args.seed, args.purpose))


if __name__ == "__main__":
    main()
