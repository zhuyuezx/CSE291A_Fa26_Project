"""Freeze an untouched 1000-request evaluation with exact class quotas.

The old 5451-ID `full-rr-fifo-plan` manifest was not fully executed. Executed
100-request result blocks are excluded separately, as are all other plans.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from audit_unused_workloads import used_ids
from online_experiment import write_json
from pilot import arrivals


SEED = 2601125
RATE = .18
QUOTAS = {"rag_short": 250, "knowledge": 180, "math": 150,
          "code": 100, "instruct": 80, "chat": 100,
          "rag_multihop": 40, "rag_long": 40, "summ": 30, "tool": 30}


def freeze(pool_path, results, output):
    if sum(QUOTAS.values()) != 1000:
        raise AssertionError("The final evaluation must have exactly 1000 requests")
    pool_bytes = pool_path.read_bytes()
    pool = [json.loads(line) for line in pool_bytes.splitlines() if line.strip()]
    known = {row["id"] for row in pool}
    excluded = set()
    plan_hashes = {}
    for path in sorted(results.rglob("*plan.json")):
        if path.resolve() == output.resolve() or "full-rr-fifo-plan" in path.parts:
            continue  # This 5451-ID manifest was not itself an executed run.
        plan_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        excluded |= used_ids(path) & known
    groups = defaultdict(list)
    for row in pool:
        if (row["split"] == "test" and row["id"] not in excluded and
                row.get("messages") and isinstance(row.get("prompt_tokens"), int) and
                row["prompt_tokens"] + row["max_tokens"] <= 3980):
            groups[row["cls"]].append(row)
    shortages = {kind: (len(groups[kind]), quota) for kind, quota in QUOTAS.items()
                 if len(groups[kind]) < quota}
    if shortages:
        raise ValueError(f"Not enough untouched prompts for frozen quotas: {shortages}")
    rng = random.Random(SEED)
    selected = []
    for kind, quota in QUOTAS.items():
        selected += rng.sample(sorted(groups[kind], key=lambda row: row["id"]), quota)
    rng.shuffle(selected)
    times = arrivals(len(selected), RATE, "bursty", 2., random.Random(f"{SEED}:bursts"))
    scale = (len(selected) - 1) / (RATE * (times[-1] - times[0]))
    requests = [{"request_id": i, "arrival_s": (t - times[0]) * scale,
                 "id": row["id"], "class": row["cls"],
                 "prompt_tokens": row["prompt_tokens"], "max_tokens": row["max_tokens"]}
                for i, (t, row) in enumerate(zip(times, selected))]
    plan = {"purpose": "untouched final evaluation; no model fitting or hyperparameter selection",
            "rate": RATE, "seed": SEED, "pattern": "bursty", "count": len(requests),
            "quotas": QUOTAS, "achieved_classes": dict(Counter(r["class"] for r in requests)),
            "dataset_sha256": hashlib.sha256(pool_bytes).hexdigest(),
            "excluded_previous_request_ids": len(excluded),
            "previous_plan_sha256": plan_hashes,
            "requests": requests}
    if len({r["id"] for r in requests}) != len(requests) or set(QUOTAS) != set(plan["achieved_classes"]):
        raise AssertionError("The final plan must be unique and cover every declared class")
    if output.exists() and json.loads(output.read_text(encoding="utf-8")) != plan:
        raise ValueError("Refusing to replace a previously frozen evaluation plan")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, plan)
    return {"count": len(requests), "classes": plan["achieved_classes"],
            "excluded_previous_request_ids": len(excluded),
            "plan_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(freeze(args.pool, args.results, args.out))


if __name__ == "__main__":
    main()
