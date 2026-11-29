"""Select 666 additional train prompts to reach 1000 distinct measured IDs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from dispatch_screen import load_measurements
from online_experiment import write_json


SEED = 2601125
QUOTAS = {"rag_short": 80, "knowledge": 130, "math": 150, "code": 150,
          "instruct": 100, "chat": 150, "rag_multihop": 60,
          "rag_long": 60, "summ": 50, "tool": 70}


def freeze(measurements, pool_path, output):
    measured, _, hardware = load_measurements(measurements)
    pool_bytes = pool_path.read_bytes()
    pool = [json.loads(line) for line in pool_bytes.splitlines() if line.strip()]
    train = {row["id"]: row for row in pool if row["split"] == "train"}
    if set(measured) - set(train):
        raise ValueError("Existing measured IDs are absent from the expanded train split")
    current = Counter(train[key]["cls"] for key in measured)
    if any(current[kind] > quota for kind, quota in QUOTAS.items()):
        raise ValueError("Existing measured class count exceeds a target quota")
    if sum(QUOTAS.values()) != 1000:
        raise AssertionError("Prior target must be 1000 distinct requests")
    grouped = defaultdict(list)
    for row in train.values():
        if (row["id"] not in measured and row["cls"] in QUOTAS and
                row.get("messages") and isinstance(row.get("prompt_tokens"), int) and
                row["prompt_tokens"] + row["max_tokens"] <= 3980):
            grouped[row["cls"]].append(row)
    rng = random.Random(SEED)
    extra = []
    for kind, quota in QUOTAS.items():
        needed = quota - current[kind]
        if len(grouped[kind]) < needed:
            raise ValueError(f"{kind}: need {needed}, available {len(grouped[kind])}")
        extra += rng.sample(sorted(grouped[kind], key=lambda row: row["id"]), needed)
    rng.shuffle(extra)
    if len(extra) != 666 or len({row["id"] for row in extra}) != 666:
        raise AssertionError("The new collection must contain exactly 666 unique train requests")
    plan = {"purpose": "prior learning and development only; never final evaluation",
            "seed": SEED, "split": "train", "target_unique_ids": 1000,
            "already_measured_ids": len(measured),
            "new_measurement_count": len(extra), "target_classes": QUOTAS,
            "achieved_classes": dict(current + Counter(row["cls"] for row in extra)),
            "dataset_sha256": hashlib.sha256(pool_bytes).hexdigest(),
            "source_measurements": str(measurements), "hardware": hardware,
            "new_requests": [{"request_id": i, "id": row["id"], "class": row["cls"],
                              "prompt_tokens": row["prompt_tokens"],
                              "max_tokens": row["max_tokens"]}
                             for i, row in enumerate(extra)]}
    if output.exists() and json.loads(output.read_text(encoding="utf-8")) != plan:
        raise ValueError("Refusing to replace a frozen training plan")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, plan)
    return {"already_measured": len(measured), "new": len(extra),
            "target_classes": plan["achieved_classes"],
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("measurements", "pool", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    print(freeze(args.measurements, args.pool, args.out))


if __name__ == "__main__":
    main()
