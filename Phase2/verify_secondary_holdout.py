"""Audit ID and exact-message separation of the secondary physical test."""

import argparse
import hashlib
import json
from pathlib import Path

from online_experiment import write_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def message_hash(item):
    serialized = json.dumps(item["messages"], ensure_ascii=False,
                            sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def verify(pool_path, first_plan_path, secondary_plan_path,
           training_model_path, out):
    pool = {row["id"]: row for line in pool_path.read_bytes().splitlines()
            if line.strip() and (row := json.loads(line))}
    first = json.loads(first_plan_path.read_text(encoding="utf-8"))
    second = json.loads(secondary_plan_path.read_text(encoding="utf-8"))
    model = json.loads(training_model_path.read_text(encoding="utf-8"))
    first_ids = {row["id"] for row in first["requests"]}
    second_ids = {row["id"] for row in second["requests"]}
    train_ids = set(model["training_ids"])
    if (len(second["requests"]) != 1000 or len(second_ids) != 1000 or
            second["achieved_classes"] != second["quotas"] or
            first_ids & second_ids or train_ids & second_ids or
            any(pool[key]["split"] != "test" for key in second_ids)):
        raise ValueError("Secondary holdout has an ID, split or quota violation")
    first_hashes = {message_hash(pool[key]) for key in first_ids}
    train_hashes = {message_hash(pool[key]) for key in train_ids}
    second_hashes = {message_hash(pool[key]) for key in second_ids}
    if (first_hashes & second_hashes or train_hashes & second_hashes):
        raise ValueError("Secondary holdout repeats a first-test or training prompt")
    result = {
        "first_plan_sha256": sha(first_plan_path),
        "secondary_plan_sha256": sha(secondary_plan_path),
        "training_model_sha256": sha(training_model_path),
        "secondary_ids": len(second_ids),
        "secondary_unique_prompt_hashes": len(second_hashes),
        "first_test_id_overlap": 0,
        "first_test_prompt_hash_overlap": 0,
        "training_id_overlap": 0,
        "training_prompt_hash_overlap": 0,
        "class_counts": second["achieved_classes"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("pool", "first-plan", "secondary-plan", "training-model",
                  "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    print(verify(args.pool, args.first_plan, args.secondary_plan,
                 args.training_model, args.out))
