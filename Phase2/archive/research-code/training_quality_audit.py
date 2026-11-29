"""Compare reference-supported quality across matched training measurements."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from collect_prior_1000 import load_journal
from online_experiment import write_json
from quality_comparison import score


WORKERS = ("C1", "C2", "C3")


def audit(plan_path, data_path, collection, count):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    wanted = {row["id"] for row in plan["new_requests"][:count]}
    pool = {}
    with data_path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["id"] in wanted:
                pool[item["id"]] = item
    if set(pool) != wanted:
        raise ValueError("Matched train requests are missing from the dataset")
    results = {}
    for worker in WORKERS:
        records = load_journal(collection / worker / "requests.jsonl", plan, worker)
        if set(range(count)) - set(records):
            raise ValueError(f"{worker} has an incomplete matched prefix")
        scores = defaultdict(list)
        lengths = []
        for index in range(count):
            row = records[index]
            item = pool[row["workload"]]
            lengths.append(row["output_tokens"])
            for name, value in score(item, row.get("response_text", "") if row["ok"] else "").items():
                scores[name].append(value)
        results[worker] = {"supported_scores": {name: {"count": len(values),
                                                     "mean": mean(values)}
                                                 for name, values in scores.items()},
                           "mean_output_tokens": mean(lengths),
                           "successful": sum(records[index]["ok"] for index in range(count))}
    return {"purpose": "training-only matched-device quality diagnostic",
            "matched_new_train_ids": count, "workers": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "data", "collection", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.count <= 666:
        parser.error("Count must be in 1..666")
    result = audit(args.plan, args.data, args.collection, args.count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(result)
