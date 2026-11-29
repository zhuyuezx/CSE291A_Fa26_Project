"""Count unused candidate prompts before freezing a disjoint final trace."""

import argparse
from collections import Counter
import json
from pathlib import Path


def used_ids(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    used = set()

    def visit(value):
        if isinstance(value, dict):
            for key in ("id", "workload"):
                if isinstance(value.get(key), str):
                    used.add(value[key])
            for key, child in value.items():
                if key not in ("messages", "prompt", "response_text"):
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(data)
    return used


def audit(pool, results, ignore_unexecuted=False):
    source = [json.loads(line) for line in pool.read_text(encoding="utf-8").splitlines()
              if line.strip()]
    known = {row["id"] for row in source}
    plans = sorted(results.rglob("*plan.json"))
    if ignore_unexecuted:
        plans = [path for path in plans if "full-rr-fifo-plan" not in path.parts]
    reused = set()
    per_plan = {}
    for path in plans:
        overlap = used_ids(path) & known
        per_plan[str(path)] = len(overlap)
        reused.update(overlap)
    available = [row for row in source if row["split"] == "test" and
                 row["id"] not in reused and row.get("messages") and
                 isinstance(row.get("prompt_tokens"), int) and
                 row["prompt_tokens"] + row["max_tokens"] <= 3980]
    return {"test_available_by_class": dict(Counter(row["cls"] for row in available)),
            "all_previously_selected_pool_ids": len(reused),
            "plans_scanned": per_plan}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--ignore-unexecuted", action="store_true",
                        help="Ignore the 5451-ID manifest; only 1000 had physical result blocks")
    args = parser.parse_args()
    print(json.dumps(audit(args.pool, args.results, args.ignore_unexecuted), indent=2))


if __name__ == "__main__":
    main()
