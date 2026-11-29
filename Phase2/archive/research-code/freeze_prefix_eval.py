"""Freeze an exact prefix of a previously frozen, untouched test plan."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from online_experiment import write_json


def freeze(source: Path, destination: Path, count: int):
    original = json.loads(source.read_text(encoding="utf-8"))
    if not 1 <= count <= original["count"]:
        raise ValueError("Prefix count exceeds the frozen test plan")
    prefix = original["requests"][:count]
    if [row["request_id"] for row in prefix] != list(range(count)):
        raise ValueError("The source plan has nonconsecutive request indices")
    plan = {**original,
            "purpose": "frozen prefix for matched physical method comparison",
            "source_plan_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "count": count,
            "source_quotas": original["quotas"],
            "quotas": dict(Counter(row["class"] for row in prefix)),
            "achieved_classes": dict(Counter(row["class"] for row in prefix)),
            "requests": prefix}
    if destination.exists() and json.loads(destination.read_text(encoding="utf-8")) != plan:
        raise ValueError("Refusing to replace a different frozen prefix")
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, plan)
    return {"count": count, "source_plan_sha256": plan["source_plan_sha256"],
            "prefix_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "achieved_classes": plan["achieved_classes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    print(freeze(args.source, args.out, args.count))


if __name__ == "__main__":
    main()
