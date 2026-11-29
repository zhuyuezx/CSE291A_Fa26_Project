"""Estimate EC2 instance compute for locally synced completed scored runs.

This excludes training, boot, warm-up, idle time, storage, network and taxes.
It is deliberately not presented as the AWS bill or a budget-cap check.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from frozen_churn_report import C4_COMPUTE_USD_PER_H
from frozen_eval_report import FIXED_FLEET_COMPUTE_USD_PER_H


def ledger(root):
    by_stage = defaultdict(lambda: {"policies": 0, "scored_wall_h": 0.,
                                    "estimated_instance_compute_usd": 0.})
    for path in sorted(root.rglob("result.json")):
        relative = path.relative_to(root)
        if len(relative.parts) < 3:
            continue
        stage = "/".join(relative.parts[:-2])
        result = json.loads(path.read_text(encoding="utf-8"))
        overall = result["overall"]
        if (result["policy"] != relative.parts[-2] or
                overall["attempts"] != overall["successful"] or
                overall["wall_s"] <= 0):
            raise ValueError(f"Incomplete or inconsistent scored run: {path}")
        rate = FIXED_FLEET_COMPUTE_USD_PER_H
        if relative.parts[0] == "join-c4-at501":
            rate += C4_COMPUTE_USD_PER_H
        row = by_stage[stage]
        row["policies"] += 1
        row["scored_wall_h"] += overall["wall_s"] / 3600
        row["estimated_instance_compute_usd"] += overall["wall_s"] * rate / 3600
    stages = dict(sorted(by_stage.items()))
    return {
        "scope": "Completed locally synced scored runs only; not the AWS bill",
        "completed_policies": sum(row["policies"] for row in stages.values()),
        "scored_wall_h": sum(row["scored_wall_h"] for row in stages.values()),
        "estimated_instance_compute_usd": sum(
            row["estimated_instance_compute_usd"] for row in stages.values()),
        "stages": stages,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = ledger(args.root)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(result, indent=2))
