"""Validate completed matched training journals before ML fitting."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

from collect_prior_1000 import load_journal
from dispatch_screen import WORKERS, load_measurements
from online_experiment import write_json


def verify(plan_path, old_measurements, root, final_plan_path):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["plan_sha256"] != hashlib.sha256(plan_path.read_bytes()).hexdigest():
        raise ValueError("Collection manifest does not match the frozen training plan")
    preflights = [json.loads((root / worker / "preflight.json").read_text(encoding="utf-8"))
                  for worker in WORKERS]
    if (len({row["deployment"]["model"] for row in preflights}) != 1 or
            len({row["deployment"]["build"] for row in preflights}) != 1 or
            len({row["templates_sha256"] for row in preflights}) != 1):
        raise ValueError("Workers did not use the same model, build and prompt template")
    prior, _, _ = load_measurements(old_measurements)
    final = json.loads(final_plan_path.read_text(encoding="utf-8"))
    train_ids = set(prior) | {row["id"] for row in plan["new_requests"]}
    if len(train_ids) != 1000 or train_ids & {row["id"] for row in final["requests"]}:
        raise ValueError("Training IDs are not 1000 distinct, or overlap the final test")
    journals = {worker: load_journal(root / worker / "requests.jsonl", plan, worker)
                for worker in WORKERS}
    if any(len(rows) != 666 for rows in journals.values()):
        raise ValueError("Every worker needs 666 completed new training requests")
    token_mismatches = 0
    output_spreads = []
    normalized = []
    for index, request in enumerate(plan["new_requests"]):
        rows = [journals[w][index] for w in WORKERS]
        if any(row["workload"] != request["id"] or not row["ok"] or
               row.get("prompt_tokens", 0) <= 0 or row.get("output_tokens", 0) <= 0 or
               row.get("prefill_ms", -1) < 0 or row.get("decode_ms", -1) < 0
               for row in rows):
            raise ValueError(f"Bad matched telemetry for train request {index}")
        if len({row["prompt_tokens"] for row in rows}) != 1:
            token_mismatches += 1
        output_spreads.append(max(row["output_tokens"] for row in rows) -
                              min(row["output_tokens"] for row in rows))
        common = median(row["output_tokens"] for row in rows)
        normalized.append({"workload": request["id"],
                           "service_s": {w: (journals[w][index]["prefill_ms"] +
                                               journals[w][index]["decode_ms"] * common /
                                               journals[w][index]["output_tokens"]) / 1000
                                         for w in WORKERS}})
    if token_mismatches:
        raise ValueError(f"Prompt token count disagreed across workers for {token_mismatches} requests")
    return {"complete": True, "old_unique_train_ids": len(prior),
            "new_unique_train_ids": 666, "total_unique_train_ids": 1000,
            "class_counts": dict(Counter(row["class"] for row in plan["new_requests"])),
            "identical_output_tokens": sum(value == 0 for value in output_spreads),
            "output_token_spread_p50": median(output_spreads),
            "normalized_service": normalized,
            "plan_sha256": manifest["plan_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "old-measurements", "root", "final-plan", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.plan, args.old_measurements, args.root, args.final_plan)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({key: result[key] for key in ("complete", "total_unique_train_ids",
                                        "identical_output_tokens")})


if __name__ == "__main__":
    main()
