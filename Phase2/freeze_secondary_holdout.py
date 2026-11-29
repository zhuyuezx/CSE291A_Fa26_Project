"""Freeze a second, ID-disjoint test for a post hoc service-prior candidate.

The class mix differs from the first frozen 1000-ID test because only five
unused chat IDs remain. This is an independent math/QA/RAG-heavy robustness
check, never a replacement for the original matched main comparison.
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


SEED = 2601126
RATE = .18
QUOTAS = {"rag_short": 250, "knowledge": 260, "math": 250,
          "code": 60, "instruct": 30, "chat": 5,
          "rag_multihop": 25, "rag_long": 40, "summ": 40, "tool": 40}
CHAT_QUOTAS = {**QUOTAS, "knowledge": 165, "chat": 100}


def freeze(pool_path, prior_plans_root, out, quotas=QUOTAS,
           unused_secondary_plan=None):
    if sum(quotas.values()) != 1000:
        raise AssertionError("Secondary trial must contain 1000 requests")
    raw = pool_path.read_bytes()
    pool = [json.loads(line) for line in raw.splitlines() if line.strip()]
    known = {row["id"] for row in pool}
    used = set()
    source_hashes = {}
    for path in sorted(prior_plans_root.rglob("*plan.json")):
        if path.resolve() == out.resolve() or "full-rr-fifo-plan" in path.parts:
            continue
        if unused_secondary_plan and path.resolve() == unused_secondary_plan.resolve():
            continue
        source_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        used |= used_ids(path) & known
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for row in pool:
        if (row["split"] == "test" and row["id"] not in used and
                row.get("messages") and isinstance(row.get("prompt_tokens"), int)
                and row["prompt_tokens"] + row["max_tokens"] <= 3980):
            groups[row["cls"]].append(row)
    missing = {kind: {"available": len(groups[kind]), "required": quota}
               for kind, quota in quotas.items() if len(groups[kind]) < quota}
    if missing:
        raise ValueError(f"Secondary untouched pool is insufficient: {missing}")
    picked = []
    for kind, amount in quotas.items():
        picked.extend(rng.sample(sorted(groups[kind], key=lambda row: row["id"]),
                                 amount))
    rng.shuffle(picked)
    times = arrivals(len(picked), RATE, "bursty", 2.,
                     random.Random(f"{SEED}:bursts"))
    scale = (len(picked) - 1) / (RATE * (times[-1] - times[0]))
    requests = [{"request_id": index,
                 "arrival_s": (time - times[0]) * scale,
                 "id": item["id"], "class": item["cls"],
                 "prompt_tokens": item["prompt_tokens"],
                 "max_tokens": item["max_tokens"]}
                for index, (time, item) in enumerate(zip(times, picked))]
    result = {
        "purpose": ("Independent post hoc chat-tail check using fresh WildChat prompts; no fitting or selection on these 1000 IDs"
                    if quotas == CHAT_QUOTAS else
                    "Independent secondary robustness check for candidate selected after first test; deliberately different class mix; no fitting or selection on these 1000 IDs"),
        "rate": RATE, "seed": SEED, "pattern": "bursty",
        "count": len(requests), "quotas": quotas,
        "achieved_classes": dict(Counter(row["class"] for row in requests)),
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "excluded_previous_request_ids": len(used),
        "previous_plan_sha256": source_hashes,
        "excluded_unrun_secondary_plan_sha256": (
            hashlib.sha256(unused_secondary_plan.read_bytes()).hexdigest()
            if unused_secondary_plan else None),
        "requests": requests,
    }
    if out.exists() and json.loads(out.read_text(encoding="utf-8")) != result:
        raise ValueError("Refusing to overwrite a frozen secondary test")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return {"count": len(requests), "quotas": result["achieved_classes"],
            "excluded": len(used),
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--prior-plans-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chat-supplement", action="store_true",
                        help="Use 100 fresh chat requests in a separate secondary mix")
    parser.add_argument("--unused-secondary-plan", type=Path,
                        help="Exclude a prior frozen plan only if it has never been run")
    args = parser.parse_args()
    print(freeze(args.pool, args.prior_plans_root, args.out,
                 CHAT_QUOTAS if args.chat_supplement else QUOTAS,
                 args.unused_secondary_plan))
