"""Print a small, read-only progress report for sequential EC2 replays.

Run on the router or locally against a copied evaluation directory. It never
prints request text, credentials, or endpoints.
"""

import argparse
import json
from pathlib import Path
import time


GROUPS = (
    ("main-baselines", 1000, ("ect", "fifo", "round-robin",
                              "goodserve-dispatch", "goodserve-request-weakest")),
    ("main-capability", 1000, ("tail-capability-prior",
                               "tail-capability-online")),
    ("prefix-sota", 400, ("lodestar-ttft", "freshness-risk", "quartz-ttft")),
    ("main-learned", 1000, ("tail-direct-prior", "tail-direct-online")),
    ("leave-c3-at501-rate10/baselines", 1000,
     ("ect", "fifo", "round-robin", "goodserve-dispatch")),
    ("leave-c3-at501-rate10/capability", 1000,
     ("tail-capability-prior", "tail-capability-online")),
    ("join-c4-at501/baselines", 1000,
     ("ect", "fifo", "round-robin", "goodserve-dispatch")),
    ("join-c4-at501/capability", 1000,
     ("tail-capability-prior", "tail-capability-online")),
)


def snapshot(root):
    stages = []
    active = []
    errors = []
    for group, expected, policies in GROUPS:
        complete = []
        pending = []
        for policy in policies:
            folder = root / group / policy
            result_path = folder / "result.json"
            if result_path.exists():
                try:
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                    actual = result["overall"]
                    if (result.get("policy") != policy or
                            actual["attempts"] != expected or
                            actual["successful"] != expected):
                        errors.append(f"{group}/{policy}: incomplete or failed result")
                    else:
                        complete.append(policy)
                except (OSError, ValueError, KeyError) as exc:
                    errors.append(f"{group}/{policy}: {type(exc).__name__}")
                continue
            pending.append(policy)
            progress = sorted(folder.glob("attempt-*/requests.progress.jsonl"))
            if not progress:
                continue
            journal = progress[-1]
            count, failed, last = 0, 0, None
            with journal.open(encoding="utf-8") as file:
                for line in file:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue  # An append may be in progress.
                    count += 1
                    failed += not row.get("ok", False)
                    last = row
            active.append({"stage": group, "policy": policy,
                           "completed_requests": count, "expected": expected,
                           "failed_requests": failed,
                           "last_request_id": last.get("request_id") if last else None,
                           "age_since_append_s": round(time.time() - journal.stat().st_mtime, 1)})
        stages.append({"stage": group, "completed_policies": complete,
                       "pending_policies": pending})
    return {"stages": stages, "active": active, "errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(snapshot(args.root), separators=(",", ":")))
