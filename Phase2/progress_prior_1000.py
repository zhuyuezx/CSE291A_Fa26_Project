"""Summarize matched training collection without printing prompts or answers."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
import time


def summary(root, total=666):
    result = {}
    for worker in ("C1", "C2", "C3"):
        path = root / worker / "requests.jsonl"
        if not path.exists():
            result[worker] = {"complete": 0, "target": total}
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        good = {row["request_id"]: row for row in rows if row["ok"]}
        valid = list(good.values())
        stats = {"complete": len(valid), "target": total,
                 "failed_attempts": sum(not row["ok"] for row in rows)}
        if valid:
            durations = [row["e2e_s"] for row in valid]
            overhead = [row["e2e_s"] -
                        (row["prefill_ms"] + row["decode_ms"]) / 1000 for row in valid]
            stats.update(mean_e2e_s=mean(durations),
                         p95_e2e_s=sorted(durations)[math.ceil(.95 * len(durations)) - 1],
                         median_overhead_s=median(overhead),
                         last_completed_age_s=time.time() - max(row["measured_at_unix_s"]
                                                                for row in valid))
        result[worker] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summary(args.root), indent=2))


if __name__ == "__main__":
    main()
