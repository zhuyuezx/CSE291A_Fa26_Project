"""Load physical run logs and compute latency metrics."""

from collections import Counter
import json
import math
from statistics import mean

# Policy ids recorded in runs made before the rename (result.json "policy" field).
LEGACY_IDS = {"ro-s": "ro-seq", "ro-g": "ro-ect", "goodserve": "goodserve-dispatch"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def distribution(values):
    values = sorted(values)
    if not values:
        return {metric: None for metric in ("mean", "p50", "p95", "p99", "max")}
    return {"mean": mean(values), "max": values[-1],
            **{f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)}}


def latency_metrics(records, deadline, *, duration=None):
    ok = [row for row in records if row["ok"]]
    timely = sum(row["turnaround_s"] <= deadline for row in ok)
    if duration is None:
        duration = max(row["arrival_s"] + row["turnaround_s"] for row in records) - records[0]["arrival_s"]
    metrics = {
        "attempts": len(records), "successful": len(ok), "within_deadline": timely,
        "success_rate": len(ok) / len(records), "deadline_fraction": timely / len(records),
        "wall_s": duration, "throughput_rps": len(ok) / duration,
        "goodput_rps": timely / duration,
        "turnaround_s": distribution(row["turnaround_s"] for row in ok),
        "queue_s": distribution(row["queue_s"] for row in ok if "queue_s" in row),
        "scheduled_ttft_s": distribution(row["release_lag_s"] + row["ttft_s"] for row in ok),
        "inter_token_s": distribution((row["e2e_s"] - row["ttft_s"]) / (row["output_tokens"] - 1)
                                      for row in ok if row["output_tokens"] > 1),
        "prefill_ms": distribution(row["prefill_ms"] for row in ok if "prefill_ms" in row),
        "decode_ms": distribution(row["decode_ms"] for row in ok if "decode_ms" in row),
        "release_lag_s": distribution(row["release_lag_s"] for row in records),
        "router_decision_s": distribution(row["router_decision_s"] for row in records if "router_decision_s" in row),
        "router_dispatch_s": distribution(row["router_dispatch_s"] for row in records if "router_dispatch_s" in row),
        "input_tokens": distribution(row["prompt_tokens"] for row in ok),
        "output_tokens": distribution(row["output_tokens"] for row in ok),
        "output_tokens_per_s": sum(row["output_tokens"] for row in ok) / duration,
        "finish_reasons": dict(Counter(row.get("finish_reason", "unknown") for row in ok)),
        "errors": dict(Counter(row.get("error_kind", "unknown") for row in records if not row["ok"])),
    }
    return metrics


def load_run(folder, policy, plan):
    """Requests of one run, checked against the frozen plan and the run's own summary."""
    result = read(folder / "result.json")
    if result["policy"] not in (policy, LEGACY_IDS.get(policy)):
        raise ValueError(f"Unexpected policy in {folder}")
    path = folder / result["attempt"] / "requests.json"
    records = read(path)["requests"]
    expected = plan["requests"]
    if (len(records) != len(expected)
            or [row["request_id"] for row in records] != list(range(len(records)))
            or any(row["workload"] != item["id"] or
                   abs(row["arrival_s"] - item["arrival_s"]) > 1e-6
                   for row, item in zip(records, expected))):
        raise ValueError(f"{policy} does not match the frozen request trace")
    observed = latency_metrics(records, 25.)
    if (observed["attempts"] != result["overall"]["attempts"] or
            observed["successful"] != result["overall"]["successful"]):
        raise ValueError(f"{policy} summary disagrees with its raw requests")
    return records, observed
