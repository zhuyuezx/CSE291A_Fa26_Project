"""Main physical results table: every method x every metric, recomputed from the raw request logs.

Each method's p95 is compared with RO-S's by the paired 50-request block bootstrap
(ros.analysis.stats.compare). The pooled GPU setting concatenates traces 1 and 2.
Methods without a completed run are skipped.

usage: python -m ros.analysis.main_table [--out results/main-table.json]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ros.analysis.runs import latency_metrics, load_run
from ros.analysis.stats import compare
from ros.common import write_json

PHASE2 = Path(__file__).resolve().parents[2]
PLANS, PHYSICAL = PHASE2 / "data" / "plans", PHASE2 / "results" / "physical"
METHODS = [("fifo", "FIFO"), ("round-robin", "Round robin"), ("goodserve", "GoodServe"), ("ect", "ECT"),
           ("tail-capability-prior", "Frozen prior"), ("ep-capability", "EP"), ("ep-ect", "EPI"),
           ("ro-g", "RO-G"), ("ro-s", "RO-S")]
# (key, label, [(plan, scenario directory), ...], index where a device joins/leaves, or a tuple of them)
SETTINGS = [
    ("cpu_fixed", "CPU fleet (C1, C2, C3), fixed", [("cpu-chat", "cpu-fleet/fixed")], None),
    ("gpu_fixed_t1", "GPU fleet (T4, L4A, L4B), fixed, trace 1", [("gpu-trace1", "gpu-fleet/fixed-trace1")], None),
    ("gpu_fixed_pooled", "GPU fleet, fixed, traces 1+2 pooled",
     [("gpu-trace1", "gpu-fleet/fixed-trace1"), ("gpu-trace2", "gpu-fleet/fixed-trace2")], None),
    ("gpu_join", "GPU fleet, L4B joins at request 500", [("gpu-trace1", "gpu-fleet/join-L4B")], 500),
    ("gpu_leave", "GPU fleet, L4B leaves at request 500", [("gpu-trace1", "gpu-fleet/leave-L4B")], 500),
    ("mixed_fixed", "Mixed fleet (T4, C2, C3), fixed", [("mixed-trace1", "mixed-fleet/fixed-trace1")], None),
    ("mixed_fixed_t2", "Mixed fleet, fixed, trace 2", [("mixed-trace2", "mixed-fleet/fixed-trace2")], None),
    ("mixed_fixed_pooled", "Mixed fleet, fixed, traces 1+2 pooled",
     [("mixed-trace1", "mixed-fleet/fixed-trace1"), ("mixed-trace2", "mixed-fleet/fixed-trace2")], None),
    ("mixed_join", "Mixed fleet, C3 joins at request 500", [("mixed-trace1", "mixed-fleet/join-C3")], 500),
    ("mixed_leave", "Mixed fleet, C3 leaves at request 500", [("mixed-trace1", "mixed-fleet/leave-C3")], 500),
    ("mixed_heavy", "Mixed fleet, fixed, 1.5x load", [("mixed-heavy", "mixed-fleet/fixed-heavy")], None),
    ("six_fixed", "Six-device fleet (C1, C2, C3, T4, L4A, L4B), fixed, trace 1", [("six-trace1", "six-fleet/fixed-trace1")], None),
    ("six_fixed_t2", "Six-device fleet, fixed, trace 2", [("six-trace2", "six-fleet/fixed-trace2")], None),
    ("six_fixed_pooled", "Six-device fleet, fixed, traces 1+2 pooled",
     [("six-trace1", "six-fleet/fixed-trace1"), ("six-trace2", "six-fleet/fixed-trace2")], None),
    ("cpu_fixed_sameday", "CPU fleet, fixed, RO-S and ECT on the same day", [("cpu-chat", "cpu-fleet/fixed-sameday")], None),
    ("six_leave", "Six-device fleet, L4B leaves at 300, C3 at 600", [("six-trace1", "six-fleet/leave-L4B-C3")], (300, 600)),
    ("six_join", "Six-device fleet, C3 joins at 300, L4B at 600", [("six-trace1", "six-fleet/join-C3-L4B")], (300, 600)),
]


def rows_for(traces, policy):
    out = []
    for plan_name, scenario in traces:
        folder = PHYSICAL / scenario / policy
        if not (folder / "result.json").exists():
            return None
        plan = json.loads((PLANS / f"{plan_name}.json").read_text(encoding="utf-8"))
        rows, overall = load_run(folder, policy, plan)
        if overall["successful"] != len(plan["requests"]):
            return None
        out += rows
    return out


def pct(v, q):
    return float(np.percentile(v, q)) if v else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PHASE2 / "results" / "main-table.json")
    a = parser.parse_args()
    table = {}
    for key, label, traces, split in SETTINGS:
        runs = {p: r for p, _ in METHODS if (r := rows_for(traces, p)) is not None}
        if not runs:
            continue
        entry = {"label": label, "requests": len(next(iter(runs.values()))), "methods": {}}
        for p, name in METHODS:
            if p not in runs:
                continue
            m = latency_metrics(runs[p], 25.)
            t = m["turnaround_s"]
            dec = [r["router_decision_s"] for r in runs[p] if r.get("router_decision_s") is not None]
            row = {"name": name, "p50_s": t["p50"], "p95_s": t["p95"], "p99_s": t["p99"], "mean_s": t["mean"],
                   "slo": m["deadline_fraction"], "decision_p50_ms": 1000 * pct(dec, 50) if dec else None,
                   "decision_p95_ms": 1000 * pct(dec, 95) if dec else None,
                   # per trace, then averaged: pooled traces all start at time 0
                   **{k: float(np.mean([latency_metrics(rows_for([t], p), 25.)[k] for t in traces]))
                      for k in ("throughput_rps", "goodput_rps")},
                   **{f"{k}_per_request": float(np.mean([r[k] for r in runs[p] if k in r])) if any(k in r for r in runs[p]) else None
                      for k in ("client_request_body_bytes", "upstream_request_body_bytes", "sse_line_bytes")}}
            if isinstance(split, int):
                for seg, rows in (("before", runs[p][:split]), ("after", runs[p][split:])):
                    row[f"{seg}_p95_s"] = latency_metrics(rows, 25.)["turnaround_s"]["p95"]
            elif split is not None:   # staged events: p95 from each event on
                for i in split:
                    row[f"from_{i}_p95_s"] = latency_metrics(runs[p][i:], 25.)["turnaround_s"]["p95"]
            if "ro-s" in runs and p != "ro-s":
                c = compare(runs[p], runs["ro-s"])
                low, high = c["blocks"]["50"]["descriptive_95_interval_s"]
                diff = c["observed_p95_difference_s"]
                row["ros_vs"] = {"p95_change_pct": 100 * diff / t["p95"], "interval_s": [low, high],
                                 "verdict": "RO-S better" if diff < 0 and high < 0 else
                                            "RO-S worse" if diff > 0 and low > 0 else "n.s."}
            entry["methods"][p] = row
        table[key] = entry
    write_json(a.out, table)
    for key, e in table.items():
        print(f"\n### {e['label']} ({e['requests']} requests)")
        print("| method | p50 | p95 | p99 | mean | SLO | decision p95 ms | RO-S vs this (p95) |")
        print("|---|---|---|---|---|---|---|---|")
        for p, r in e["methods"].items():
            v = r.get("ros_vs")
            vs = f"{v['p95_change_pct']:+.1f}% [{v['interval_s'][0]:.1f}, {v['interval_s'][1]:.1f}] {v['verdict']}" if v else "—"
            dp = f"{r['decision_p95_ms']:.1f}" if r["decision_p95_ms"] is not None else "—"
            print(f"| {r['name']} | {r['p50_s']:.1f} | {r['p95_s']:.1f} | {r['p99_s']:.1f} | {r['mean_s']:.1f} | "
                  f"{100 * r['slo']:.1f}% | {dp} | {vs} |")


if __name__ == "__main__":
    main()
