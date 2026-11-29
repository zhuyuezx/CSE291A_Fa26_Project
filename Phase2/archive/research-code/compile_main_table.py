"""Compile the main physical results table (every method x every metric) from raw run files.

For each setting, each method's metrics are recomputed from its requests with
load_run / latency_metrics. Every method's p95 is also compared with RO-S's
(ro-seq) using the paired 50-request block rule. The pooled GPU-fixed setting
concatenates traces 1 and 2. Missing runs are skipped.

python compile_main_table.py --out ../models/phase2/main-table.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from frozen_eval_report import load_run
from online_experiment import write_json
from paired_trace_uncertainty import compare
from workload_baselines import latency_metrics

M = Path(__file__).resolve().parent.parent / "models" / "phase2"
G, X = M / "fengfei-gpu-fleet-20261127", M / "fengfei-mixed-fleet-20261127"
CPU_PLAN = M / "fengfei-secondary-chat-20261125" / "plan.json"
METHODS = [("fifo", "FIFO"), ("round-robin", "Round robin"), ("goodserve-dispatch", "GoodServe"), ("ect", "ECT"),
           ("tail-capability-prior", "Frozen prior"), ("ep-capability", "EP"), ("ep-ect", "EPI"),
           ("ro-ect", "RO-G"), ("ro-seq", "RO-S")]
SETTINGS = [
    ("cpu_fixed", "CPU fleet (C1, C2, C3), fixed", [(CPU_PLAN, [M / "fengfei-ep-eval-20261127/cpu-fixed",
                                                                M / "fengfei-ep-eval-20261127/cpu-fixed-candidates",
                                                                M / "fengfei-rog-20261127/cpu-fixed"])], None),
    ("gpu_fixed_t1", "GPU fleet (T4, L4A, L4B), fixed, trace 1", [(G / "plan.json", [G / "fixed", G / "fixed-rog", G / "fixed-ros"])], None),
    ("gpu_fixed_pooled", "GPU fleet, fixed, traces 1+2 pooled", [(G / "plan.json", [G / "fixed", G / "fixed-rog", G / "fixed-ros"]),
                                                               (G / "trace2/plan.json", [G / "trace2-fixed", G / "trace2-ros"])], None),
    ("gpu_join", "GPU fleet, L4B joins at request 500", [(G / "plan.json", [G / "join-L4B", G / "join-L4B-ros"])], 500),
    ("gpu_leave", "GPU fleet, L4B leaves at request 500", [(G / "plan.json", [G / "leave-L4B", G / "leave-L4B-ros"])], 500),
    ("mixed_fixed", "Mixed fleet (T4, C2, C3), fixed", [(X / "plan.json", [X / "fixed-ros"])], None),
]


def find(dirs, policy):
    hits = [d / policy for d in dirs if (d / policy / "result.json").exists()]
    return hits[0] if len(hits) == 1 else None


def rows_for(traces, policy):
    out = []
    for plan_path, dirs in traces:
        folder = find(dirs, policy)
        if folder is None:
            return None
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        rows, overall = load_run(folder, policy, plan)
        if overall["successful"] != len(plan["requests"]):
            return None
        out += rows
    return out


def pct(v, q):
    return float(np.percentile(v, q)) if v else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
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
                   "decision_p95_ms": 1000 * pct(dec, 95) if dec else None}
            if split is not None:
                for seg, rows in (("before", runs[p][:split]), ("after", runs[p][split:])):
                    s = latency_metrics(rows, 25.)["turnaround_s"]
                    row[f"{seg}_p95_s"] = s["p95"]
            if "ro-seq" in runs and p != "ro-seq":
                c = compare(runs[p], runs["ro-seq"])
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
