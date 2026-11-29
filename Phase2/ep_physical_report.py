"""Verify and report a physical EP series (PHYSICAL_EP_PROTOCOL.md decision rule).

EP is "better than" a policy on this trace only if its p95 is lower AND the
paired 50-request block interval of the p95 difference excludes zero;
otherwise "indistinguishable" (or "worse" if higher with an interval above 0).
Works for the CPU series (baselines and candidates in two directories) and for
dispatch_fleet.py series (one directory): pass every directory that holds
policy results with --run-dir.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from frozen_eval_report import load_run
from online_experiment import write_json
from paired_trace_uncertainty import compare
from workload_baselines import latency_metrics

CANDIDATE = "ep-capability"


def pct(values, q):
    return float(np.percentile(values, q)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--policies", nargs="+", required=True)
    parser.add_argument("--split-at", type=int, help="Also report before/after this index (join/leave)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate", default=CANDIDATE, help="Policy whose verdicts are reported (default ep-capability)")
    a = parser.parse_args()
    plan = json.loads(a.plan.read_text(encoding="utf-8"))
    runs, metrics = {}, {}
    for policy in a.policies:
        folders = [d / policy for d in a.run_dir if (d / policy / "result.json").exists()]
        if len(folders) != 1:
            raise ValueError(f"{policy}: expected exactly one completed result, found {len(folders)}")
        rows, overall = load_run(folders[0], policy, plan)
        if overall["successful"] != len(plan["requests"]):
            raise ValueError(f"{policy}: only {overall['successful']} successful requests")
        runs[policy] = rows
        decision = [r["router_decision_s"] for r in rows if r.get("router_decision_s") is not None]
        dispatch = [r["router_dispatch_s"] for r in rows if r.get("router_dispatch_s") is not None]
        metrics[policy] = {"overall": overall,
                           "router_decision_s": {"p50": pct(decision, 50), "p95": pct(decision, 95),
                                                 "max": max(decision) if decision else None},
                           "router_dispatch_s": {"p50": pct(dispatch, 50), "p95": pct(dispatch, 95)}}
        if a.split_at is not None:
            metrics[policy]["before"] = latency_metrics(rows[:a.split_at], 25.)
            metrics[policy]["after"] = latency_metrics(rows[a.split_at:], 25.)
    verdicts = {}
    cand = a.candidate
    if cand in runs:
        for ref in a.policies:
            if ref == cand:
                continue
            result = compare(runs[ref], runs[cand])
            low, high = result["blocks"]["50"]["descriptive_95_interval_s"]
            diff = result["observed_p95_difference_s"]
            verdict = ("better" if diff < 0 and high < 0 else
                       "worse" if diff > 0 and low > 0 else "indistinguishable")
            verdicts[ref] = {"p95_difference_s": diff,
                             "p95_change_pct": 100 * diff / metrics[ref]["overall"]["turnaround_s"]["p95"],
                             "block50_interval_s": [low, high], "verdict": verdict}
    out = {"protocol": "PHYSICAL_EP_PROTOCOL.md", "plan_sha256": hashlib.sha256(a.plan.read_bytes()).hexdigest(), "metrics": metrics, "ep_verdicts": verdicts}
    write_json(a.out, out)
    print("| policy | p95 s | p99 s | mean s | SLO | decision p95 ms |")
    print("|---|---|---|---|---|---|")
    for p in a.policies:
        o = metrics[p]["overall"]
        t = o["turnaround_s"]
        dp = metrics[p]["router_decision_s"]["p95"]
        print(f"| {p} | {t['p95']:.2f} | {t['p99']:.2f} | {t['mean']:.2f} | {o['deadline_fraction']:.3f} | "
              f"{1000 * dp:.3f} |" if dp is not None else f"| {p} | {t['p95']:.2f} | | | | |")
    for ref, v in verdicts.items():
        print(f"{cand} vs {ref}: {v['p95_change_pct']:+.2f}% p95, block-50 interval "
              f"[{v['block50_interval_s'][0]:.2f}, {v['block50_interval_s'][1]:.2f}] s -> {v['verdict']}")


if __name__ == "__main__":
    main()
