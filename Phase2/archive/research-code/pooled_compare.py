"""Pooled paired-block comparison over several traces (UNIFIED_GATE.md, second GPU trace protocol).

Each --trace is PLAN:RUNDIR[,RUNDIR...]. For every policy the rows of all traces
are concatenated in the given order, then paired_trace_uncertainty.compare is
applied (block 50). Blocks may wrap across a trace boundary.
"""

import argparse
import json
from pathlib import Path

from frozen_eval_report import load_run
from paired_trace_uncertainty import compare
from workload_baselines import latency_metrics


def rows_for(plan_path, run_dirs, policy):
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    folders = [Path(d) / policy for d in run_dirs if (Path(d) / policy / "result.json").exists()]
    if len(folders) != 1:
        raise ValueError(f"{policy} in {run_dirs}: expected one completed result, found {len(folders)}")
    rows, overall = load_run(folders[0], policy, plan)
    if overall["successful"] != len(plan["requests"]):
        raise ValueError(f"{policy}: incomplete run")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="append", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--references", nargs="+", required=True)
    a = parser.parse_args()
    traces = [(t.split(":", 1)[0], t.split(":", 1)[1].split(",")) for t in a.trace]
    pooled = {p: sum((rows_for(plan, dirs, p) for plan, dirs in traces), []) for p in [a.candidate, *a.references]}
    for p, rows in pooled.items():
        m = latency_metrics(rows, 25.)
        print(f"{p}: pooled n={len(rows)} p95 {m['turnaround_s']['p95']:.2f} p99 {m['turnaround_s']['p99']:.2f} "
              f"mean {m['turnaround_s']['mean']:.2f} SLO {m['deadline_fraction']:.3f}")
    for ref in a.references:
        r = compare(pooled[ref], pooled[a.candidate])
        low, high = r["blocks"]["50"]["descriptive_95_interval_s"]
        diff = r["observed_p95_difference_s"]
        base = latency_metrics(pooled[ref], 25.)["turnaround_s"]["p95"]
        verdict = "better" if diff < 0 and high < 0 else "worse" if diff > 0 and low > 0 else "indistinguishable"
        print(f"{a.candidate} vs {ref}: {100 * diff / base:+.2f}% pooled p95, block-50 [{low:.2f}, {high:.2f}] s -> {verdict}")


if __name__ == "__main__":
    main()
