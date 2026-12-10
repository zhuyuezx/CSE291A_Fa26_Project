"""Hardware replication (2026-12-08/09): recorded runs next to replicated runs of the same frozen plans.

Every run is loaded with ros.analysis.runs.load_run, which checks it against its frozen plan (same
request ids, order and arrival times). For each fleet the script prints the five latency metrics of
each run, RO-S's p95 change against each ECT run with the paired 50-request block bootstrap
(ros.analysis.stats.compare), and how often a request served by the same device in a recorded and a
replicated run produced the same number of output tokens. See results/replication/README.md.

usage (from Phase2/): python -m ros.analysis.replication
"""

import json
from pathlib import Path

from ros.analysis.runs import latency_metrics, load_run
from ros.analysis.stats import compare

PHASE2 = Path(__file__).resolve().parents[2]
REC, REP = PHASE2 / "results" / "physical", PHASE2 / "results" / "replication"

# (title, plan, [(label, run folder, policy)], [(ECT label, RO-S label)])
SETTINGS = [
    ("CPU fleet (C1, C2, C3), trace 1", "cpu-chat", [
        ("ECT, recorded (earlier day)", REC / "cpu-fleet/fixed/ect", "ect"),
        ("ECT, recorded (same day as RO-S)", REC / "cpu-fleet/fixed-sameday/ect", "ect"),
        ("ECT, replication", REP / "cpu-fleet/trace1/ect", "ect"),
        ("RO-S, recorded", REC / "cpu-fleet/fixed/ro-s", "ro-s"),
        ("RO-S, replication", REP / "cpu-fleet/trace1/ro-s", "ro-s")],
     [("ECT, recorded (earlier day)", "RO-S, recorded"), ("ECT, recorded (same day as RO-S)", "RO-S, recorded"),
      ("ECT, replication", "RO-S, replication")]),
    ("Mixed fleet (T4, C2, C3), trace 2; replication with the embedding server on the serving T4",
     "mixed-trace2", [
        ("ECT, recorded", REC / "mixed-fleet/fixed-trace2/ect", "ect"),
        ("ECT, replication", REP / "mixed-fleet/trace2-embed-on-T4/ect", "ect"),
        ("RO-S, recorded", REC / "mixed-fleet/fixed-trace2/ro-s", "ro-s"),
        ("RO-S, replication", REP / "mixed-fleet/trace2-embed-on-T4/ro-s", "ro-s")],
     [("ECT, recorded", "RO-S, recorded"), ("ECT, replication", "RO-S, replication")]),
    ("Excluded: CPU trace 1 while another session replayed CPU trace 2 on the same workers", "cpu-chat", [
        ("ECT", REP / "excluded/cpu-trace1-collision/ect", "ect"),
        ("RO-S", REP / "excluded/cpu-trace1-collision/ro-s", "ro-s")], []),
    ("Excluded: CPU trace 1 ECT while C3's host decoded 27% slower", "cpu-chat", [
        ("ECT", REP / "excluded/cpu-trace1-slow-C3/ect", "ect")], []),
]


def length_agreement(a, b):
    """(requests served by the same device in both runs, of which identical output length)."""
    other = {r["workload"]: r for r in b if r["ok"]}
    same = [(r["output_tokens"], other[r["workload"]]["output_tokens"]) for r in a
            if r["ok"] and r["workload"] in other and other[r["workload"]].get("endpoint") == r.get("endpoint")]
    return len(same), sum(x == y for x, y in same)


def main():
    for title, plan_name, runs, pairs in SETTINGS:
        plan = json.loads((PHASE2 / "data" / "plans" / f"{plan_name}.json").read_text(encoding="utf-8"))
        rows = {label: load_run(folder, policy, plan)[0] for label, folder, policy in runs}
        print(f"\n### {title}\n")
        print("| Run | Successful | p50 (s) | p95 (s) | p99 (s) | Mean (s) | SLO |")
        print("|---|---|---|---|---|---|---|")
        for label, r in rows.items():
            m = latency_metrics(r, 25.)
            t = m["turnaround_s"]
            print(f"| {label} | {m['successful']} | {t['p50']:.1f} | {t['p95']:.1f} | {t['p99']:.1f} | "
                  f"{t['mean']:.1f} | {100 * m['deadline_fraction']:.1f}% |")
        for ect, ros in pairs:
            c = compare(rows[ect], rows[ros])
            low, high = c["blocks"]["50"]["descriptive_95_interval_s"]
            change = 100 * c["observed_p95_difference_s"] / latency_metrics(rows[ect], 25.)["turnaround_s"]["p95"]
            verdict = "separable" if high < 0 or low > 0 else "not separable"
            print(f"\nRO-S vs {ect}: p95 {change:+.1f}%, bootstrap interval [{low:.1f}, {high:.1f}] s ({verdict})")
        labels = list(rows)
        for policy in ("ECT", "RO-S"):
            recorded = [l for l in labels if l.startswith(policy + ", recorded")]
            replicated = [l for l in labels if l == policy + ", replication"]
            for rec in recorded[-1:]:
                for rep in replicated:
                    n, same = length_agreement(rows[rep], rows[rec])
                    print(f"{rep} vs {rec}: {same} of {n} requests served by the same device have identical output length")


if __name__ == "__main__":
    main()
