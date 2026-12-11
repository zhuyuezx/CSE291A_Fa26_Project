"""Data behind the report's Figures 2 and 3, recomputed from the raw request logs.

Figure 2: GPU fleet, L4B leaves or joins at request 500 (trace 1): mean latency of the last 100
          requests, by arrival order, every 50 requests.
Figure 3: GPU fleet, traces 1 and 2 pooled: (a) share of requests slower than t, on a log grid;
          (b) mean latency by output length (<=64, 65-256, >256 tokens).

Prints pgfplots coordinates and writes them as JSON.

usage: python -m ros.analysis.figures [--out results/figures.json]
"""

import argparse
from pathlib import Path

import numpy as np

from ros.analysis.main_table import PHASE2, rows_for
from ros.common import write_json

CHURN = {"leave": [("gpu-trace1", "gpu-fleet/leave-L4B")], "join": [("gpu-trace1", "gpu-fleet/join-L4B")]}
POOLED = [("gpu-trace1", "gpu-fleet/fixed-trace1"), ("gpu-trace2", "gpu-fleet/fixed-trace2")]
GRID = [10 ** (0.7 + 0.05 * k) for k in range(31)]        # 5.0 s ... 158.5 s
BINS = {"<=64": (0, 64), "65-256": (65, 256), ">256": (257, None)}


def latencies(rows):
    return np.array([r["turnaround_s"] for r in rows if r["ok"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PHASE2 / "results" / "figures.json")
    a = parser.parse_args()
    out = {"churn": {}, "ccdf": {}, "by_length": {}}
    for event, traces in CHURN.items():
        for p in ("goodserve", "ect", "ro-s"):
            t = [r["turnaround_s"] for r in rows_for(traces, p)]
            out["churn"][f"{event}/{p}"] = [(i, float(np.mean(t[i - 100:i]))) for i in range(100, len(t) + 1, 50)]
    for p in ("goodserve", "ect", "ro-g", "ro-s"):
        rows = rows_for(POOLED, p)
        t = latencies(rows)
        out["ccdf"][p] = [(x, float(np.mean(t > x))) for x in GRID if np.mean(t > x) > 0]
        n = np.array([r["output_tokens"] for r in rows if r["ok"]])
        out["by_length"][p] = {b: float(t[(n >= lo) & ((n <= hi) if hi else True)].mean())
                               for b, (lo, hi) in BINS.items()}
    write_json(a.out, out)
    for name, series in (*out["churn"].items(), *out["ccdf"].items()):
        fmt = "({:.0f},{:.1f})" if "/" in name else "({:.1f},{:.4f})"
        print(f"{name}: " + " ".join(fmt.format(x, y) for x, y in series))
    for p, bins in out["by_length"].items():
        print(f"{p} by output length: " + ", ".join(f"{b} {v:.1f}" for b, v in bins.items()))


if __name__ == "__main__":
    main()
