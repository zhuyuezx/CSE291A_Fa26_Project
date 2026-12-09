"""Latency when the fastest device is idle and when it is busy, on the fixed physical fleets.

A request finds the fastest device busy if another request routed there arrived before it and had
not finished. Each request is classified by the ECT run of the same trace, so every policy is
compared on the same two request sets (the device's state differs slightly from policy to policy).

usage: python -m ros.analysis.fast_device [--out results/fast-device.json]
"""

import argparse
import math
from pathlib import Path

from ros.analysis.main_table import METHODS, SETTINGS, rows_for
from ros.common import write_json

PHASE2 = Path(__file__).resolve().parents[2]
CASES = {"cpu_fixed": "C3", "gpu_fixed_pooled": "T4", "mixed_fixed_pooled": "T4", "six_fixed_pooled": "T4"}


def busy_flags(rows, device):
    spans = [(r["arrival_s"], r["arrival_s"] + r["turnaround_s"], r["request_id"])
             for r in rows if r.get("endpoint") == device]
    return [any(a <= r["arrival_s"] < b and k != r["request_id"] for a, b, k in spans) for r in rows]


def p95(values):
    values = sorted(values)
    return values[math.ceil(.95 * len(values)) - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PHASE2 / "results" / "fast-device.json")
    a = parser.parse_args()
    out = {}
    for key, label, traces, _ in SETTINGS:
        if key not in CASES:
            continue
        device = CASES[key]
        busy = [f for t in traces for f in busy_flags(rows_for([t], "ect"), device)]
        entry = {"label": label, "device": device, "idle_share": 1 - sum(busy) / len(busy), "methods": {}}
        for p, name in METHODS:
            rows = rows_for(traces, p)
            if rows is None:
                continue
            entry["methods"][p] = {"name": name, **{
                state: {"p95_s": p95(v), "mean_s": sum(v) / len(v), "requests": len(v)}
                for state, v in (("idle", [r["turnaround_s"] for r, b in zip(rows, busy) if not b]),
                                 ("busy", [r["turnaround_s"] for r, b in zip(rows, busy) if b]))}}
        out[key] = entry
    write_json(a.out, out)
    for key, e in out.items():
        print(f"\n### {e['label']}: {e['device']} idle for {100 * e['idle_share']:.0f}% of arrivals (ECT run)")
        for r in e["methods"].values():
            print(f"  {r['name']:14s} idle p95 {r['idle']['p95_s']:6.1f} mean {r['idle']['mean_s']:5.1f} | "
                  f"busy p95 {r['busy']['p95_s']:6.1f} mean {r['busy']['mean_s']:5.1f}")


if __name__ == "__main__":
    main()
