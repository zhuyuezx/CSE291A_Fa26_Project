"""Golden-gap search (golden_gap.cell_job, unchanged) on a slot-mapped fleet.

Device slots and load-matched arrival rates follow fleet_sim_gate.py. This
measures how much p95 headroom over ECT a hindsight schedule has on that
fleet, i.e. whether a better router can matter there at all.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

import numpy as np

import fleet_sim_gate
import golden_gap
from online_experiment import write_json
from representative_tail_screen import RATES


def init(args):
    s, f, h, m, _, _ = fleet_sim_gate.build_state(args)
    golden_gap.STATE.update(samples=s, folds=f, hardware=h, metadata=m)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", action="append", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1009, 1013])
    parser.add_argument("--iterations", type=int, default=6000)
    a = parser.parse_args()
    a.cpu_paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    _, _, hardware, _, scale, devices = fleet_sim_gate.build_state(a)
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    jobs = [{"paths": None, "fold": h, "seed": s, "rate": r * scale, "bursty": b,
             "model": fitted[h]["models"]["cap_tauinf"], "iterations": a.iterations, "save_routes": False}
            for h in range(4) for s in a.seeds for r in RATES for b in (False, True)]
    with ProcessPoolExecutor(15, initializer=init, initargs=(a,)) as pool:
        rows = list(pool.map(golden_gap.cell_job, jobs))
    summary = {}
    for name in ("lower_bound", "golden_unconstrained", "golden_guarded", "cap_oracle", "cap", "goodserve", "ect"):
        change = [100 * (r[name]["p95_s"] / r["ect"]["p95_s"] - 1) for r in rows]
        summary[name] = {"median_p95_vs_ect_pct": round(median(change), 2),
                         "mean_p95_s": round(float(np.mean([r[name]["p95_s"] for r in rows])), 2)}
    for name in ("cap", "cap_oracle", "goodserve"):
        closure = [(r["ect"]["p95_s"] - r[name]["p95_s"]) / gap for r in rows
                   if (gap := r["ect"]["p95_s"] - r["golden_guarded"]["p95_s"]) > 1e-6]
        summary[name]["median_guarded_gap_closed"] = round(median(closure), 3) if closure else None
    conv = [100 * (r["golden_guarded"]["p95_s"] / r["golden_guarded_half_budget_p95_s"] - 1) for r in rows]
    summary["search_convergence_guarded_median_pct_from_doubling"] = round(median(conv), 3)
    out = {"devices": devices, "hardware_slots": hardware, "rate_scale_vs_cpu": scale,
           "seeds": a.seeds, "summary": summary, "rows": rows}
    out = json.loads(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    write_json(a.out, out)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
