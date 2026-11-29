"""Train-only simulation of frozen EP on another 3-device fleet (GPU or mixed).

Nothing is refitted. The fold-specific capability weights (fitted on the CPU
training traces), the out-of-fold embedding length predictions, and the
fixed-fleet replay code are the ones used for the CPU gate. Only the
per-device service times change: each named device's measurements of the
same 1,000 training IDs are mapped onto the simulator's three device slots.
Device names are labels in the simulator, so the slot mapping changes no
logic. Arrival rates are scaled so the fleet's offered load matches the CPU
fleet at 0.14/0.18/0.23 requests/s (capacity = sum over devices of
1 / mean training service time).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

import numpy as np

from online_experiment import write_json
from progress_backlog import progress_replay
from progress_backlog_development import _build_keys
from representative_tail_screen import RATES, baseline_goodserve, load_all
import tail_capability_policy as cap

SLOTS = ("C1", "C2", "C3")
STATE = {}


def journal(path):
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if line.strip():
            row = json.loads(line)
            if row.get("ok"):
                rows[row["workload"]] = row
    return rows


def measured_hardware(rows):
    usable = [r for r in rows.values() if r["output_tokens"] >= 16 and r["prefill_ms"] > 0 and r["decode_ms"] > 0]
    return {"prefill_tps": median(1000 * r["prompt_tokens"] / r["prefill_ms"] for r in usable),
            "decode_tps": median(1000 * r["output_tokens"] / r["decode_ms"] for r in usable),
            "health_rtt_s": .002}   # same-VPC health round trip, as for the CPU anchors


def service(row, length):
    return (row["prefill_ms"] + row["decode_ms"] * length / max(1, row["output_tokens"])) / 1000


def fleet_capacity(samples, hardware, slots):
    total = 0.
    for w in slots:
        mean = np.mean([service(s[w], median(x["output_tokens"] for x in s.values())) + hardware[w]["health_rtt_s"]
                        for s in samples.values()])
        total += 1. / mean
    return total


def build_state(args):
    old, folds, cpu_hw, metadata = load_all(*args.cpu_paths)
    devices = []
    for spec in args.device:
        name, source = spec.split("=", 1)
        devices.append((name, source))
    samples, hardware = {}, {}
    for slot, (name, source) in zip(SLOTS, devices):
        if source.startswith("cpu:"):
            cpu = source[4:]
            hardware[slot] = cpu_hw[cpu]
            for key in old:
                samples.setdefault(key, {})[slot] = old[key][cpu]
        else:
            rows = journal(source)
            missing = set(old) - set(rows)
            if missing:
                raise ValueError(f"{name} lacks {len(missing)} of the training IDs")
            hardware[slot] = measured_hardware(rows)
            for key in old:
                samples.setdefault(key, {})[slot] = rows[key]
    cpu_capacity = fleet_capacity(old, cpu_hw, SLOTS)
    capacity = fleet_capacity(samples, hardware, SLOTS)
    return samples, folds, hardware, metadata, capacity / cpu_capacity, devices


def cell(job):
    if "samples" not in STATE:
        s, f, h, m, scale, _ = build_state(job["args"])
        STATE.update(samples=s, folds=f, hardware=h, metadata=m, scale=scale)
    hardware, metadata = STATE["hardware"], STATE["metadata"]
    h, seed, rate, bursty = job["key"]
    held = STATE["folds"][h]
    theta, target = np.asarray(job["model"]["weights"]), job["model"]["target_s"]
    trace, frame, pf, extra = _build_keys(STATE, held, held, seed, rate * STATE["scale"], bursty, 400)
    arrivals, estimate, actual, long_output, caps = pf
    oof = job["oof"]
    emb_len = np.asarray([min(metadata[r.workload]["max_tokens"], max(1., float(np.expm1(oof[r.workload]))))
                          for r in trace])
    emb_est = np.asarray([[metadata[r.workload]["prompt_tokens"] / hardware[w]["prefill_tps"] +
                           emb_len[i] / hardware[w]["decode_tps"] + hardware[w]["health_rtt_s"]
                           for w in SLOTS] for i, r in enumerate(trace)])
    emb_pf = (arrivals, emb_est, actual, long_output, caps)
    emb_extra = (*extra[:7], emb_len)
    return {"key": list(job["key"]),
            "ect": cap.replay(pf, cap.BASE),
            "goodserve": baseline_goodserve(trace, frame, hardware),
            "cap_tauinf": cap.replay(pf, theta, target),
            "EP": progress_replay(emb_pf, theta, target, emb_extra, "progress"),
            "ect_EP": progress_replay(emb_pf, cap.BASE, 50., emb_extra, "progress")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "oof", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", action="append", required=True,
                        help="NAME=journal.jsonl or NAME=cpu:C1; exactly three, mapped to slots in order")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1009, 1013])
    a = parser.parse_args()
    if len(a.device) != 3:
        raise ValueError("The fixed-fleet simulator has exactly three device slots")
    a.cpu_paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    samples, _, hardware, _, scale, devices = build_state(a)
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    oof = json.loads(a.oof.read_text(encoding="utf-8"))["predictions_log1p"]
    jobs = [{"args": a, "key": (h, s, r, b), "model": fitted[h]["models"]["cap_tauinf"], "oof": oof}
            for h in range(4) for s in a.seeds for r in RATES for b in (False, True)]
    with ProcessPoolExecutor(15) as pool:
        rows = list(pool.map(cell, jobs))
    summary = {}
    for cand in ("EP", "cap_tauinf", "ect_EP"):
        for ref in ("ect", "goodserve", "cap_tauinf", "ect_EP"):
            if cand == ref:
                continue
            ch = [100 * (r[cand]["p95_s"] / r[ref]["p95_s"] - 1) for r in rows]
            summary[f"{cand}_vs_{ref}"] = (round(median(ch), 2), sum(c > 0 for c in ch))
    tgt = [r for r in rows if r["key"][2] == .18 and r["key"][3]]
    for name in ("EP", "cap_tauinf", "ect", "ect_EP", "goodserve"):
        summary[f"target_{name}"] = {m: round(float(np.mean([r[name][m] for r in tgt])), 3)
                                     for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}
    e, c = summary["target_EP"], summary["target_cap_tauinf"]
    gate = {"item1_vs_external": all(summary[f"EP_vs_{r}"][0] <= -3 and summary[f"EP_vs_{r}"][1] <= 12
                                     for r in ("ect", "goodserve")),
            "item2_vs_ect_EP": summary["EP_vs_ect_EP"][0] <= -1.5 and summary["EP_vs_ect_EP"][1] <= 16,
            "item3_no_major_loss": e["p99_s"] <= 1.03 * c["p99_s"] and e["mean_s"] <= 1.03 * c["mean_s"]
                                   and e["slo_fraction"] >= c["slo_fraction"] - .02}
    gate["pass"] = all(gate.values())
    i, t = summary["target_ect_EP"], summary["target_ect"]
    epi = {"item1_vs_external": all(summary[f"ect_EP_vs_{r}"][0] <= -3 and summary[f"ect_EP_vs_{r}"][1] <= 12
                                    for r in ("ect", "goodserve")),
           "item2_no_major_loss_vs_ect": i["p99_s"] <= 1.03 * t["p99_s"] and i["mean_s"] <= 1.03 * t["mean_s"]
                                         and i["slo_fraction"] >= t["slo_fraction"] - .02}
    epi["pass"] = all(epi.values())
    out = {"gate": "FLEET_TRANSFER_GATE.md", "devices": devices, "seeds": a.seeds,
           "hardware_slots": hardware, "rate_scale_vs_cpu": scale,
           "rates": [r * scale for r in RATES], "summary": summary, "gate_items": gate, "epi_gate_items": epi, "rows": rows}
    out = json.loads(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    write_json(a.out, out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
