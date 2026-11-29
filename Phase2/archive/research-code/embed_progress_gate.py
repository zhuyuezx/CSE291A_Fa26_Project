"""Evaluate candidate EP (embedding estimates + progress-aware running job).

See EMBED_PREDICTOR_GATE.md ("Next prespecified candidate: EP"). Train-only
simulation on fresh seeds; out-of-fold embedding predictions only.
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

STATE = {}
WORKERS = ("C1", "C2", "C3")


def cell(job):
    if "samples" not in STATE:
        STATE.update(zip(("samples", "folds", "hardware", "metadata"), load_all(*job["paths"])))
    hardware, metadata = STATE["hardware"], STATE["metadata"]
    h, seed, rate, bursty = job["key"]
    held = STATE["folds"][h]
    theta, target = np.asarray(job["model"]["weights"]), job["model"]["target_s"]
    trace, frame, pf, extra = _build_keys(STATE, held, held, seed, rate, bursty, 400)
    arrivals, estimate, actual, long_output, caps = pf
    oof = job["oof"]
    emb_len = np.asarray([min(metadata[r.workload]["max_tokens"], max(1., float(np.expm1(oof[r.workload]))))
                          for r in trace])
    emb_est = np.asarray([[metadata[r.workload]["prompt_tokens"] / hardware[w]["prefill_tps"] +
                           emb_len[i] / hardware[w]["decode_tps"] + hardware[w]["health_rtt_s"]
                           for w in WORKERS] for i, r in enumerate(trace)])
    emb_pf = (arrivals, emb_est, actual, long_output, caps)
    emb_extra = (*extra[:7], emb_len)
    return {"key": list(job["key"]),
            "ect": cap.replay(pf, cap.BASE),
            "goodserve": baseline_goodserve(trace, frame, hardware),
            "cap_tauinf": cap.replay(pf, theta, target),
            "E": cap.replay(emb_pf, theta, target),
            "P0": progress_replay(pf, theta, target, extra, "progress"),
            "EP": progress_replay(emb_pf, theta, target, emb_extra, "progress"),
            "ect_EP": progress_replay(emb_pf, cap.BASE, 50., emb_extra, "progress")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "oof", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[983, 991])
    a = parser.parse_args()
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    oof = json.loads(a.oof.read_text(encoding="utf-8"))["predictions_log1p"]
    paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    jobs = [{"paths": paths, "key": (h, s, r, b), "model": fitted[h]["models"]["cap_tauinf"], "oof": oof}
            for h in range(4) for s in a.seeds for r in RATES for b in (False, True)]
    with ProcessPoolExecutor(15) as pool:
        rows = list(pool.map(cell, jobs))
    summary = {}
    for cand in ("EP", "E", "P0"):
        for ref in ("ect", "goodserve", "cap_tauinf", "ect_EP"):
            ch = [100 * (r[cand]["p95_s"] / r[ref]["p95_s"] - 1) for r in rows]
            summary[f"{cand}_vs_{ref}"] = (round(median(ch), 2), sum(c > 0 for c in ch))
    tgt = [r for r in rows if r["key"][2] == .18 and r["key"][3]]
    for name in ("EP", "E", "P0", "cap_tauinf", "ect", "ect_EP"):
        summary[f"target_{name}"] = {m: round(float(np.mean([r[name][m] for r in tgt])), 3)
                                     for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}
    e, c = summary["target_EP"], summary["target_cap_tauinf"]
    gate = {"item1": all(summary[f"EP_vs_{r}"][0] <= -3 and summary[f"EP_vs_{r}"][1] <= 12
                         for r in ("ect", "goodserve", "cap_tauinf")),
            "item2": summary["EP_vs_ect_EP"][0] <= -1.5 and summary["EP_vs_ect_EP"][1] <= 16,
            "item3": e["p99_s"] <= 1.03 * c["p99_s"] and e["mean_s"] <= 1.03 * c["mean_s"]
                     and e["slo_fraction"] >= c["slo_fraction"] - .02}
    gate["pass"] = all(gate.values())
    write_json(a.out, {"gate": "EMBED_PREDICTOR_GATE.md (candidate EP)", "seeds": a.seeds,
                       "summary": summary, "gate_items": gate, "rows": rows})
    print(json.dumps({"summary": {k: v for k, v in summary.items() if not k.startswith("target")},
                      "target_EP": e, "target_cap": c, "gate_items": gate}, indent=1))


if __name__ == "__main__":
    main()
