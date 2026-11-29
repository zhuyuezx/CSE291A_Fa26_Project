"""Evaluate EMBED_PREDICTOR_GATE.md on fresh seeds (train-only simulation)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import RATES, baseline_goodserve, load_all, mixed_trace
import tail_capability_policy as cap

STATE = {}
WORKERS = ("C1", "C2", "C3")


def cell(job):
    if "samples" not in STATE:
        STATE.update(zip(("samples", "folds", "hardware", "metadata"), load_all(*job["paths"])))
    samples, folds, hardware, metadata = (STATE[k] for k in ("samples", "folds", "hardware", "metadata"))
    h, seed, rate, bursty = job["key"]
    held = folds[h]
    theta, target = np.asarray(job["model"]["weights"]), job["model"]["target_s"]
    prior = service_prior(set(samples) - held, metadata, samples, hardware, "ridge")
    trace = mixed_trace(held, metadata, 400, seed, rate, bursty)
    frame = trace_data(held, seed, rate, bursty, metadata, hardware, prior, samples, trace=trace)
    arrivals, estimate, actual, long_output = frame
    caps = cap.capabilities(hardware)
    oof = job["oof"]
    emb_est = np.asarray([[metadata[r.workload]["prompt_tokens"] / hardware[w]["prefill_tps"] +
                           min(metadata[r.workload]["max_tokens"], max(1., np.expm1(oof[r.workload])))
                           / hardware[w]["decode_tps"] + hardware[w]["health_rtt_s"] for w in WORKERS]
                          for r in trace])
    ridge_pf = (arrivals, estimate, actual, long_output, caps)
    emb_pf = (arrivals, emb_est, actual, long_output, caps)
    return {"key": list(job["key"]),
            "ect": cap.replay(ridge_pf, cap.BASE),
            "goodserve": baseline_goodserve(trace, frame, hardware),
            "cap_tauinf": cap.replay(ridge_pf, theta, target),
            "ect_embed": cap.replay(emb_pf, cap.BASE),
            "E": cap.replay(emb_pf, theta, target)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "oof", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[967, 971])
    a = parser.parse_args()
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    oof = json.loads(a.oof.read_text(encoding="utf-8"))["predictions_log1p"]
    paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    jobs = [{"paths": paths, "key": (h, s, r, b), "model": fitted[h]["models"]["cap_tauinf"], "oof": oof}
            for h in range(4) for s in a.seeds for r in RATES for b in (False, True)]
    with ProcessPoolExecutor(15) as pool:
        rows = list(pool.map(cell, jobs))
    summary = {}
    for ref in ("ect", "goodserve", "cap_tauinf", "ect_embed"):
        ch = [100 * (r["E"]["p95_s"] / r[ref]["p95_s"] - 1) for r in rows]
        summary[f"E_vs_{ref}"] = (round(median(ch), 2), sum(c > 0 for c in ch))
    tgt = [r for r in rows if r["key"][2] == .18 and r["key"][3]]
    for name in ("E", "cap_tauinf", "ect", "ect_embed"):
        summary[f"target_{name}"] = {m: round(float(np.mean([r[name][m] for r in tgt])), 3)
                                     for m in ("p95_s", "p99_s", "mean_s", "slo_fraction")}
    e, c = summary["target_E"], summary["target_cap_tauinf"]
    gate = {
        "item1": all(summary[f"E_vs_{r}"][0] <= -3 and summary[f"E_vs_{r}"][1] <= 12
                     for r in ("ect", "goodserve", "cap_tauinf")),
        "item2": summary["E_vs_ect_embed"][0] <= -1.5 and summary["E_vs_ect_embed"][1] <= 16,
        "item3": e["p99_s"] <= 1.03 * c["p99_s"] and e["mean_s"] <= 1.03 * c["mean_s"]
                 and e["slo_fraction"] >= c["slo_fraction"] - .02}
    gate["pass"] = all(gate.values())
    write_json(a.out, {"gate": "EMBED_PREDICTOR_GATE.md", "seeds": a.seeds, "summary": summary,
                       "gate_items": gate, "rows": rows})
    print(json.dumps({"summary": summary, "gate_items": gate}, indent=1))


if __name__ == "__main__":
    main()
