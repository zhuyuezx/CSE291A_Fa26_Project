"""How accurate must service prediction be to matter? Train-only diagnostic.

Replays the per-fold capability score and ECT with service estimates blended
geometrically toward the truth, est_a = actual^a * predicted^(1-a), for every
request (new and queued). Reports the log-service error and the p95 change
against the a=0 (current predictor) policy and against ECT, on the given cells.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import RATES, load_all, mixed_trace
import tail_capability_policy as cap

ALPHAS = (0., .25, .5, .75, 1.)
STATE = {}


def cell(job):
    if "samples" not in STATE:
        STATE.update(zip(("samples", "folds", "hardware", "metadata"), load_all(*job["paths"])))
    samples, folds, hardware, metadata = (STATE[k] for k in
                                          ("samples", "folds", "hardware", "metadata"))
    h, seed, rate, bursty = job["key"]
    held = folds[h]
    theta, target = np.asarray(job["model"]["weights"]), job["model"]["target_s"]
    prior = service_prior(set(samples) - held, metadata, samples, hardware, "ridge")
    trace = mixed_trace(held, metadata, 400, seed, rate, bursty)
    arrivals, estimate, actual, long_output = trace_data(
        held, seed, rate, bursty, metadata, hardware, prior, samples, trace=trace)
    caps = cap.capabilities(hardware)
    out = {"key": list(job["key"]), "ect": cap.replay((arrivals, estimate, actual, long_output, caps),
                                                     cap.BASE)}
    variants = [(f"{a}", np.exp(a * np.log(actual) + (1 - a) * np.log(estimate))) for a in ALPHAS]
    for name, oof in job.get("oof", {}).items():
        # Out-of-fold learned length predictions replace the ridge length only.
        est = np.asarray([[metadata[r.workload]["prompt_tokens"] / hardware[w]["prefill_tps"] +
                           min(metadata[r.workload]["max_tokens"], max(1., np.expm1(oof[r.workload])))
                           / hardware[w]["decode_tps"] + hardware[w]["health_rtt_s"]
                           for w in ("C1", "C2", "C3")] for r in trace])
        variants.append((name, est))
    for a, est in variants:
        pf = (arrivals, est, actual, long_output, caps)
        out[f"cap_{a}"] = cap.replay(pf, theta, target)
        out[f"ect_{a}"] = cap.replay(pf, cap.BASE)
        out[f"logerr_{a}"] = float(np.mean(np.abs(np.log(est) - np.log(actual))))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "models", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[907, 919])
    parser.add_argument("--oof", type=Path, action="append", default=[],
                        help="name=path to a JSON with predictions_log1p (out-of-fold)")
    a = parser.parse_args()
    oof = {}
    for spec in a.oof:
        name, path = str(spec).split("=", 1)
        oof[name] = json.loads(Path(path).read_text(encoding="utf-8"))["predictions_log1p"]
    fitted = json.loads(a.models.read_text(encoding="utf-8"))["folds"]
    paths = (a.old_measurements, a.new_plan, a.new_root, a.data)
    jobs = [{"paths": paths, "key": (h, s, r, b), "model": fitted[h]["models"]["cap_tauinf"],
             "oof": oof}
            for h in range(4) for s in a.seeds for r in RATES for b in (False, True)]
    with ProcessPoolExecutor(15) as pool:
        rows = list(pool.map(cell, jobs))
    summary = {}
    for al in list(ALPHAS) + list(oof):
        vs_cap = [100 * (r[f"cap_{al}"]["p95_s"] / r["cap_0.0"]["p95_s"] - 1) for r in rows]
        vs_ect = [100 * (r[f"cap_{al}"]["p95_s"] / r["ect"]["p95_s"] - 1) for r in rows]
        ect_vs = [100 * (r[f"ect_{al}"]["p95_s"] / r["ect"]["p95_s"] - 1) for r in rows]
        summary[str(al)] = {"mean_abs_log_service_error": round(float(np.mean([r[f"logerr_{al}"] for r in rows])), 3),
                            "cap_vs_current_cap_pct": (round(median(vs_cap), 2), sum(x > 0 for x in vs_cap)),
                            "cap_vs_ect_pct": round(median(vs_ect), 2),
                            "ect_with_this_info_vs_ect_pct": round(median(ect_vs), 2)}
    write_json(a.out, {"interpretation": "Train-only; blended estimates are synthetic accuracy levels",
                       "summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
