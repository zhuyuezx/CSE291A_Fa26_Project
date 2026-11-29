"""Post hoc, train-only test of refitting the capability scorer for output risk.

The original physical test is never read. For each outer fold, both the
service prior and route weights are fitted without that fold's request IDs.
The quantile is fixed at 0.8 from the earlier train-only service screen.
This is exploratory and requires a fresh independent physical test.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from quantile_service_development import class_quantiles, changed_service
from representative_tail_screen import (RATES, SEEDS, baseline_goodserve,
                                        load_all, mixed_trace)
from tail_capability_policy import BASE, capabilities, fit, replay


Q = .8


def with_quantile(trace, frame, metadata, hardware, length_model, quantiles,
                  capability):
    arrivals, estimate, actual, long_output = frame
    adjusted = changed_service(trace, estimate, metadata, hardware,
                               length_model, quantiles, Q)
    return ((arrivals, estimate, actual, long_output, capability),
            (arrivals, adjusted, actual, long_output, capability),
            (arrivals, adjusted, actual, long_output))


def develop(old_root, new_plan, new_root, data, crossfold_path,
            candidates=30, outer_limit=4):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data, 666)
    old = json.loads(crossfold_path.read_text(encoding="utf-8"))
    if (len(samples) != 1000 or old["measured_train_ids"] != 1000 or
            not old["capability_features"] or len(old["folds"]) != 4 or
            not 1 <= outer_limit <= 4):
        raise ValueError("The matched training folds or prior are invalid")
    cap = capabilities(hardware)
    rows = []
    fits = []
    for outer_index, held in enumerate(folds[:outer_limit]):
        fitted_ids = set(samples) - held
        training, references = [], []
        for inner_index, inner in enumerate(folds):
            if inner_index == outer_index:
                continue
            calibration = fitted_ids - inner
            length_model = service_prior(calibration, metadata, samples,
                                         hardware, "ridge")
            quantiles = class_quantiles(calibration, samples, metadata)
            for seed in SEEDS:
                for rate in RATES:
                    for bursty in (False, True):
                        trace = mixed_trace(inner, metadata, 400, seed,
                                            rate, bursty)
                        frame = trace_data(inner, seed, rate, bursty, metadata,
                                           hardware, length_model, samples,
                                           trace=trace)
                        _, adjusted, adjusted_baseline = with_quantile(
                            trace, frame, metadata, hardware, length_model,
                            quantiles, cap)
                        ect = replay(adjusted, BASE)
                        goodserve = baseline_goodserve(trace, adjusted_baseline,
                                                       hardware)
                        training.append(adjusted)
                        references.append(min((ect, goodserve),
                                              key=lambda row: row["p95_s"]))
        model = fit(training, references,
                    np.random.default_rng(2601126 + outer_index), candidates,
                    stable=True)
        fits.append({"outer_fold": outer_index, "model": model,
                     "training_trace_count": len(training)})
        length_model = service_prior(fitted_ids, metadata, samples,
                                     hardware, "ridge")
        quantiles = class_quantiles(fitted_ids, samples, metadata)
        original = old["folds"][outer_index]["model"]
        old_weights = np.asarray(original["weights"])
        new_weights = np.asarray(model["weights"])
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, 1000, seed,
                                        rate, bursty)
                    frame = trace_data(held, seed, rate, bursty, metadata,
                                       hardware, length_model, samples,
                                       trace=trace)
                    standard, adjusted, _ = with_quantile(
                        trace, frame, metadata, hardware, length_model,
                        quantiles, cap)
                    rows.append({
                        "outer_fold": outer_index, "seed": seed,
                        "rate": rate,
                        "pattern": "bursty" if bursty else "steady",
                        "outcomes": {
                            "ect_original": replay(standard, BASE),
                            "ect_quantile": replay(adjusted, BASE),
                            "old_score_original": replay(
                                standard, old_weights, original["target_s"]),
                            "old_score_quantile": replay(
                                adjusted, old_weights, original["target_s"]),
                            "refit_score_quantile": replay(
                                adjusted, new_weights, model["target_s"]),
                        },
                    })
    target = [row for row in rows if row["rate"] == .18 and
              row["pattern"] == "bursty"]
    policies = tuple(rows[0]["outcomes"])
    summary = {
        policy: {
            "all_mean_p95_s": mean(row["outcomes"][policy]["p95_s"]
                                  for row in rows),
            "target_mean_p95_s": mean(row["outcomes"][policy]["p95_s"]
                                     for row in target),
            "target_median_p95_s": median(row["outcomes"][policy]["p95_s"]
                                       for row in target),
            "target_mean_p99_s": mean(row["outcomes"][policy]["p99_s"]
                                     for row in target),
            "target_mean_slo_fraction": mean(
                row["outcomes"][policy]["slo_fraction"] for row in target),
        } for policy in policies
    }
    reference = "old_score_quantile"
    summary["refit_score_quantile"]["p95_regressions_vs_old_score_quantile"] = sum(
        row["outcomes"]["refit_score_quantile"]["p95_s"] >
        row["outcomes"][reference]["p95_s"] for row in rows)
    return {"interpretation": "Post hoc, cross-fitted training-only repeated-prompt simulation; no independent physical evidence",
            "measured_train_ids": len(samples), "outer_folds": outer_limit,
            "candidates_per_fit": candidates,
            "quantile": Q, "training_trace_requests": 400,
            "evaluation_trace_requests": 1000,
            "fits": fits, "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "crossfold", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--outer-limit", type=int, default=4)
    args = parser.parse_args()
    result = develop(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.crossfold, args.candidates,
                     args.outer_limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(result["summary"])
