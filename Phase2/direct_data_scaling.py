"""Measure prior-data scaling on one fixed, training-only validation set.

The final 133 newly measured training IDs are withheld from every fit. The
largest fitting set therefore has 867 IDs, not the 1000 used for deployment.
No frozen final-test ID or outcome is inspected.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from dispatch_policy_learning import predicted, service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import (baseline_goodserve, load_all,
                                        mixed_trace)
from tail_shape_policy import BASE, fit, replay


WORKERS = ("C1", "C2", "C3")
BUDGETS = (0, 100, 300, 666)


def analyze(old_root, new_plan, new_root, data, output_mode="class-median",
            candidates=120):
    samples, _, hardware, metadata = load_all(old_root, new_plan, new_root,
                                              data, 666)
    plan = json.loads(new_plan.read_text(encoding="utf-8"))
    new_keys = [row["id"] for row in plan["new_requests"]]
    validation = set(new_keys[-133:])
    old_keys = set(samples) - set(new_keys)
    if len(validation) != 133 or len(old_keys) != 334:
        raise ValueError("Scaling requires the exact 334 + 666 measured pool")
    validation_plan_sha256 = hashlib.sha256(
        json.dumps(sorted(validation), separators=(",", ":")).encode()).hexdigest()
    reports = []
    for budget in BUDGETS:
        training_ids = old_keys | (set(new_keys[:budget]) - validation)
        assert not training_ids & validation
        prior = service_prior(training_ids, metadata, samples, hardware,
                              output_mode)
        training, references = [], []
        for seed in (811, 823):
            for rate in (.14, .18, .23):
                for bursty in (False, True):
                    trace = mixed_trace(training_ids, metadata, 400,
                                        seed, rate, bursty)
                    frame = trace_data(training_ids, seed, rate, bursty,
                                       metadata, hardware, prior, samples,
                                       trace=trace)
                    training.append(frame)
                    ect = replay(frame, BASE)
                    goodserve = baseline_goodserve(trace, frame, hardware)
                    references.append(min((ect, goodserve),
                                          key=lambda row: row["p95_s"]))
        fitted = fit(training, references,
                     np.random.default_rng(2601125), candidates,
                     stable=True)
        errors = []
        for key in validation:
            expected = predicted(metadata, hardware, prior, key)
            length = median(samples[key][w]["output_tokens"] for w in WORKERS)
            for worker in WORKERS:
                raw = samples[key][worker]
                actual = (raw["prefill_ms"] + raw["decode_ms"] *
                          length / raw["output_tokens"]) / 1000
                errors.append(abs(actual + hardware[worker]["health_rtt_s"] -
                                  expected[worker]))
        runs = []
        for seed in (811, 823):
            for rate in (.18, .23):
                for bursty in (False, True):
                    trace = mixed_trace(validation, metadata, 1000,
                                        seed, rate, bursty)
                    frame = trace_data(validation, seed, rate, bursty,
                                       metadata, hardware, prior, samples,
                                       trace=trace)
                    runs.append({"seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "ect": replay(frame, BASE),
                                 "goodserve": baseline_goodserve(trace, frame,
                                                                  hardware),
                                 "candidate": replay(frame,
                                                     np.asarray(fitted["weights"]),
                                                     fitted["target_s"])})
        target = [r for r in runs if r["rate"] == .18 and r["pattern"] == "bursty"]
        reports.append({"new_prefix": budget,
                        "fitting_ids": len(training_ids),
                        "validation_ids": len(validation),
                        "validation_service_mae_s": mean(errors),
                        "model": fitted,
                        "target_bursty_mean_p95_s": {
                            name: mean(r[name]["p95_s"] for r in target)
                            for name in ("ect", "goodserve", "candidate")},
                        "runs": runs})
        print(f"new prefix {budget}, fitting IDs {len(training_ids)}", flush=True)
    return {"interpretation": "Fixed 133-ID validation subset of the measured training pool; repeated validation prompts in simulated 1000-request traces; no final physical test",
            "validation_plan_sha256": validation_plan_sha256,
            "output_prior_selection": output_mode,
            "candidate_count": candidates,
            "new_prefix_budgets": BUDGETS,
            "reports": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--output-mode", choices=("class-median", "ridge"),
                        default="class-median")
    parser.add_argument("--candidates", type=int, default=120)
    args = parser.parse_args()
    result = analyze(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.output_mode, args.candidates)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
