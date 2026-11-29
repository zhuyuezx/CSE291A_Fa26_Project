"""Fit a shared, matched-device service prior from exactly 1000 train IDs.

The output can drive every frozen physical baseline under the same service
estimate. It contains no evaluation outcomes and refuses incomplete training.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from dispatch_screen import WORKERS
from fit_queue_prior import predicted_output, train_lengths
from online_experiment import write_json
from queue_aware_prior import GENERATION
from representative_tail_screen import load_all
from verify_prior_1000 import verify


def percentile(values, q):
    values = sorted(values)
    return values[math.ceil(q * len(values)) - 1]


def fit_model(old_root, new_plan, new_root, final_plan, data, out):
    verification = verify(new_plan, old_root, new_root, final_plan)
    samples, folds, hardware, metadata = load_all(old_root, new_plan, new_root, data)
    lengths = {key: median(row["output_tokens"] for row in samples[key].values())
               for key in samples}
    validation = {}
    for mode in ("class-median", "ridge"):
        errors = []
        output_errors = []
        for held in folds:
            model = train_lengths(mode, {key: lengths[key] for key in samples if key not in held},
                                  metadata)
            for key in held:
                item = metadata[key]
                predicted = predicted_output(model, item, item["max_tokens"])
                output_errors.append(abs(predicted - lengths[key]))
                for worker in WORKERS:
                    raw = samples[key][worker]
                    normalized = (raw["prefill_ms"] + raw["decode_ms"] * lengths[key] /
                                  raw["output_tokens"]) / 1000
                    expected = (item["prompt_tokens"] / hardware[worker]["prefill_tps"] +
                                predicted / hardware[worker]["decode_tps"] +
                                hardware[worker]["health_rtt_s"])
                    errors.append(abs(normalized - expected))
        validation[mode] = {"mean_abs_service_s": mean(errors),
                            "p95_abs_service_s": percentile(errors, .95),
                            "mean_abs_output_tokens": mean(output_errors),
                            "p95_abs_output_tokens": percentile(output_errors, .95),
                            "service_observations": len(errors)}
    best_mean = min(row["mean_abs_service_s"] for row in validation.values())
    eligible = [name for name, row in validation.items()
                if row["mean_abs_service_s"] <= 1.05 * best_mean]
    chosen = min(eligible, key=lambda name: (validation[name]["p95_abs_service_s"], name))
    prior = train_lengths(chosen, lengths, metadata)
    preflight = json.loads((new_root / "C1" / "preflight.json").read_text(encoding="utf-8"))
    templates = {worker: preflight["templates_sha256"] for worker in WORKERS}
    model = {"purpose": "shared train-only service prior for frozen 1000-request evaluation",
             "version": 0, "generation": GENERATION,
             "training_plan_sha256": hashlib.sha256(new_plan.read_bytes()).hexdigest(),
             "verification": {key: value for key, value in verification.items()
                              if key != "normalized_service"},
             "hardware": hardware, "templates_sha256": templates,
             "output_model": prior, "learned_output_model": prior,
             "output_prior_selection": chosen, "validation": validation,
             "training_ids": sorted(samples), "calibration_ids": []}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, model)
    return {"model": str(out), "selected": chosen, "validation": validation,
            "training_ids": len(samples)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old-measurements", "new-plan", "new-root", "final-plan", "data", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(fit_model(args.old_measurements, args.new_plan, args.new_root,
                    args.final_plan, args.data, args.out))
