"""Fit a device-neutral, capacity-aware direct tail policy on train IDs only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import (RATES, SEEDS, baseline_goodserve,
                                        load_all, mixed_trace)
from tail_capability_policy import BASE, capabilities, fit, replay


def fit_model(old_root, new_plan, new_root, data, prior_model, out,
              candidates=120):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data)
    if len(samples) != 1000:
        raise ValueError("The capability fit needs 1000 matched train IDs")
    shared = json.loads(prior_model.read_text(encoding="utf-8"))
    if (shared.get("training_ids") != sorted(samples)
            or shared.get("hardware") != hardware):
        raise ValueError("Capability fit and shared prior disagree on training")
    output_mode = shared["output_prior_selection"]
    if output_mode not in ("class-median", "ridge"):
        raise ValueError("Unsupported output prior mode")

    device_caps = capabilities(hardware)
    training, references = [], []
    for held in folds:
        prior = service_prior(set(samples) - held, metadata, samples,
                              hardware, output_mode)
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, 400, seed, rate, bursty)
                    frame = trace_data(held, seed, rate, bursty, metadata,
                                       hardware, prior, samples, trace=trace)
                    policy_frame = (*frame, device_caps)
                    ect = replay(policy_frame, BASE)
                    goodserve = baseline_goodserve(trace, frame, hardware)
                    training.append(policy_frame)
                    references.append(min((ect, goodserve),
                                          key=lambda row: row["p95_s"]))
    model = fit(training, references, np.random.default_rng(2601125),
                candidates, stable=True)
    result = {**model,
              "purpose": "frozen prior-trained direct capability tail router",
              "training_ids": sorted(samples),
              "training_plan_sha256": hashlib.sha256(new_plan.read_bytes()).hexdigest(),
              "shared_prior_sha256": hashlib.sha256(prior_model.read_bytes()).hexdigest(),
              "output_prior_selection": output_mode,
              "train_trace_count": len(training),
              "train_trace_requests": 400,
              "training_traffic": {"seeds": SEEDS, "rates": RATES,
                                   "patterns": ("steady", "bursty")},
              "capability_normalization": "each available worker rate divided by the available-fleet maximum"}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return {"out": str(out), "train_ids": len(samples),
            "trace_count": len(training), "loss": model["train_loss"],
            "weights": model["weights"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "prior-model", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=120)
    args = parser.parse_args()
    print(fit_model(args.old_measurements, args.new_plan, args.new_root,
                    args.data, args.prior_model, args.out, args.candidates))


if __name__ == "__main__":
    main()
