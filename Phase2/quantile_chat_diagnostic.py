"""Post hoc train-only chat-tail screen for the q80 service prior.

Uses the exact target-rate bursty development cells. No final or secondary
test outcomes enter this calculation. Repeated training prompts and modeled
service times limit its predictive value for physical traffic.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from quantile_service_development import changed_service, class_quantiles
from representative_tail_screen import SEEDS, load_all, mixed_trace
from tail_capability_policy import capabilities, replay


def analyze(old_root, new_plan, new_root, data, crossfold_path):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data, 666)
    crossfold = json.loads(crossfold_path.read_text(encoding="utf-8"))
    if len(samples) != 1000 or crossfold["measured_train_ids"] != 1000:
        raise ValueError("Expected 1,000 matched train IDs")
    cap = capabilities(hardware)
    ect = np.r_[1., 1., np.zeros(12)]
    cells = []
    for fold, held in enumerate(folds):
        train = set(samples) - held
        lengths = service_prior(train, metadata, samples, hardware, "ridge")
        floors = class_quantiles(train, samples, metadata)
        model = crossfold["folds"][fold]["model"]
        for seed in SEEDS:
            trace = mixed_trace(held, metadata, 1000, seed, .18, True)
            arrivals, estimate, actual, shape = trace_data(
                held, seed, .18, True, metadata, hardware, lengths,
                samples, trace=trace)
            chat = np.asarray([metadata[row.workload]["cls"] == "chat"
                               for row in trace])
            row = {"fold": fold, "seed": seed, "chat_count": int(chat.sum()),
                   "results": {}}
            for q in (0., .8):
                service = changed_service(trace, estimate, metadata,
                                          hardware, lengths, floors, q)
                frame = arrivals, service, actual, shape, cap
                for policy, weights in (("ect", ect),
                                        ("prior", np.asarray(model["weights"]))):
                    outcome = replay(frame, weights, model["target_s"],
                                     capture=True)
                    response = np.asarray(outcome.pop("response_sequence_s"))
                    route = np.asarray(outcome.pop("route_sequence"))
                    row["results"][f"{policy}-q{q}"] = {
                        "overall_p95_s": outcome["p95_s"],
                        "chat_p95_s": float(np.quantile(response[chat], .95)),
                        "nonchat_p95_s": float(np.quantile(response[~chat], .95)),
                        "chat_routes": [int(np.sum(route[chat] == j))
                                        for j in range(3)],
                    }
            cells.append(row)
    policies = ("ect-q0.0", "ect-q0.8", "prior-q0.0", "prior-q0.8")
    summary = {name: {
        metric: float(np.mean([cell["results"][name][metric] for cell in cells]))
        for metric in ("overall_p95_s", "chat_p95_s", "nonchat_p95_s")}
        for name in policies}
    return {"interpretation": "Post hoc target-load training-ID replay; not a final-test estimate",
            "cells": cells, "mean_of_eight_cells": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "crossfold", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.crossfold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(json.dumps(result["mean_of_eight_cells"], indent=2))
