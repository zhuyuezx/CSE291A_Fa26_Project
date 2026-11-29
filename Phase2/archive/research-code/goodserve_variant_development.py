"""Compare two GoodServe placement adaptations on measured training IDs only.

GoodServe orders its GPUs by decode capability. On this CPU fleet, prefill and
decode rankings cross, so a request-relative weakest-feasible interpretation
is a useful robustness check. Both use the same service prior and deadline.
"""

import argparse
from pathlib import Path
from statistics import mean, median

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import (RATES, SEEDS, baseline_goodserve,
                                        load_all, mixed_trace)


def evaluate(old, plan, collection, data):
    samples, folds, hardware, metadata = load_all(old, plan, collection, data, 666)
    rows = []
    for fold, held in enumerate(folds):
        prior = service_prior(set(samples) - held, metadata, samples,
                              hardware, "ridge")
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, 1000, seed, rate, bursty)
                    frame = trace_data(held, seed, rate, bursty, metadata,
                                       hardware, prior, samples, trace=trace)
                    rows.append({"fold": fold, "seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "decode": baseline_goodserve(trace, frame, hardware),
                                 "request_weakest": baseline_goodserve(
                                     trace, frame, hardware, "request-weakest")})
    changes = [100 * (row["request_weakest"]["p95_s"] /
                      row["decode"]["p95_s"] - 1) for row in rows]
    target = [row for row in rows if row["rate"] == .18 and
              row["pattern"] == "bursty"]
    return {"interpretation": "Training-ID-only repeated-prompt simulation; no final physical results",
            "measured_train_ids": len(samples), "cells": len(rows),
            "median_request_weakest_p95_change_pct": median(changes),
            "request_weakest_p95_regressions": sum(x > 0 for x in changes),
            "target_mean_p95_s": {name: mean(row[name]["p95_s"] for row in target)
                                  for name in ("decode", "request_weakest")},
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.old_measurements, args.new_plan, args.new_root,
                      args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({key: result[key] for key in
           ("median_request_weakest_p95_change_pct",
            "request_weakest_p95_regressions", "target_mean_p95_s")})
