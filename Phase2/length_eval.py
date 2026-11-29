"""Evaluate out-of-fold length predictions on the 1,000 EC2-measured IDs.

Reports per-ID MAE of log1p output and of log service time (the gate metric;
target <= 0.285), alone and blended 50/50 with the frozen ridge prior.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.modules["pyarrow"] = None
from dispatch_policy_learning import service_prior  # noqa: E402
from fit_queue_prior import predicted_output  # noqa: E402
from length_predictor_screen import service_errors  # noqa: E402
from representative_tail_screen import load_all  # noqa: E402

WORKERS = ("C1", "C2", "C3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--preds", type=Path, action="append", required=True)
    a = parser.parse_args()
    samples, folds, hardware, metadata = load_all(a.old_measurements, a.new_plan, a.new_root, a.data)
    keys = sorted(samples)
    y = np.log1p([np.median([samples[k][w]["output_tokens"] for w in WORKERS]) for k in keys])
    caps = np.asarray([metadata[k]["max_tokens"] for k in keys], float)
    chat = np.asarray([metadata[k]["cls"] == "chat" for k in keys])
    ridge = np.empty(len(keys))
    index = {k: i for i, k in enumerate(keys)}
    for held in folds:
        prior = service_prior(set(samples) - held, metadata, samples, hardware, "ridge")
        for k in held:
            ridge[index[k]] = math.log1p(predicted_output(prior, metadata[k], metadata[k]["max_tokens"]))

    def report(name, p):
        L = np.clip(np.expm1(p), 1, caps)
        lp = np.log1p(L)
        print(json.dumps({name: {"mae_log_output": round(float(np.mean(np.abs(lp - y))), 3),
                                 "chat_mae_log_output": round(float(np.mean(np.abs(lp[chat] - y[chat]))), 3),
                                 "mae_log_service": round(service_errors(keys, L, samples, metadata, hardware), 3)}}))

    report("ridge_current", ridge)
    for path in a.preds:
        p = json.loads(path.read_text(encoding="utf-8"))["predictions_log1p"]
        p = np.asarray([p[k] for k in keys])
        report(path.stem, p)
        report(path.stem + "+ridge_blend", .5 * p + .5 * ridge)


if __name__ == "__main__":
    main()
