"""Diagnostic load sweep on the old 400 development trace's service matrix.

All old-400 physical outcomes are development data after earlier inspection.
This sweep can inform a new predeclared offered-load protocol, never serve as
an untouched final comparison or train on the frozen 1000 final IDs.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dispatch_policy_learning import predicted, service_prior
from dispatch_screen import WORKERS, load_measurements
from dispatch_tail_search import replay
from fit_queue_prior import read_pool
from online_experiment import write_json
from representative_tail_screen import baseline_goodserve
from simulate import Request


RATES = (.12, .15, .18, .20, .23, .25, .30)


def sweep(plan_path, headroom_path, measurements, data):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    headroom = json.loads(headroom_path.read_text(encoding="utf-8"))
    samples, _, hardware = load_measurements(measurements)
    train = read_pool(data, "train")
    test = read_pool(data, "test")
    prior = service_prior(set(samples), train, samples, hardware)
    estimate = np.asarray([[predicted(test, hardware, prior, row["id"])[w] for w in WORKERS]
                           for row in plan["requests"]])
    actual = np.asarray([[headroom["diagnostic_service_matrix_s"][str(i)][w]
                          for w in WORKERS] for i in range(len(plan["requests"]))])
    long_output = np.asarray([test[row["id"]]["max_tokens"] >= 512
                              for row in plan["requests"]])
    if len(actual) != 400 or not np.all(np.isfinite(actual)):
        raise ValueError("Expected the 400-request diagnostic service matrix")
    entries = []
    for rate in RATES:
        scale = plan["rate"] / rate
        arrivals = np.asarray([row["arrival_s"] * scale for row in plan["requests"]])
        trace = [Request(float(t), row["id"]) for t, row in zip(arrivals, plan["requests"])]
        frame = arrivals, estimate, actual, long_output
        entries.append({"rate": rate, "ect": replay(frame, np.array((1., 0., 0., 0., 0., 0.))),
                        "goodserve": baseline_goodserve(trace, frame, hardware)})
    return {"interpretation": "Modeled load sensitivity on old, previously inspected 400 test outcomes; development only",
            "plan_sha256": headroom["plan_sha256"], "rates": entries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "headroom", "measurements", "data", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = sweep(args.plan, args.headroom, args.measurements, args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print([(x["rate"], round(x["ect"]["p95_s"], 2),
            round(x["goodserve"]["p95_s"], 2)) for x in result["rates"]])
