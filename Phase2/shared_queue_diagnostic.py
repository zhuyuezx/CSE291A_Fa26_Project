"""Old-400 diagnostic of work-conserving shared-queue scheduling headroom."""

import argparse
import json
from pathlib import Path

from dispatch_candidates import RULES, scheduled_replay
from dispatch_policy_learning import predicted, service_prior
from dispatch_screen import WORKERS, load_measurements
from fit_queue_prior import read_pool
from online_experiment import write_json
from simulate import Request, summarize


def analyze(measurements, train_data, expanded_data, plan_path, headroom):
    samples, _, hardware = load_measurements(measurements)
    training = read_pool(train_data, "train")
    metadata = read_pool(expanded_data, "test")
    length_prior = service_prior(set(samples), training, samples, hardware)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    trace = [Request(row["arrival_s"], row["id"]) for row in plan["requests"]]
    actual = [{w: headroom["diagnostic_service_matrix_s"][str(i)][w] for w in WORKERS}
              for i in range(len(trace))]
    predicted_service = {w: {row["id"]: predicted(metadata, hardware, length_prior, row["id"])[w]
                             for row in plan["requests"]} for w in WORKERS}
    true_service = {w: {row["id"]: actual[i][w] for i, row in enumerate(plan["requests"])}
                    for w in WORKERS}
    rows = {}
    for label, estimate in (("training_prediction", predicted_service),
                            ("perfect_service", true_service)):
        rows[label] = {name: summarize(scheduled_replay(trace, actual, estimate, name), 25.)
                       for name in RULES}
    return {"interpretation": "Old-400 development simulation; perfect-service version is an oracle, neither is physical",
            "results": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("measurements", "train-data", "expanded-data", "plan", "headroom", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.measurements, args.train_data, args.expanded_data,
                     args.plan, json.loads(args.headroom.read_text(encoding="utf-8")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(result["results"])


if __name__ == "__main__":
    main()
