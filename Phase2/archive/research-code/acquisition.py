"""Evaluate one scheduled calibration update against matched ECT baselines."""

import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import mean, pstdev

from simulate import Request, remaining_work, replay, summarize


def replace_estimate(table, cell, duration):
    worker, shape = cell
    return {**table, worker: {**table[worker], shape: duration}}


def service_times(trace, table):
    return [{worker: costs[request.workload] for worker, costs in table.items()}
            for request in trace]


def score_probes(estimates, candidates, scenarios, slot_s, update=replace_estimate):
    """A scenario contains synthetic arrivals and a sampled latent service table."""
    scores = {cell: defaultdict(list) for cell in candidates}
    for trace, truth in scenarios:
        realized = service_times(trace, truth)
        baseline = replay(trace, realized, estimates, capture_state=True)
        baseline_loss = sum(row["e2e_s"] for row in baseline)
        for cell, values in scores.items():
            worker, shape = cell
            observed = truth[worker][shape]
            values["duration"].append(observed)
            values["cost"].append(min(observed, slot_s))
            fixed_gain = rollout_gain = 0.0
            if observed <= slot_s:
                updated = update(estimates, cell, observed)
                for row in baseline:
                    winner = min(updated, key=lambda name: (
                        remaining_work(row["queue_state"][name], updated[name])
                        + updated[name][row["workload"]]
                    ))
                    fixed_gain += row["e2e_s"] - row["actual_completion_s"][winner]
                updated_rows = replay(trace, realized, updated)
                rollout_gain = baseline_loss - sum(row["e2e_s"] for row in updated_rows)
            values["fixed-state"].append(fixed_gain)
            values["queue-rollout"].append(rollout_gain)
    return {
        cell: {
            "expected_device_s": mean(values["cost"]),
            "uncertainty": pstdev(values["duration"]),
            "fixed-state": mean(values["fixed-state"]) / mean(values["cost"]),
            "queue-rollout": mean(values["queue-rollout"]) / mean(values["cost"]),
        }
        for cell, values in scores.items()
    }


def read_grid(path):
    endpoints = json.loads(path.read_text(encoding="utf-8"))["endpoints"]
    tables = defaultdict(dict)
    token_counts = {}
    for worker, endpoint in sorted(endpoints.items()):
        for row in endpoint["samples"]:
            shape = (row["target_input_tokens"], row["target_output_tokens"])
            seed = row["prompt_seed"]
            if not row["ok"]:
                raise ValueError(f"{worker} failed to measure {shape}, seed {seed}")
            duration = row["e2e_s"]
            counts = (row["prompt_tokens"], row["output_tokens"])
            if (not math.isfinite(duration) or duration <= 0
                    or counts[1] != shape[1] or counts != token_counts.setdefault((shape, seed), counts)):
                raise ValueError(f"{worker} has invalid or unmatched timings for {shape}, seed {seed}")
            table = tables[seed].setdefault(worker, {})
            if shape in table:
                raise ValueError(f"duplicate measurement for {worker}, {shape}, seed {seed}")
            table[shape] = duration
    shapes = sorted({shape for shape, _ in token_counts})
    inputs, outputs = (sorted({shape[i] for shape in shapes}) for i in range(2))
    if (len(endpoints) < 2 or len(tables) != 2 or len(inputs) != 3
            or shapes != list(product(inputs, outputs))
            or any(table.keys() != endpoints.keys() or any(set(costs) != set(shapes)
                   for costs in table.values()) for table in tables.values())):
        raise ValueError("expected two matched seeds for a complete grid with three input lengths")
    return tables, shapes, inputs


def make_prior(measured, shapes, missing_input):
    prior = {}
    for worker, cells in measured.items():
        known = prior[worker] = {shape: cells[shape] for shape in shapes if shape[0] != missing_input}
        for x, y in shapes:
            if x == missing_input:
                left, right = sorted(size for size, outputs in known if outputs == y)
                log_left, log_right = math.log(known[left, y]), math.log(known[right, y])
                known[x, y] = math.exp(log_left + (x - left) / (right - left) * (log_right - log_left))
    return prior


def make_linear_prior(anchors, shapes, missing_input):
    """Keep the anchor measurements and regress service time at unmeasured shapes."""
    import numpy as np

    prior = make_prior(anchors, shapes, missing_input)
    for worker, measured in anchors.items():
        # Token lengths enter additively, with a separate intercept for each device.
        features = np.array([(1, *shape) for shape in measured], dtype=float)
        scale = features.max(axis=0)
        seconds = np.array(list(measured.values()), dtype=float)
        coefficients = np.linalg.lstsq(features / scale, seconds, rcond=None)[0]
        for shape in shapes:
            if shape not in measured:
                prediction = float((np.array((1, *shape)) / scale) @ coefficients)
                if math.isfinite(prediction) and prediction > 0:
                    prior[worker][shape] = prediction
    return prior


def make_trace(shapes, count, rate, pattern, rng):
    workloads = rng.choices(shapes, k=count)
    gaps = [rng.expovariate(1.0) for _ in range(count - 1)]
    if pattern == "bursty":
        gaps = [gap * (8 if i % 4 == 3 else 0.1) for i, gap in enumerate(gaps)]
    scale = (count - 1) / (rate * sum(gaps))
    now = 0.0
    trace = [Request(now, workloads[0])]
    for gap, shape in zip(gaps, workloads[1:]):
        now += gap * scale
        trace.append(Request(now, shape))
    return trace


def make_scenarios(prior, candidates, shapes, rate, pattern, count, repeats, rng):
    for _ in range(repeats):
        truth = {worker: costs.copy() for worker, costs in prior.items()}
        for worker, shape in candidates:
            truth[worker][shape] *= rng.choice((0.75, 1.0, 1.25))
        yield make_trace(shapes, count, rate, pattern, rng), truth


def experiment(tables, shapes, inputs, rates, count, repeats, seeds, slot_s, deadline, seed):
    for (training_seed, measured), missing_input, rate, pattern in product(
            sorted(tables.items()), inputs, rates, ("steady", "bursty")):
        evaluation_seed, heldout = next((i, table) for i, table in tables.items() if i != training_seed)
        prior = make_prior(measured, shapes, missing_input)
        candidates = [(worker, shape) for worker in prior for shape in shapes if shape[0] == missing_input]
        scenarios = make_scenarios(prior, candidates, shapes, rate, pattern, count,
                                   repeats, random.Random(f"{seed}:scenarios"))
        scores = score_probes(prior, candidates, scenarios, slot_s)
        selected = {policy: max(scores, key=lambda cell: scores[cell][policy])
                    for policy in ("uncertainty", "fixed-state", "queue-rollout")}
        for i in range(seeds):
            trace = make_trace(shapes, count, rate, pattern, random.Random(f"{seed}:evaluation:{i}"))
            realized = service_times(trace, heldout)
            choices = {"prior": None, **selected,
                       "uniform": random.Random(f"{seed}:uniform:{i}").choice(candidates)}
            runs = {}
            for policy, cell in choices.items():
                updated, spent = prior, 0.0
                if cell is not None:
                    worker, shape = cell
                    observed = measured[worker][shape]
                    spent = min(observed, slot_s)
                    if observed <= slot_s:
                        updated = replace_estimate(prior, cell, observed)
                rows = replay(trace, realized, updated)
                runs[policy] = {**summarize(rows, deadline), "probe": cell, "spent_device_s": spent,
                                "assignments": [row["endpoint"] for row in rows]}
            yield {"training_seed": training_seed, "evaluation_seed": evaluation_seed,
                   "missing_input": missing_input, "rate": rate, "pattern": pattern, "trace_index": i,
                   "scores": [{"probe": cell, **values} for cell, values in scores.items()], "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.075, 0.15])
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--scenarios", type=int, default=81)
    parser.add_argument("--evaluation-traces", type=int, default=10)
    parser.add_argument("--slot", type=float, default=25.0)
    parser.add_argument("--deadline", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (args.requests < 2 or min(args.scenarios, args.evaluation_traces) < 1
            or any(not math.isfinite(x) or x <= 0 for x in (*args.rates, args.slot, args.deadline))):
        parser.error("use at least two requests and positive scenario counts, rates, slot and deadline")
    tables, shapes, inputs = read_grid(args.grid)
    trials = list(experiment(tables, shapes, inputs, args.rates, args.requests, args.scenarios,
                             args.evaluation_traces, args.slot, args.deadline, args.seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"settings": vars(args), "trials": trials}, default=str, indent=2) + "\n",
                        encoding="utf-8")
    print(f"{len(trials)} paired replays. Each acquisition policy reserves one {args.slot:g} device-second slot.")
    for policy in trials[0]["runs"]:
        runs = [trial["runs"][policy] for trial in trials]
        averages = {metric: round(mean(run[metric] for run in runs), 4)
                    for metric in ("spent_device_s", "mean_e2e_s", "p95_e2e_s", "deadline_fraction")}
        print(policy, json.dumps(averages))


if __name__ == "__main__":
    main()
