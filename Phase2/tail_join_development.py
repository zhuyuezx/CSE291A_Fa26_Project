"""Train-only modeled admission of the anchored C4 worker at request 501.

C4 has only the old eight-point hardware anchor, not request-level ground
truth. Its actual service is modeled at several multipliers; this diagnostic
cannot substitute for the scored physical join experiment.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from fit_queue_prior import predicted_output
from online_experiment import write_json
from representative_tail_screen import load_all, mixed_trace
from shared_cpu_prior import calibration, quick_calibration
from tail_externality_critic import _summary
from tail_shape_policy import choose_fast


WORKERS = ("C1", "C2", "C3", "C4")


def replay(frame, c4_estimate, c4_actual, hardware, model, policy):
    arrivals, estimate3, actual3, long_output = frame
    estimate = np.column_stack((estimate3, c4_estimate))
    actual = np.column_stack((actual3, c4_actual))
    queues = [[], [], [], []]
    available = np.zeros(4)
    response = np.empty(len(arrivals))
    routes = []
    for i, now in enumerate(arrivals):
        waits = []
        for queue in queues:
            queue[:] = [job for job in queue if job[1] > now]
            waits.append(sum(max(0., job[2] - max(0., now - job[0]))
                             for job in queue))
        allowed = range(3 if i < 501 else 4)
        services = {WORKERS[j]: float(estimate[i, j]) for j in allowed}
        backlogs = {WORKERS[j]: float(waits[j]) for j in allowed}
        if policy == "candidate":
            weights = model["weights"]
            selected, scores = choose_fast(services, backlogs,
                                           bool(long_output[i]),
                                           weights[:12], model["target_s"])
            if len(weights) == 14:
                max_prefill = max(hardware[name]["prefill_tps"] for name in services)
                max_decode = max(hardware[name]["decode_tps"] for name in services)
                for name in services:
                    scores[name] += (
                        weights[12] * (not long_output[i]) *
                        hardware[name]["decode_tps"] / max_decode +
                        weights[13] * long_output[i] *
                        hardware[name]["prefill_tps"] / max_prefill)
                selected = min(scores, key=scores.get)
            worker = WORKERS.index(selected)
        else:
            completion = {j: waits[j] + estimate[i, j] for j in allowed}
            if policy == "ect":
                worker = min(completion, key=completion.get)
            elif policy == "goodserve":
                eligible = [j for j in allowed if completion[j] <= 25.]
                worker = (min(eligible, key=lambda j: (hardware[WORKERS[j]]["decode_tps"],
                                                       completion[j]))
                          if eligible else min(completion, key=completion.get))
            else:
                raise ValueError(policy)
        start = max(now, available[worker])
        finish = start + actual[i, worker]
        available[worker] = finish
        queues[worker].append((start, finish, estimate[i, worker]))
        response[i] = finish - now
        routes.append(WORKERS[worker])
    return {**_summary(response),
            "after_join_p95_s": _summary(response[501:])["p95_s"],
            "first_100_after_join_p95_s": _summary(response[501:601])["p95_s"],
            "c4_routes_after_join": routes[501:].count("C4")}


def analyze(old_root, new_plan, new_root, data, candidate_path, anchor,
            new_count, quick_anchor=None):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data, new_count)
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if candidate["measured_train_ids"] != len(samples):
        raise ValueError("The candidate and matched measurements disagree")
    full_c4 = calibration([anchor])["C4"]
    hardware = {**hardware, "C4": (quick_calibration(quick_anchor, "C4")
                                   if quick_anchor else full_c4)}
    output_mode = candidate.get("output_prior_selection", "class-median")
    runs = []
    for fold, held in enumerate(folds):
        prior = service_prior(set(samples) - held, metadata, samples,
                              hardware, output_mode)
        model = candidate["folds"][fold]["model"]
        for seed in (811, 823):
            trace = mixed_trace(held, metadata, 1000, seed, .18, True)
            frame = trace_data(held, seed, .18, True,
                               metadata, hardware, prior, samples, trace=trace)
            h = hardware["C4"]
            c4_estimate = np.asarray([
                metadata[request.workload]["prompt_tokens"] / h["prefill_tps"] +
                predicted_output(prior, metadata[request.workload],
                                 metadata[request.workload]["max_tokens"]) /
                h["decode_tps"] + h["health_rtt_s"] for request in trace])
            c4_actual_base = np.asarray([
                metadata[request.workload]["prompt_tokens"] / full_c4["prefill_tps"] +
                median(samples[request.workload][w]["output_tokens"]
                       for w in WORKERS[:3]) / full_c4["decode_tps"] +
                full_c4["health_rtt_s"] for request in trace])
            for factor in (.8, 1., 1.2):
                runs.append({"fold": fold, "seed": seed,
                             "c4_actual_factor": factor,
                             **{policy: replay(frame, c4_estimate,
                                               c4_actual_base * factor,
                                               hardware, model, policy)
                                for policy in ("ect", "goodserve", "candidate")}})
    summary = {}
    for factor in (.8, 1., 1.2):
        selected = [row for row in runs if row["c4_actual_factor"] == factor]
        summary[str(factor)] = {
            "mean_after_join_p95_s": {
                policy: mean(row[policy]["after_join_p95_s"] for row in selected)
                for policy in ("ect", "goodserve", "candidate")},
            "median_candidate_change_pct": {
                policy: median(100 * (row["candidate"]["after_join_p95_s"] /
                                      row[policy]["after_join_p95_s"] - 1)
                               for row in selected)
                for policy in ("ect", "goodserve")},
            "mean_c4_routes_after_join": {
                policy: mean(row[policy]["c4_routes_after_join"] for row in selected)
                for policy in ("ect", "goodserve", "candidate")}}
    return {"interpretation": "Train-ID-only repeated-prompt simulation; C4 actual service modeled solely from its old eight-point anchor and scaled for sensitivity; C4 estimate comes from the optional historical short probe; no physical scored C4 request outcomes",
            "c4_estimation_anchor": "quick" if quick_anchor else "grid",
            "c4_estimate": hardware["C4"], "c4_full_grid_reference": full_c4,
            "measured_train_ids": len(samples), "new_train_prefix": new_count,
            "join_index": 501, "summary": summary, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "candidate-models", "anchor", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--partial-new", type=int, required=True)
    parser.add_argument("--quick-anchor", type=Path)
    args = parser.parse_args()
    result = analyze(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.candidate_models, args.anchor,
                     args.partial_new, args.quick_anchor)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(result["summary"])


if __name__ == "__main__":
    main()
