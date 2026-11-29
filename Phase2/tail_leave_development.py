"""Train-only modeled graceful worker withdrawal at request 501."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from representative_tail_screen import load_all, mixed_trace
from tail_externality_critic import _summary, _visible
from tail_shape_policy import choose_fast


WORKERS = ("C1", "C2", "C3")


def replay(frame, hardware, model, policy, leaving):
    arrivals, estimate, actual, long_output = frame
    queues = [[], [], []]
    available = np.zeros(3)
    response = np.empty(len(arrivals))
    routes = []
    for i, now in enumerate(arrivals):
        waits = _visible(queues, now)
        allowed = [j for j in range(3)
                   if i < 501 or WORKERS[j] != leaving]
        scores = {WORKERS[j]: float(estimate[i, j]) for j in allowed}
        backlog = {WORKERS[j]: float(waits[j]) for j in allowed}
        if policy == "candidate":
            weights = model["weights"]
            selected, candidate_scores = choose_fast(
                scores, backlog, bool(long_output[i]), weights[:12],
                model["target_s"])
            if len(weights) == 14:
                max_prefill = max(hardware[name]["prefill_tps"] for name in scores)
                max_decode = max(hardware[name]["decode_tps"] for name in scores)
                for name in scores:
                    candidate_scores[name] += (
                        weights[12] * (not long_output[i]) *
                        hardware[name]["decode_tps"] / max_decode +
                        weights[13] * long_output[i] *
                        hardware[name]["prefill_tps"] / max_prefill)
                selected = min(candidate_scores, key=candidate_scores.get)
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
            "after_leave_p95_s": _summary(response[501:])["p95_s"],
            "first_100_after_leave_p95_s": _summary(response[501:601])["p95_s"],
            "post_leave_assignments_to_departed": sum(w == leaving
                                                       for w in routes[501:])}


def analyze(old_root, new_plan, new_root, data, candidate_path, new_count,
            rate=.18):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data, new_count)
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if candidate["measured_train_ids"] != len(samples):
        raise ValueError("The candidate and matched measurements disagree")
    output_mode = candidate.get("output_prior_selection", "class-median")
    results = []
    for fold, held in enumerate(folds):
        prior = service_prior(set(samples) - held, metadata, samples,
                              hardware, output_mode)
        model = candidate["folds"][fold]["model"]
        for seed in (811, 823):
            trace = mixed_trace(held, metadata, 1000, seed, rate, True)
            frame = trace_data(held, seed, rate, True, metadata,
                               hardware, prior, samples, trace=trace)
            for leaving in WORKERS:
                results.append({"fold": fold, "seed": seed,
                                "leaving": leaving,
                                **{policy: replay(frame, hardware, model,
                                                  policy, leaving)
                                   for policy in ("ect", "goodserve", "candidate")}})
    summary = {}
    for leaving in WORKERS:
        rows = [row for row in results if row["leaving"] == leaving]
        summary[leaving] = {
            "mean_after_leave_p95_s": {
                policy: mean(row[policy]["after_leave_p95_s"] for row in rows)
                for policy in ("ect", "goodserve", "candidate")},
            "median_candidate_p95_change_pct": {
                policy: median(100 * (row["candidate"]["after_leave_p95_s"] /
                                      row[policy]["after_leave_p95_s"] - 1)
                               for row in rows)
                for policy in ("ect", "goodserve")}}
    return {"interpretation": "Train-ID-only repeated-prompt simulation; graceful leave after request 500, existing jobs drain; no physical result",
            "measured_train_ids": len(samples), "new_train_prefix": new_count,
            "rate": rate,
            "join_or_leave_index": 501,
            "summary": summary, "runs": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "candidate-models", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--partial-new", type=int, required=True)
    parser.add_argument("--rate", type=float, default=.18)
    args = parser.parse_args()
    result = analyze(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.candidate_models, args.partial_new,
                     args.rate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(result["summary"])


if __name__ == "__main__":
    main()
