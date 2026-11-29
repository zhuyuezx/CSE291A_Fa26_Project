"""Train-only delayed-feedback screen for the direct policy's batch calibration.

This diagnostic repeats measured train prompts and normalizes their generated
lengths as in the prior development screen. It is not a physical replay.
Only completions of the selected worker become available to the updater.
"""

import argparse
from collections import Counter
import heapq
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from fit_queue_prior import demands_for
from online_experiment import write_json
from representative_tail_screen import SEEDS, RATES, load_all, mixed_trace
from tail_externality_critic import _summary
from tail_shape_policy import choose_fast


WORKERS = ("C1", "C2", "C3")


def output_bin(tokens):
    return 0 if tokens < 5 else (1 if tokens < 20 else 2)


def training_decode_reference(samples, training_ids, hardware):
    """Cross-fitted length-conditional timing ratios from training IDs only."""
    reference = {}
    for worker in WORKERS:
        for bucket in range(3):
            ratios = [samples[key][worker]["decode_ms"] / 1000 /
                      (samples[key][worker]["output_tokens"] /
                       hardware[worker]["decode_tps"])
                      for key in training_ids
                      if output_bin(samples[key][worker]["output_tokens"]) == bucket]
            reference[worker, bucket] = median(ratios) if len(ratios) >= 5 else 1.
    return reference


def replay_online(trace, frame, samples, metadata, hardware, demand, model,
                  update=True, worker_prior=50., class_prior=20.,
                  slowdown_worker=None, slowdown_at=None, slowdown_factor=1.,
                  min_change=0., dynamic_capability=False,
                  update_output=True, worker_window=0,
                  joint_slowdown_gate=False, rescore_queued=False,
                  decode_min_tokens=1, decode_reference=None,
                  update_prefill=True):
    arrivals, _, actual, _ = frame
    queues = [[] for _ in WORKERS]
    available = [0.] * len(WORKERS)
    completions = []
    pending = {}
    submitted = 0
    version = 0
    prefill = [[worker_prior, worker_prior] for _ in WORKERS]
    decode = [[worker_prior, worker_prior] for _ in WORKERS]
    prefill_recent = [[] for _ in WORKERS]
    decode_recent = [[] for _ in WORKERS]
    output = {kind: [class_prior, class_prior]
              for kind in {row["cls"] for row in metadata.values()}}
    responses = np.empty(len(trace))
    versions = []
    routes = []

    def scale(pair, recent=None):
        if worker_window and recent is not None:
            # Require half a window of actual completions before replacing a
            # well-measured prior. Old observations expire after worker_window.
            estimate = median(recent) if len(recent) >= max(8, worker_window // 2) else 1.
        else:
            estimate = pair[0] / pair[1]
        return estimate if abs(estimate - 1.) >= min_change else 1.

    def worker_scales(j):
        p = scale(prefill[j], prefill_recent[j])
        d = scale(decode[j], decode_recent[j])
        if joint_slowdown_gate and (p < 1.5 or d < 1.5):
            return 1., 1.
        return p, d

    def add_sample(index, worker, factor):
        key = trace[index].workload
        row = samples[key][WORKERS[worker]]
        kind = metadata[key]["cls"]
        d = demand[key]
        for table, recent, measured, expected in (
            (prefill, prefill_recent, factor * row["prefill_ms"] / 1000,
             d.inputs / hardware[WORKERS[worker]]["prefill_tps"]),
            (decode, decode_recent, factor * row["decode_ms"] / 1000,
             row["output_tokens"] / hardware[WORKERS[worker]]["decode_tps"]),
        ):
            if table is prefill and not update_prefill:
                continue
            if table is decode and row["output_tokens"] < decode_min_tokens:
                continue
            if expected > .01 and measured > 0:
                ratio = min(2., max(.5, measured / expected))
                if table is decode and decode_reference is not None:
                    ratio = min(2., max(.5, (measured / expected) /
                                decode_reference[WORKERS[worker],
                                                 output_bin(row["output_tokens"])]))
                table[worker][0] += ratio
                table[worker][1] += 1
                if worker_window:
                    recent[worker].append(ratio)
                    del recent[worker][:-worker_window]
        if update_output and d.output > 0 and row["output_tokens"] > 0:
            output[kind][0] += min(2., max(.5, row["output_tokens"] / d.output))
            output[kind][1] += 1

    for i, (request, now) in enumerate(zip(trace, arrivals)):
        while completions and completions[0][0] <= now:
            _, done, worker, factor = heapq.heappop(completions)
            pending[done] = (worker, factor)
        if update:
            while all(index in pending for index in range(submitted * 100,
                                                           (submitted + 1) * 100)):
                for index in range(submitted * 100, (submitted + 1) * 100):
                    add_sample(index, *pending.pop(index))
                submitted += 1
                version = submitted

        key = request.workload
        d = demand[key]
        kind = metadata[key]["cls"]
        service = {}
        waits = {}
        for j, name in enumerate(WORKERS):
            h = hardware[name]
            pscale, dscale = worker_scales(j)
            predicted_output = min(d.cap, d.output * scale(output[kind]))
            service[name] = (d.inputs / h["prefill_tps"] *
                             pscale +
                             predicted_output / h["decode_tps"] *
                             dscale + h["health_rtt_s"])
            queues[j] = [row for row in queues[j] if row[1] > now]
            if rescore_queued:
                def current_service(row):
                    old = demand[row[3]]
                    old_kind = metadata[row[3]]["cls"]
                    old_output = min(old.cap, old.output * scale(output[old_kind]))
                    return (old.inputs / h["prefill_tps"] * pscale +
                            old_output / h["decode_tps"] * dscale +
                            h["health_rtt_s"])
                remaining = sum(current_service(row) for row in queues[j])
            else:
                remaining = sum(row[2] for row in queues[j])
            if queues[j]:
                head_service = (current_service(queues[j][0]) if rescore_queued
                                else queues[j][0][2])
                remaining -= min(head_service,
                                 max(0., now - queues[j][0][0]))
            waits[name] = max(0., remaining)
        long_output = metadata[key]["max_tokens"] >= 512
        weights = model["weights"]
        name, scores = choose_fast(service, waits, long_output,
                                   weights[:12], model["target_s"])
        if len(weights) == 14:
            effective = {}
            for worker in service:
                j = WORKERS.index(worker)
                pscale, dscale = worker_scales(j)
                effective[worker] = (
                    hardware[worker]["prefill_tps"] /
                    (pscale if dynamic_capability else 1.),
                    hardware[worker]["decode_tps"] /
                    (dscale if dynamic_capability else 1.))
            max_prefill = max(pair[0] for pair in effective.values())
            max_decode = max(pair[1] for pair in effective.values())
            for worker in service:
                scores[worker] += (
                    weights[12] * (not long_output) *
                    effective[worker][1] / max_decode +
                    weights[13] * long_output *
                    effective[worker][0] / max_prefill)
            name = min(scores, key=scores.get)
        worker = WORKERS.index(name)
        start = max(now, available[worker])
        factor = (slowdown_factor if name == slowdown_worker
                  and slowdown_at is not None and i >= slowdown_at else 1.)
        finish = start + factor * actual[i, worker]
        available[worker] = finish
        queues[worker].append((start, finish, service[name], key))
        heapq.heappush(completions, (finish, i, worker, factor))
        responses[i] = finish - now
        versions.append(version)
        routes.append(name)
    return {**_summary(responses), "decision_versions": dict(Counter(versions)),
            "routes": dict(Counter(routes))}


def develop(old_root, new_plan, new_root, data, model_path, new_count,
            request_count=400, slowdown_worker=None, slowdown_at=None,
            slowdown_factor=1., worker_prior=50., class_prior=20.,
            min_change=0., dynamic_capability=False, update_output=True,
            worker_window=0, joint_slowdown_gate=False, rescore_queued=False,
            decode_min_tokens=1, conditional_decode=False,
            update_prefill=True):
    samples, folds, hardware, metadata = load_all(old_root, new_plan,
                                                  new_root, data, new_count)
    fitted = json.loads(model_path.read_text(encoding="utf-8"))
    if (fitted["measured_train_ids"] != len(samples)
            or fitted["new_train_prefix"] != new_count
            or not fitted["monotone_backlog"]
            or fitted.get("capability_features", False) not in (True, False)):
        raise ValueError("The candidate model does not match the development samples")
    width = 14 if fitted.get("capability_features", False) else 12
    if any(len(fold["model"]["weights"]) != width for fold in fitted["folds"]):
        raise ValueError("Development fold has a mismatched policy width")
    runs = []
    output_mode = fitted.get("output_prior_selection", "class-median")
    for fold, held in enumerate(folds):
        decode_reference = (training_decode_reference(samples, set(samples) - held,
                                                      hardware)
                            if conditional_decode else None)
        prior = service_prior(set(samples) - held, metadata, samples,
                              hardware, output_mode)
        demand = demands_for(held, metadata, prior)
        model = fitted["folds"][fold]["model"]
        for seed in SEEDS:
            for rate in RATES:
                for bursty in (False, True):
                    trace = mixed_trace(held, metadata, request_count, seed,
                                        rate, bursty)
                    frame = trace_data(held, seed, rate, bursty, metadata,
                                       hardware, prior, samples, trace=trace)
                    before = replay_online(trace, frame, samples, metadata,
                                           hardware, demand, model, False,
                                           worker_prior=worker_prior,
                                           class_prior=class_prior,
                                           slowdown_worker=slowdown_worker,
                                           slowdown_at=slowdown_at,
                                           slowdown_factor=slowdown_factor,
                                           min_change=min_change,
                                           dynamic_capability=dynamic_capability,
                                           update_output=update_output,
                                           worker_window=worker_window,
                                           joint_slowdown_gate=joint_slowdown_gate,
                                           rescore_queued=rescore_queued,
                                           decode_min_tokens=decode_min_tokens,
                                           decode_reference=decode_reference,
                                           update_prefill=update_prefill)
                    after = replay_online(trace, frame, samples, metadata,
                                          hardware, demand, model, True,
                                          worker_prior=worker_prior,
                                          class_prior=class_prior,
                                          slowdown_worker=slowdown_worker,
                                          slowdown_at=slowdown_at,
                                          slowdown_factor=slowdown_factor,
                                          min_change=min_change,
                                          dynamic_capability=dynamic_capability,
                                          update_output=update_output,
                                          worker_window=worker_window,
                                          joint_slowdown_gate=joint_slowdown_gate,
                                          rescore_queued=rescore_queued,
                                          decode_min_tokens=decode_min_tokens,
                                          decode_reference=decode_reference,
                                          update_prefill=update_prefill)
                    runs.append({"fold": fold, "seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "prior": before, "online": after})
    changes = [100 * (row["online"]["p95_s"] / row["prior"]["p95_s"] - 1)
               for row in runs]
    return {"interpretation": "Training-ID-only delayed-feedback simulation; repeated measured prompts and normalized output lengths; no final physical outcome",
            "measured_train_ids": len(samples), "new_train_prefix": new_count,
            "output_prior_selection": output_mode,
            "capability_features": fitted.get("capability_features", False),
            "window": 100, "request_count": request_count,
            "slowdown_worker": slowdown_worker,
            "slowdown_at": slowdown_at,
            "slowdown_factor": slowdown_factor,
            "worker_prior": worker_prior, "class_prior": class_prior,
            "min_change": min_change,
            "dynamic_capability": dynamic_capability,
            "update_output": update_output,
            "worker_window": worker_window,
            "joint_slowdown_gate": joint_slowdown_gate,
            "rescore_queued": rescore_queued,
            "decode_min_tokens": decode_min_tokens,
            "conditional_decode": conditional_decode,
            "update_prefill": update_prefill,
            "median_online_p95_change_pct": median(changes),
            "online_p95_regression_cells": sum(value > 0 for value in changes),
            "cells": len(runs), "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "candidate-models", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--partial-new", type=int, required=True)
    parser.add_argument("--requests", type=int, default=400)
    parser.add_argument("--slowdown-worker", choices=WORKERS)
    parser.add_argument("--slowdown-at", type=int)
    parser.add_argument("--slowdown-factor", type=float, default=1.)
    parser.add_argument("--worker-prior", type=float, default=50.)
    parser.add_argument("--class-prior", type=float, default=20.)
    parser.add_argument("--min-change", type=float, default=0.)
    parser.add_argument("--dynamic-capability", action="store_true")
    parser.add_argument("--skip-output-update", action="store_true")
    parser.add_argument("--worker-window", type=int, default=0)
    parser.add_argument("--joint-slowdown-gate", action="store_true")
    parser.add_argument("--rescore-queued", action="store_true")
    parser.add_argument("--decode-min-tokens", type=int, default=1)
    parser.add_argument("--conditional-decode", action="store_true")
    parser.add_argument("--skip-prefill-update", action="store_true")
    args = parser.parse_args()
    if ((args.slowdown_worker is None) != (args.slowdown_at is None)
            or args.slowdown_factor < 1.
            or args.worker_prior <= 0 or args.class_prior <= 0
            or args.min_change < 0
            or args.worker_window < 0
            or args.decode_min_tokens < 1
            or (args.slowdown_at is not None
                and not 100 <= args.slowdown_at < args.requests)):
        parser.error("A slowdown needs a worker, valid index, and factor >= 1")
    result = develop(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.candidate_models, args.partial_new,
                     args.requests, args.slowdown_worker, args.slowdown_at,
                     args.slowdown_factor, args.worker_prior,
                     args.class_prior, args.min_change,
                     args.dynamic_capability, not args.skip_output_update,
                     args.worker_window, args.joint_slowdown_gate,
                     args.rescore_queued, args.decode_min_tokens,
                     args.conditional_decode, not args.skip_prefill_update)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({key: result[key] for key in ("median_online_p95_change_pct",
                                     "online_p95_regression_cells", "cells")})


if __name__ == "__main__":
    main()
