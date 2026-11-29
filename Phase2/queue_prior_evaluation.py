"""Compare the independently controlled prior variants on a frozen three-CPU trace."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from cpu_routing_comparison import BatchModel, ComparisonRouter, run_policy
from fit_queue_prior import predicted_output, read_pool
from online_experiment import endpoints_from, health_checks, write_json
from pilot import arrivals
from prior_scaling import MODELS, ScalarPredictor
from queue_aware_prior import Demand, QueueAwareRouter, TELEMETRY, read
from shared_cpu_prior import calibration
from workload_baselines import load_workloads, select


POLICIES = ("ect", *MODELS, "online-cumulative", "online-recent")
JOIN_POLICIES = ("ect", "fifo", "round-robin", "bayes-1002", "online-cumulative", "online-recent", "boosted-1002")


def freeze_plans(data, skip, out, count, rate, seed):
    pool, weights, digest = load_workloads(data, "rag-enterprise")
    skipped = {row["id"] for row in read(skip)[:1000]}
    available = [r for r in pool if r["split"] == "test" and r["id"] not in skipped and r["messages"]
                 and r["prompt_tokens"] + r["max_tokens"] <= 3980]
    rows, _ = select(available, weights, count, seed, True)
    out.mkdir(parents=True, exist_ok=True)
    burst = arrivals(count, rate, "bursty", 3.0, random.Random(f"{seed}:bursts"))
    gap = (count - 1) / (rate * (burst[-1] - burst[0]))
    schedules = {"steady": [i / rate for i in range(count)],
                 "bursty": [(t - burst[0]) * gap for t in burst]}
    for pattern, times in schedules.items():
        plan = {"pattern": pattern, "seed": seed, "rate": rate, "dataset_sha256": digest,
                "requests": [{"id": row["id"], "arrival_s": times[i], "request_id": i,
                              "prompt_tokens": row["prompt_tokens"], "max_tokens": row["max_tokens"],
                              "class": row["cls"]} for i, row in enumerate(rows)]}
        path = out / f"{pattern}.json"
        if path.exists() and read(path) != plan:
            raise ValueError(f"The existing plan differs from the frozen inputs: {path}")
        write_json(path, plan)


def benchmark(args):
    endpoints = endpoints_from(args.endpoint)
    plan = read(args.plan)
    library = read(args.models)
    hardware = dict(library["hardware"])
    requests = plan["requests"]
    join_at = getattr(args, "join_at", None)
    joining_anchor = getattr(args, "new_anchor", None)
    expected = ("C1", "C2", "C3")
    if join_at is not None:
        if joining_anchor is None or not 0 < join_at < len(requests):
            raise ValueError("Joining runs require a valid boundary and C4 calibration")
        hardware["C4"] = calibration([joining_anchor])["C4"]
        expected = (*expected, "C4")
    if tuple(endpoints) != expected or not all(x["ok"] for x in health_checks(endpoints).values()):
        raise RuntimeError(f"{expected} must be healthy before starting a policy replay")
    if plan["dataset_sha256"] != hashlib.sha256((args.data / "pool.jsonl").read_bytes()).hexdigest():
        raise ValueError("The dataset no longer matches this replay plan")
    args.rate, args.pattern, args.seed, args.join_at = plan["rate"], plan["pattern"], plan["seed"], join_at
    metadata = read_pool(args.data, "test")
    trace = []
    for request in requests:
        key = request["id"]
        item = metadata[key]
        if item["prompt_tokens"] != request["prompt_tokens"] or item["max_tokens"] != request["max_tokens"]:
            raise ValueError(f"The workload no longer matches the frozen plan: {key}")
        body = {"messages": item["messages"], "max_tokens": request["max_tokens"], "stream": True,
                "stream_options": {"include_usage": True}, "cache_prompt": False,
                "temperature": 0, "seed": 0, **TELEMETRY}
        trace.append((request["request_id"], request["arrival_s"], key, body))
    if [entry[0] for entry in trace] != list(range(len(trace))) or len({entry[2] for entry in trace}) != len(trace):
        raise ValueError("The trace requires consecutive request IDs and distinct workloads")
    indices = {entry[2]: entry[0] for entry in trace}
    workloads = {r["id"]: (r["prompt_tokens"], r["max_tokens"]) for r in requests}
    fixed_ect = {key: predicted_output(library["ect_output_model"], metadata[key], cap)
                 for key, (_, cap) in workloads.items()}
    profile = {name: {"url": url, "service_s": {
        key: tokens / hardware[name]["prefill_tps"] + fixed_ect[key] / hardware[name]["decode_tps"]
        + hardware[name]["health_rtt_s"] for key, (tokens, _) in workloads.items()}}
        for name, url in endpoints.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    specification = {"plan": plan, "models_sha256": hashlib.sha256(args.models.read_bytes()).hexdigest(),
                     "deadline_s": args.deadline, "timeout_s": args.timeout, "max_inflight": args.max_inflight,
                     "online_decay": {"online-cumulative": 1.0, "online-recent": 0.8}, "endpoints": endpoints,
                     "join_at": join_at, "hardware": hardware}
    manifest = args.out / "experiment.json"
    if manifest.exists() and read(manifest) != specification:
        raise ValueError("The invocation differs from the previous replay")
    write_json(manifest, specification)
    for policy in args.policies:
        model = library["candidates"].get(policy, library["candidates"]["bayes-1002"])
        demand = {key: Demand(tokens, cap, predicted_output(model["output_model"], metadata[key], cap))
                  for key, (tokens, cap) in workloads.items()}

        def factory(checkpoint):
            if policy in ("ect", "fifo", "round-robin"):
                return ComparisonRouter(profile, policy, workloads, hardware, indices, None, None, join_at), None
            coefficients = {name: model["coefficients"].get(name, model["shared"]) for name in profile}
            predictor = ScalarPredictor(0, coefficients, model.get("residual"))
            if model["feature_kind"] == "legacy":
                old_inputs = {key: (d.inputs, d.output) for key, d in demand.items()}
                return ComparisonRouter(profile, policy, old_inputs, hardware, indices, predictor, None, join_at), None
            decay = specification["online_decay"].get(policy)
            learner = (BatchModel(model, profile, len(trace), checkpoint, feature_names=model["feature_names"],
                                  decay=decay) if decay is not None else None)
            router = QueueAwareRouter(profile, policy, demand, hardware, predictor, learner, indices)
            if join_at is not None:
                router.schedule_worker_join("C4", join_at)
            return router, learner

        print(f"{args.pattern}: {policy}, {len(trace)} frozen requests", flush=True)
        run_policy(args.out, args, policy, trace, profile, hardware, workloads, indices, model, factory)
        required = JOIN_POLICIES if join_at is not None else POLICIES
        summaries = {name: read(args.out / name / "result.json") for name in required
                     if (args.out / name / "result.json").exists()}
        write_json(args.out / "summary.json", {"status": "complete" if len(summaries) == len(required) else "partial",
                                              "results": summaries})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--data", type=Path, required=True)
    plan.add_argument("--skip", type=Path, required=True)
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("--n", type=int, default=600)
    plan.add_argument("--rate", type=float, default=.35)
    plan.add_argument("--seed", type=int, default=197)
    run = sub.add_parser("run")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--models", type=Path, required=True)
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--endpoint", action="append", required=True)
    run.add_argument("--policies", nargs="+", choices=tuple(dict.fromkeys((*POLICIES, *JOIN_POLICIES))))
    run.add_argument("--join-at", type=int)
    run.add_argument("--new-anchor", type=Path)
    run.add_argument("--deadline", type=float, default=25)
    run.add_argument("--timeout", type=float, default=600)
    run.add_argument("--max-inflight", type=int, default=32)
    args = parser.parse_args()
    if args.command == "plan":
        freeze_plans(args.data, args.skip, args.out, args.n, args.rate, args.seed)
    else:
        if not args.policies:
            args.policies = JOIN_POLICIES if args.join_at is not None else POLICIES
        benchmark(args)


if __name__ == "__main__":
    main()
