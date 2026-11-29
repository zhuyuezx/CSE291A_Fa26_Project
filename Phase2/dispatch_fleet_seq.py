"""RO-S variant of dispatch_fleet.py: adds policy ro-seq (sequence_router.py, ROX_GATE.md).

Physical replay on an arbitrary named fleet (GPU group, mixed CPU+GPU group).

Generalizes dispatch_benchmark.benchmark + dispatch_embed_progress to any
device names without modifying the frozen modules. Device rates come from the
same 2x2 anchor grid (calibration), collected before the replay and pinned by
SHA-256. Output lengths use the frozen device-independent class prior from the
CPU baseline models file (greedy lengths are hardware-independent). EP uses a
frozen bundle (same predictor; embedding endpoint off the fleet).

Policies: fifo, round-robin, ect, goodserve-dispatch, tail-capability-prior,
ep-capability, ep-ect. One manifest covers every policy, so all policies of a
scenario share one output directory and identical conditions.
"""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

from cpu_routing_comparison import run_policy
from dispatch_benchmark import DEADLINE, GoodServeDispatch, deployment_check
from dispatch_tail_shape import TailShapeRouter
from embed_progress_router import ClassRemainder, EmbedProgressRouter, HttpEmbedder, LinearLengthPredictor
from fit_queue_prior import demands_for, read_pool
from online_experiment import endpoints_from, write_json
from queue_aware_prior import GENERATION, TELEMETRY, read
from rollout_router import RolloutRouter
from sequence_router import SequenceRolloutRouter
from router import Router
from shared_cpu_prior import calibration

POLICIES = ("fifo", "round-robin", "ect", "goodserve-dispatch", "tail-capability-prior", "ep-capability", "ep-ect",
            "ro-ect", "ro-seq")
ECT_MODEL = {"weights": [1., 1.] + [0.] * 10, "target_s": 50., "capability_features": False}


class PrefetchEmbedProgressRouter(EmbedProgressRouter):
    """Same decisions as EmbedProgressRouter; the embedding HTTP call runs before
    the router lock is taken, so one request's embedding never blocks other
    requests' routing or completion bookkeeping. The call still lies inside
    reserve(), so it is counted in that request's router_decision_s."""

    def reserve(self, workload, request_id=None):
        self.predicted_length(workload)          # cached; outside self.changed
        return super().reserve(workload, request_id)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "plan", "models", "capability-model", "ep-bundle", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--endpoint", action="append", required=True, help="NAME=http://host:port")
    parser.add_argument("--anchor", type=Path, action="append", required=True)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, required=True)
    parser.add_argument("--timeout", type=float, default=5400)
    parser.add_argument("--max-inflight", type=int, default=256)
    parser.add_argument("--join-at", type=int)
    parser.add_argument("--joining-worker")
    parser.add_argument("--leave-at", type=int)
    parser.add_argument("--leaving-worker")
    parser.add_argument("--ro-pool", type=Path, help="Frozen RO-E sampled-future pool (required for ro-ect)")
    parser.add_argument("--ro-beta", type=float, help="RO-G guard (UNIFIED_GATE.md: 0.25); omit for unguarded RO-E")
    parser.add_argument("--ro-seq-q", type=float, default=4., help="RO-S insertion exponent (ROX_GATE.md: 4)")
    parser.add_argument("--ro-seq-m", type=int, default=1, help="RO-S max overtaken requests (ROX_GATE.md: 1)")
    args = parser.parse_args()
    if {"ro-ect", "ro-seq"} & set(args.policies) and args.ro_pool is None:
        raise ValueError("ro-ect and ro-seq need --ro-pool")

    endpoints = endpoints_from(args.endpoint)
    names = tuple(endpoints)
    if (args.join_at is None) != (args.joining_worker is None) or \
            (args.leave_at is None) != (args.leaving_worker is None):
        raise ValueError("A join/leave needs both an index and a worker")
    if args.join_at is not None and args.leave_at is not None:
        raise ValueError("Run joins and leaves in separate replays")
    for index, worker in ((args.join_at, args.joining_worker), (args.leave_at, args.leaving_worker)):
        if index is not None and (worker not in names or not 100 <= index < 1000):
            raise ValueError("Churn worker must be a fleet endpoint and the index in [100, 1000)")

    deployment, templates = deployment_check(endpoints, names)
    model, plan = read(args.models), read(args.plan)
    if model.get("generation") != GENERATION or set(templates.values()) != set(model["templates_sha256"].values()):
        raise ValueError("Fleet must render the same prompt template and generation settings as training")
    hardware_all = calibration(args.anchor)
    if set(names) - set(hardware_all):
        raise ValueError(f"Missing anchor grids for {set(names) - set(hardware_all)}")
    hw = {n: hardware_all[n] for n in names}

    bundle = read(args.ep_bundle)
    capability = read(args.capability_model)
    if (bundle["plan_sha256"] != digest(args.plan) or bundle["models_sha256"] != digest(args.models)
            or bundle["capability_sha256"] != digest(args.capability_model)):
        raise ValueError("A frozen EP input changed after the bundle was frozen")
    if hashlib.sha256((args.data / "pool.jsonl").read_bytes()).hexdigest() != plan["dataset_sha256"]:
        raise ValueError("Evaluation data does not match the frozen plan")
    pool = read_pool(args.data, "test")
    keys = [r["id"] for r in plan["requests"]]
    if len(set(keys)) != plan["count"] or set(keys) & (set(model["training_ids"]) | set(model["calibration_ids"])):
        raise ValueError("The plan must contain unique held-out requests")
    metadata = {k: pool[k] for k in keys}
    demands = demands_for(keys, metadata, model["output_model"])
    profile = {w: {"url": url, "service_s": {
        k: d.inputs / hw[w]["prefill_tps"] + d.output / hw[w]["decode_tps"] + hw[w]["health_rtt_s"]
        for k, d in demands.items()}} for w, url in endpoints.items()}
    trace = []
    for index, row in enumerate(plan["requests"]):
        item = metadata[row["id"]]
        if (row["request_id"], row["prompt_tokens"], row["max_tokens"], row["class"]) != (
                index, item["prompt_tokens"], item["max_tokens"], item["cls"]):
            raise ValueError("The frozen request differs from the dataset")
        trace.append((index, row["arrival_s"], row["id"], {
            "messages": item["messages"], "max_tokens": row["max_tokens"], "stream": True,
            "stream_options": {"include_usage": True}, "cache_prompt": False, **GENERATION, **TELEMETRY}))

    args.rate, args.pattern, args.seed = plan["rate"], plan["pattern"], plan["seed"]
    args.deadline = DEADLINE
    args.out.mkdir(parents=True, exist_ok=True)
    specification = {"plan_sha256": digest(args.plan), "models_sha256": digest(args.models),
                     "capability_sha256": digest(args.capability_model), "ep_bundle_sha256": digest(args.ep_bundle),
                     "anchors_sha256": sorted(digest(p) for p in args.anchor),
                     "endpoints": endpoints, "deadline": DEADLINE, "timeout": args.timeout,
                     "max_inflight": args.max_inflight, "generation": GENERATION, "templates_sha256": templates,
                     "deployment": deployment, "hardware": hw,
                     "join_at": args.join_at, "joining_worker": args.joining_worker,
                     "leave_at": args.leave_at, "leaving_worker": args.leaving_worker}
    if args.ro_pool is not None:
        specification["ro_pool_sha256"] = digest(args.ro_pool)
        specification["ro_beta"] = args.ro_beta
    if "ro-seq" in args.policies:
        specification["ro_seq"] = {"q": args.ro_seq_q, "m": args.ro_seq_m}
    manifest = args.out / "experiment.json"
    if manifest.exists() and read(manifest) != specification:
        raise ValueError("Refusing to mix different physical evaluation conditions")
    write_json(manifest, specification)

    predictor = LinearLengthPredictor(bundle["predictor"])
    remainder = ClassRemainder(bundle["class_lengths"])
    embedder = HttpEmbedder(bundle["template_url"], bundle["embed_url"])
    for policy in args.policies:
        def factory(_checkpoints, policy=policy):
            if policy == "goodserve-dispatch":
                router = GoodServeDispatch(profile, hw)
            elif policy == "tail-capability-prior":
                router = TailShapeRouter(profile, metadata, capability, hardware=hw, policy_name=policy)
            elif policy == "ep-capability":
                router = PrefetchEmbedProgressRouter(profile, metadata, capability, hw, predictor, remainder, embedder, policy)
            elif policy == "ro-ect":
                router = RolloutRouter(profile, metadata, hw, predictor, remainder, embedder, policy,
                                       read(args.ro_pool), plan["rate"], plan["seed"], beta=args.ro_beta)
            elif policy == "ro-seq":
                router = SequenceRolloutRouter(profile, metadata, hw, predictor, remainder, embedder, policy,
                                               read(args.ro_pool), plan["rate"], plan["seed"], beta=args.ro_beta,
                                               q=args.ro_seq_q, m=args.ro_seq_m)
            elif policy == "ep-ect":
                router = PrefetchEmbedProgressRouter(profile, metadata, ECT_MODEL, hw, predictor, remainder, embedder, policy)
            else:
                router = Router(profile, policy)
            if args.join_at is not None:
                router.schedule_worker_join(args.joining_worker, args.join_at)
            elif args.leave_at is not None:
                router.schedule_worker_leave(args.leaving_worker, args.leave_at)
            return router, None

        result = run_policy(args.out, args, policy, trace, profile, hw, {}, {}, {}, factory)
        if args.join_at is not None:
            rows = read(args.out / policy / result["attempt"] / "requests.json")["requests"]
            early = [r for r in rows[:args.join_at] if r.get("endpoint") == args.joining_worker]
            if early:
                raise RuntimeError(f"{policy} assigned {len(early)} pre-join requests to {args.joining_worker}")
        print(policy, result["overall"]["successful"], "successful, p95", result["overall"]["turnaround_s"]["p95"],
              dict(Counter(result["routes"])), flush=True)


if __name__ == "__main__":
    main()
