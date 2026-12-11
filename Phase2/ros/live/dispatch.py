"""Physical run on one fleet: replay a frozen plan once per policy and write results/<...>/<policy>/.

Checks first that every worker serves the pinned model, build and prompt template, and that the
plan, bundle and baseline models match the hashes pinned in the bundle. Device speeds come from
the anchor files. Re-running skips policies that already have a result.json.

usage (from Phase2/): python -m ros.live.dispatch --data data/workloads/gpu-test-holdout
    --plan data/plans/gpu-trace1.json --ep-bundle data/bundles/gpu-trace1.json
    --models data/baseline-models/shared-and-sota.json --capability-model data/baseline-models/capability.json
    --endpoint T4=http://... --anchor data/anchors/T4.json ... --ro-pool data/ro-pool.json --ro-beta 0.25
    --policies ect goodserve ro-g ro-s --out results/physical/gpu-fleet/fixed-trace1
    [--join L4B@500 ... | --leave L4B@300 --leave C3@600]   (each device joins or leaves at most once)
    [--policies ro-s-oracle --true-lengths data/true-lengths/gpu-fleet.json]   (diagnostic upper bound)
"""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

from ros.common import DEADLINE, GENERATION, read, write_json
from ros.devices import calibration
from ros.lengths import ClassRemainder, HttpEmbedder, LinearLengthPredictor
from ros.live.client import chat_body, deployment_check, endpoints_from
from ros.live.replay import run_policy
from ros.routers.base import Router
from ros.routers.baselines import ECT_MODEL, GoodServeDispatch, PrefetchEmbedProgressRouter, TailShapeRouter
from ros.routers.rog import ROGRouter
from ros.routers.ros import ROSRouter, TrueLengthROSRouter
from ros.workload import demands_for, read_pool


POLICIES = ("fifo", "round-robin", "least-outstanding", "ect", "goodserve", "tail-capability-prior", "ep-capability", "ep-ect",
            "ro-g", "ro-s", "ro-s-oracle")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for field in ("data", "plan", "models", "capability-model", "ep-bundle", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--endpoint", action="append", required=True, help="NAME=http://host:port")
    parser.add_argument("--anchor", type=Path, action="append", required=True)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, required=True)
    parser.add_argument("--timeout", type=float, default=5400)
    parser.add_argument("--max-inflight", type=int, default=256)
    parser.add_argument("--join", action="append", default=[], metavar="WORKER@INDEX",
                        help="WORKER gets no request before INDEX, then joins (repeatable)")
    parser.add_argument("--leave", action="append", default=[], metavar="WORKER@INDEX",
                        help="WORKER gets no new request from INDEX on (repeatable)")
    parser.add_argument("--ro-pool", type=Path, help="sampled-future pool (data/ro-pool.json); needed by ro-g, ro-s")
    parser.add_argument("--ro-beta", type=float, help="rollout guard beta (0.25); required by ro-s, optional for ro-g (omit = no guard)")
    parser.add_argument("--ros-q", type=float, default=4., help="RO-S insertion cost exponent")
    parser.add_argument("--ros-m", type=int, default=1, help="RO-S: most waiting requests one request may overtake")
    parser.add_argument("--true-lengths", type=Path,
                        help="measured output tokens per request and device (ros.prep.true_lengths); for ro-s-oracle")
    args = parser.parse_args()
    if {"ro-g", "ro-s", "ro-s-oracle"} & set(args.policies) and args.ro_pool is None:
        raise ValueError("ro-g, ro-s and ro-s-oracle need --ro-pool")
    if {"ro-s", "ro-s-oracle"} & set(args.policies) and args.ro_beta is None:
        raise ValueError("ro-s and ro-s-oracle need --ro-beta")
    if ("ro-s-oracle" in args.policies) != (args.true_lengths is not None):
        raise ValueError("--true-lengths goes with ro-s-oracle, and only with it")

    endpoints = endpoints_from(args.endpoint)
    names = tuple(endpoints)
    churn = sorted(((kind, spec.split("@")[0], int(spec.split("@")[1]))
                    for kind, specs in (("join", args.join), ("leave", args.leave)) for spec in specs),
                   key=lambda event: event[2])
    if (len({worker for _, worker, _ in churn}) != len(churn) or len(names) - len(churn) < 2 or
            any(worker not in names or not 100 <= index < 1000 for _, worker, index in churn)):
        raise ValueError("Each churn worker must be a distinct fleet endpoint with an index in [100, 1000), "
                         "and at least two devices must stay")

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
        trace.append((index, row["arrival_s"], row["id"], chat_body(item, row["max_tokens"])))
    true_lengths = read(args.true_lengths)["lengths"] if args.true_lengths else None
    if true_lengths and any(set(names) - set(true_lengths.get(k, {})) for k in keys):
        raise ValueError("--true-lengths must give every plan request a length on every fleet device")

    args.rate, args.pattern, args.seed = plan["rate"], plan["pattern"], plan["seed"]
    args.deadline = DEADLINE
    args.out.mkdir(parents=True, exist_ok=True)
    specification = {"plan_sha256": digest(args.plan), "models_sha256": digest(args.models),
                     "capability_sha256": digest(args.capability_model), "ep_bundle_sha256": digest(args.ep_bundle),
                     "anchors_sha256": sorted(digest(p) for p in args.anchor),
                     "endpoints": endpoints, "deadline": DEADLINE, "timeout": args.timeout,
                     "max_inflight": args.max_inflight, "generation": GENERATION, "templates_sha256": templates,
                     "deployment": deployment, "hardware": hw,
                     "churn": [{"kind": k, "worker": w, "index": i} for k, w, i in churn]}

    def manifest_for(policy):
        """Run conditions recorded in <out>/<policy>/experiment.json; rollout settings only where used."""
        spec = dict(specification)
        if policy in ("ro-g", "ro-s", "ro-s-oracle"):
            spec.update(ro_pool_sha256=digest(args.ro_pool), ro_beta=args.ro_beta)
        if policy in ("ro-s", "ro-s-oracle"):
            spec["ros"] = {"q": args.ros_q, "m": args.ros_m}
        if policy == "ro-s-oracle":
            spec["true_lengths_sha256"] = digest(args.true_lengths)
        return spec

    pending = [p for p in args.policies if not (args.out / p / "result.json").exists()]
    for policy in pending:          # check every manifest before running anything
        manifest = args.out / policy / "experiment.json"
        if manifest.exists() and read(manifest) != manifest_for(policy):
            raise ValueError(f"{manifest} was written under different conditions")

    predictor = LinearLengthPredictor(bundle["predictor"])
    remainder = ClassRemainder(bundle["class_lengths"])
    embedder = HttpEmbedder(bundle["template_url"], bundle["embed_url"])
    for policy in args.policies:
        def factory(policy=policy):
            if policy == "goodserve":
                router = GoodServeDispatch(profile, hw)
            elif policy == "tail-capability-prior":
                router = TailShapeRouter(profile, metadata, capability, hardware=hw, policy_name=policy)
            elif policy == "ep-capability":
                router = PrefetchEmbedProgressRouter(profile, metadata, capability, hw, predictor, remainder, embedder, policy)
            elif policy == "ro-g":
                router = ROGRouter(profile, metadata, hw, predictor, remainder, embedder, policy,
                                   read(args.ro_pool), plan["rate"], plan["seed"], beta=args.ro_beta)
            elif policy == "ro-s":
                router = ROSRouter(profile, metadata, hw, predictor, remainder, embedder, policy,
                                   read(args.ro_pool), plan["rate"], plan["seed"], beta=args.ro_beta,
                                   q=args.ros_q, m=args.ros_m)
            elif policy == "ro-s-oracle":
                router = TrueLengthROSRouter(profile, metadata, hw, predictor, remainder, embedder, policy,
                                             read(args.ro_pool), plan["rate"], plan["seed"], beta=args.ro_beta,
                                             q=args.ros_q, m=args.ros_m, true_lengths=true_lengths)
            elif policy == "ep-ect":
                router = PrefetchEmbedProgressRouter(profile, metadata, ECT_MODEL, hw, predictor, remainder, embedder, policy)
            else:
                router = Router(profile, policy)
            for kind, worker, index in churn:
                (router.schedule_worker_join if kind == "join" else router.schedule_worker_leave)(worker, index)
            return router

        if policy in pending:
            (args.out / policy).mkdir(exist_ok=True)
            write_json(args.out / policy / "experiment.json", manifest_for(policy))
        result = run_policy(args.out, args, policy, trace, profile, factory)
        print(policy, result["overall"]["successful"], "successful, p95", result["overall"]["turnaround_s"]["p95"],
              dict(Counter(result["routes"])), flush=True)


if __name__ == "__main__":
    main()
