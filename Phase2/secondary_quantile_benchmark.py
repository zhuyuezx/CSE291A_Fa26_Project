"""Independent follow-up: original and quantile-adjusted CPU routing.

The quantile candidate was conceived after the first physical test began.
Its separate held-out plan and model were frozen before this script can run.
No online feedback or first-test outcome enters the four routing policies.
"""

import argparse
import hashlib
import json
from pathlib import Path

from dispatch_benchmark import benchmark
from dispatch_tail_shape import TailShapeRouter
from fit_queue_prior import demands_for
from router import Router


POLICIES = ("ect", "tail-capability-prior", "quantile-ect",
            "quantile-capability-prior")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class QuantileECT(Router):
    def __init__(self, profile, service):
        super().__init__(profile, "ect")
        self.quantile_service = service

    def estimate_service(self, workload, available):
        return {name: self.quantile_service[name][workload]
                for name in available}


class QuantilePrior(TailShapeRouter):
    def __init__(self, profile, metadata, model, hardware, service):
        super().__init__(profile, metadata, model, hardware=hardware,
                         policy_name="quantile-capability-prior")
        self.quantile_service = service

    def estimate_service(self, workload, available):
        return {name: self.quantile_service[name][workload]
                for name in available}


def build(profile, metadata, baseline, quantile, capability):
    if (quantile["quantile"] != .8 or
            quantile["minimum_output_cap_for_floor"] != 512 or
            not capability["capability_features"] or
            len(capability["weights"]) != 14 or
            set(metadata) & set(baseline["training_ids"])):
        raise ValueError("Secondary models or split are invalid")
    original = demands_for(metadata, metadata, baseline["output_model"])
    floors = quantile["class_floor_tokens"]
    if any(item["cls"] not in floors for item in metadata.values()):
        raise ValueError("A secondary request class lacks training support")
    service = {name: {} for name in profile}
    for workload, demand in original.items():
        item = metadata[workload]
        output = (min(demand.cap, max(demand.output, floors[item["cls"]]))
                  if demand.cap >= 512 else demand.output)
        for name in profile:
            hw = baseline["hardware"][name]
            service[name][workload] = (demand.inputs / hw["prefill_tps"] +
                                       output / hw["decode_tps"] +
                                       hw["health_rtt_s"])

    def factory(policy, checkpoints):
        if policy == "ect":
            return Router(profile, "ect"), None
        if policy == "tail-capability-prior":
            return TailShapeRouter(profile, metadata, capability,
                                   hardware=baseline["hardware"],
                                   policy_name=policy), None
        if policy == "quantile-ect":
            return QuantileECT(profile, service), None
        if policy == "quantile-capability-prior":
            return QuantilePrior(profile, metadata, capability,
                                 baseline["hardware"], service), None
        raise ValueError(f"Unexpected secondary policy {policy}")
    return factory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "plan", "models", "candidate-models",
                  "capability-model", "reference-manifest", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--endpoint", action="append", required=True)
    parser.add_argument("--policies", nargs="+", choices=POLICIES,
                        default=POLICIES)
    parser.add_argument("--timeout", type=float, default=5400)
    parser.add_argument("--max-inflight", type=int, default=256)
    args = parser.parse_args()
    q = json.loads(args.candidate_models.read_text(encoding="utf-8"))
    cap = json.loads(args.capability_model.read_text(encoding="utf-8"))
    if (q["secondary_plan_sha256"] != digest(args.plan) or
            q["baseline_model_sha256"] != digest(args.models) or
            q["capability_model_sha256"] != digest(args.capability_model)):
        raise ValueError("A frozen secondary input changed after selection")

    def candidate_build(profile, metadata, baseline, quantile):
        return build(profile, metadata, baseline, quantile, cap)

    benchmark(args, candidate_build=candidate_build)


if __name__ == "__main__":
    main()
