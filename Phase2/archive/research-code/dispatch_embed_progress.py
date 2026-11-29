"""Physical replay of candidate EP and its information-matched baselines.

Policies: ect (frozen ridge estimates), tail-capability-prior (frozen learned
score), ep-capability (frozen capability score with serving-model embedding
length prediction and progress-aware running-job remainder), and ep-ect (ECT
given the same embedding and progress information). The frozen EP bundle pins
the predictor, class length distributions, embedding endpoints and the
SHA-256 of the plan, baseline models and capability model.
"""

import argparse
import hashlib
import json
from pathlib import Path

from dispatch_benchmark import benchmark
from dispatch_tail_shape import TailShapeRouter
from embed_progress_router import (ClassRemainder, EmbedProgressRouter, HttpEmbedder,
                                   LinearLengthPredictor)
from router import Router

POLICIES = ("ect", "tail-capability-prior", "ep-capability", "ep-ect")
ECT_MODEL = {"weights": [1., 1.] + [0.] * 10, "target_s": 50., "capability_features": False}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "plan", "models", "candidate-models", "capability-model",
                  "reference-manifest", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--endpoint", action="append", required=True)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--timeout", type=float, default=5400)
    parser.add_argument("--max-inflight", type=int, default=256)
    parser.add_argument("--join-at", type=int)
    parser.add_argument("--joining-anchor", type=Path)
    parser.add_argument("--joining-anchor-mode", choices=("grid", "quick"), default="grid")
    parser.add_argument("--leave-at", type=int)
    parser.add_argument("--leaving-worker", choices=("C1", "C2", "C3"))
    args = parser.parse_args()
    bundle = json.loads(args.candidate_models.read_text(encoding="utf-8"))
    capability = json.loads(args.capability_model.read_text(encoding="utf-8"))
    if (bundle["plan_sha256"] != digest(args.plan) or bundle["models_sha256"] != digest(args.models)
            or bundle["capability_sha256"] != digest(args.capability_model)):
        raise ValueError("A frozen EP input changed after the bundle was frozen")
    predictor = LinearLengthPredictor(bundle["predictor"])
    remainder = ClassRemainder(bundle["class_lengths"])
    embedder = HttpEmbedder(bundle["template_url"], bundle["embed_url"])

    def candidate_build(profile, metadata, baseline, _bundle):
        hardware = baseline["hardware"]

        def factory(policy, checkpoints):
            if policy == "ect":
                return Router(profile, "ect"), None
            if policy == "tail-capability-prior":
                return TailShapeRouter(profile, metadata, capability, hardware=hardware,
                                       policy_name=policy), None
            if policy == "ep-capability":
                return EmbedProgressRouter(profile, metadata, capability, hardware, predictor,
                                           remainder, embedder, policy), None
            if policy == "ep-ect":
                return EmbedProgressRouter(profile, metadata, ECT_MODEL, hardware, predictor,
                                           remainder, embedder, policy), None
            raise ValueError(policy)
        return factory

    benchmark(args, candidate_build=candidate_build)


if __name__ == "__main__":
    main()
