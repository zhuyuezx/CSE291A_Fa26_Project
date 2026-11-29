"""Physical replay of the frozen direct full-trace tail routing policy."""

import argparse
from pathlib import Path

from dispatch_benchmark import benchmark
from fit_queue_prior import demands_for
from online_tail_calibration import BatchCalibration
from queue_aware_prior import RouteContext
from router import Router
from tail_shape_policy import choose_fast


POLICIES = ("tail-direct-prior", "tail-direct-online",
            "tail-capability-prior", "tail-capability-online")


class TailShapeRouter(Router):
    def __init__(self, profile, metadata, model, learner=None, demands=None,
                 hardware=None, policy_name=None):
        super().__init__(profile, policy_name or
                         ("tail-direct-online" if learner else "tail-direct-prior"))
        self.metadata = metadata
        self.weights = tuple(model["weights"])
        self.capability = bool(model.get("capability_features", False))
        self.tail_target = float(model["target_s"])
        self.learner = learner
        self.demands = demands
        self.hardware = hardware
        self.decision_snapshot = learner.latest if learner else None

    def estimate_service(self, workload, available):
        if self.learner is None:
            return super().estimate_service(workload, available)
        # reserve() holds the router lock through choose(), so this snapshot
        # remains consistent for one decision even if a new one is published.
        snapshot = self.decision_snapshot = self.learner.latest
        demand = self.demands[workload]
        kind = self.metadata[workload]["cls"]
        output = min(demand.cap, demand.output * snapshot.output_scale[kind])
        return {name: (demand.inputs / self.hardware[name]["prefill_tps"] *
                       snapshot.prefill_scale[name] +
                       output / self.hardware[name]["decode_tps"] *
                       snapshot.decode_scale[name] +
                       self.hardware[name]["health_rtt_s"])
                for name in available}

    def choose(self, workload, now, service):
        waits = {}
        for name in service:
            queue = self.queues[name]
            remaining = sum(job.service_s for job in queue)
            if queue and queue[0].started is not None:
                remaining -= min(queue[0].service_s, now - queue[0].started)
            waits[name] = max(0., remaining)
        long_output = self.metadata[workload]["max_tokens"] >= 512
        worker, scores = choose_fast(service, waits, long_output,
                                     self.weights[:12], self.tail_target)
        if self.capability:
            max_prefill = max(self.hardware[name]["prefill_tps"] for name in service)
            max_decode = max(self.hardware[name]["decode_tps"] for name in service)
            for name in service:
                scores[name] += (
                    self.weights[12] * (not long_output) *
                    self.hardware[name]["decode_tps"] / max_decode +
                    self.weights[13] * long_output *
                    self.hardware[name]["prefill_tps"] / max_prefill)
            worker = min(scores, key=scores.get)
        completion = {name: waits[name] + service[name] for name in service}
        version = self.decision_snapshot.version if self.learner else 0
        return worker, completion, RouteContext((), now, version,
                                               {"model_scores": scores})


def build(profile, metadata, baseline, candidate):
    capability = candidate.get("capability_features", False)
    purpose = ("frozen prior-trained direct capability tail router" if capability
               else "frozen prior-trained direct tail router")
    width = 14 if capability else 12
    if (candidate.get("purpose") != purpose
            or not candidate.get("monotone_backlog")
            or candidate.get("training_ids") != baseline.get("training_ids")
            or candidate.get("output_prior_selection") != baseline.get("output_prior_selection")
            or len(candidate.get("weights", [])) != width
            or candidate.get("target_s", 0) <= 0
            or set(metadata) & set(candidate["training_ids"])):
        raise ValueError("Direct policy is not frozen or disjoint from evaluation")
    demands = demands_for(metadata, metadata, baseline["output_model"])
    def factory(policy, checkpoints):
        expected = ("tail-capability-" if capability else "tail-direct-")
        if not policy.startswith(expected):
            raise ValueError("Policy name does not match the frozen candidate")
        learner = (BatchCalibration(tuple(profile), baseline["hardware"], metadata,
                                    demands, len(metadata), checkpoints)
                   if policy.endswith("-online") else None)
        return (TailShapeRouter(profile, metadata, candidate, learner, demands,
                                baseline["hardware"], policy), learner)
    return factory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "plan", "models", "out", "candidate-models",
                  "reference-manifest"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--endpoint", action="append", required=True)
    parser.add_argument("--policies", nargs="+", choices=POLICIES,
                        default=POLICIES)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--max-inflight", type=int, default=64)
    parser.add_argument("--join-at", type=int)
    parser.add_argument("--joining-anchor", type=Path)
    parser.add_argument("--joining-anchor-mode", choices=("grid", "quick"), default="grid")
    parser.add_argument("--leave-at", type=int)
    parser.add_argument("--leaving-worker", choices=("C1", "C2", "C3"))
    benchmark(parser.parse_args(), candidate_build=build)


if __name__ == "__main__":
    main()
