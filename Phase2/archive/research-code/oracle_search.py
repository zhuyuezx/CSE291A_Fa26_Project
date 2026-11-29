"""Search feasible hindsight assignments on the *historical diagnostic trace*.

This is an offline ceiling estimate, never a deployable routing policy. It
reads outcomes from the previous 400-request test and must not tune a method
that is subsequently evaluated on those same requests.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean

from online_experiment import write_json


WORKERS = ("C1", "C2", "C3")
POLICIES = ("ect", "goodserve-dispatch", "empirical-mean", "empirical-tail",
            "fifo", "round-robin", "lodestar-ttft", "freshness-risk")


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def evaluate(routes, arrivals, service):
    available = [0., 0., 0.]
    response = []
    for i, worker in enumerate(routes):
        finish = max(arrivals[i], available[worker]) + service[i][worker]
        available[worker] = finish
        response.append(finish - arrivals[i])
    ranked = sorted(response)
    return {"p95_s": ranked[math.ceil(.95 * len(ranked)) - 1],
            "p99_s": ranked[math.ceil(.99 * len(ranked)) - 1],
            "mean_s": mean(response), "slo_misses": sum(t > 25. for t in response),
            "top_20_mean_s": mean(ranked[-20:]), "response": response}


def score(metrics, max_misses, mean_reference, constrained, tail_reference=None):
    # The small smooth terms guide search across p95 plateaus.
    cost = metrics["p95_s"] + .02 * metrics["top_20_mean_s"]
    if constrained:
        cost += 3. * max(0, metrics["slo_misses"] - max_misses)
        cost += .5 * max(0., metrics["mean_s"] - mean_reference)
        if tail_reference is not None:
            cost += 3. * max(0., metrics["p99_s"] - tail_reference["p99_s"])
            cost += 3. * max(0., metrics["top_20_mean_s"] - tail_reference["top_20_mean_s"])
    return cost


def run(plan, service, seeds, reference, iterations, constrained, allowed=None,
        tail_guard=False):
    arrivals = [row["arrival_s"] for row in plan["requests"]]
    max_misses, mean_reference = reference["slo_misses"], reference["mean_s"]
    best = None
    history = []
    for restart, start in enumerate(seeds):
        rng = random.Random(2411 + restart + (100 if constrained else 0))
        current = start.copy()
        metrics = evaluate(current, arrivals, service)
        tail_reference = reference if tail_guard else None
        value = score(metrics, max_misses, mean_reference, constrained, tail_reference)
        if (not constrained or
                (metrics["slo_misses"] <= max_misses and metrics["mean_s"] <= mean_reference and
                 (not tail_guard or (metrics["p99_s"] <= reference["p99_s"] and
                                     metrics["top_20_mean_s"] <= reference["top_20_mean_s"])))):
            if best is None or (metrics["p95_s"], metrics["mean_s"]) < (best["p95_s"], best["mean_s"]):
                best = {"p95_s": metrics["p95_s"], "mean_s": metrics["mean_s"],
                        "slo_misses": metrics["slo_misses"],
                        "p99_s": metrics["p99_s"],
                        "top_20_mean_s": metrics["top_20_mean_s"],
                        "routes": [WORKERS[w] for w in current],
                        "restart": restart, "iteration": -1}
        for step in range(iterations):
            if rng.random() < .6:
                # Most candidates affect a slow request or its queue predecessor.
                tail = sorted(range(len(current)), key=metrics["response"].__getitem__)[-50:]
                index = rng.choice(tail)
                index = max(0, index - rng.randrange(0, 5))
            else:
                index = rng.randrange(len(current))
            proposal = current.copy()
            if rng.random() < .2:
                other = rng.randrange(len(current))
                proposal[index], proposal[other] = proposal[other], proposal[index]
                if allowed is not None and (proposal[index] not in allowed[index] or
                                            proposal[other] not in allowed[other]):
                    continue
            else:
                choices = [w for w in range(3) if w != proposal[index] and
                           (allowed is None or w in allowed[index])]
                if not choices:
                    continue
                proposal[index] = rng.choice(choices)
            candidate = evaluate(proposal, arrivals, service)
            candidate_score = score(candidate, max_misses, mean_reference, constrained,
                                    tail_reference)
            temperature = .05 + 2.5 * (1 - step / iterations) ** 2
            if candidate_score < value or rng.random() < math.exp(min(0., (value - candidate_score) / temperature)):
                current, metrics, value = proposal, candidate, candidate_score
            valid = (not constrained or
                     (metrics["slo_misses"] <= max_misses and metrics["mean_s"] <= mean_reference and
                      (not tail_guard or (metrics["p99_s"] <= reference["p99_s"] and
                                          metrics["top_20_mean_s"] <= reference["top_20_mean_s"]))))
            if valid and (best is None or (metrics["p95_s"], metrics["mean_s"]) <
                          (best["p95_s"], best["mean_s"])):
                best = {"p95_s": metrics["p95_s"], "mean_s": metrics["mean_s"],
                        "slo_misses": metrics["slo_misses"],
                        "p99_s": metrics["p99_s"],
                        "top_20_mean_s": metrics["top_20_mean_s"],
                        "routes": [WORKERS[w] for w in current],
                        "restart": restart, "iteration": step}
        history.append({"restart": restart, "final_p95_s": metrics["p95_s"],
                        "final_misses": metrics["slo_misses"]})
    return best, history


def analyze(root, headroom, iterations):
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    if headroom["plan_sha256"] != hashlib.sha256((root / "plan.json").read_bytes()).hexdigest():
        raise ValueError("The service matrix must belong to the same historical plan")
    service = [[headroom["diagnostic_service_matrix_s"][str(i)][w] for w in WORKERS]
               for i in range(len(plan["requests"]))]
    arrivals = [row["arrival_s"] for row in plan["requests"]]
    routes = {}
    validation = {}
    for policy in POLICIES:
        group = "candidate-results" if policy.startswith("empirical-") else "results"
        result = json.loads((root / group / policy / "result.json").read_text(encoding="utf-8"))
        rows = json.loads((root / group / policy / result["attempt"] / "requests.json").read_text(
            encoding="utf-8"))["requests"]
        routes[policy] = [WORKERS.index(row["endpoint"]) for row in rows]
        modeled = evaluate(routes[policy], arrivals, service)
        physical = p95([row["turnaround_s"] for row in rows])
        if abs(modeled["p95_s"] - physical) > .05 * physical:
            raise ValueError(f"Service-matrix replay diverges from the physical {policy} p95")
        validation[policy] = {"modeled_p95_s": modeled["p95_s"], "physical_p95_s": physical,
                              "modeled_mean_s": modeled["mean_s"],
                              "modeled_slo_misses": modeled["slo_misses"]}
    reference = evaluate(routes["goodserve-dispatch"], arrivals, service)
    ect_reference = evaluate(routes["ect"], arrivals, service)
    starts = [routes[name] for name in ("goodserve-dispatch", "ect", "empirical-mean")]
    free_best, free_history = run(plan, service, starts, reference, iterations, False)
    constrained_best, constrained_history = run(plan, service, starts, reference, iterations, True)
    strict_best, strict_history = run(plan, service, starts, ect_reference, iterations, True)
    return {"interpretation": "Offline hindsight search on historical test outcomes; feasible modeled schedules, not a deployable policy or exact optimum",
            "iterations_per_restart": iterations, "baseline_replay_validation": validation,
            "no_queue_modeled_floor_s": headroom["ideal_no_queue"]["modeled_missing_p95_s"],
            "unconstrained_feasible_search": free_best,
            "slo_and_mean_constrained_feasible_search": constrained_best,
            "ect_mean_and_slo_constrained_feasible_search": strict_best,
            "unconstrained_restarts": free_history, "constrained_restarts": constrained_history,
            "ect_constrained_restarts": strict_history,
            "reference_max_slo_misses": reference["slo_misses"],
            "reference_mean_s": reference["mean_s"],
            "ect_reference_mean_s": ect_reference["mean_s"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "headroom", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=30000)
    args = parser.parse_args()
    headroom = json.loads(args.headroom.read_text(encoding="utf-8"))
    result = analyze(args.root, headroom, args.iterations)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({"floor": result["no_queue_modeled_floor_s"],
           "free_search": result["unconstrained_feasible_search"]["p95_s"],
           "constrained_search": result["slo_and_mean_constrained_feasible_search"]["p95_s"],
           "ect_mean_constrained_search": result["ect_mean_and_slo_constrained_feasible_search"]["p95_s"],
           "reference": result["baseline_replay_validation"]["goodserve-dispatch"]})


if __name__ == "__main__":
    main()
