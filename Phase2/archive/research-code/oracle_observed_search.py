"""Hindsight search with only physically observed request/device pairs."""

import argparse
import json
from pathlib import Path

from online_experiment import write_json
from oracle_headroom import load
from oracle_search import WORKERS, evaluate, run


def analyze(root, headroom, iterations, tail_guard=False):
    plan, physical = load(root)
    allowed = [set() for _ in plan["requests"]]
    for rows in physical.values():
        for row in rows:
            allowed[row["request_id"]].add(WORKERS.index(row["endpoint"]))
    service = [[headroom["diagnostic_service_matrix_s"][str(i)][w] for w in WORKERS]
               for i in range(len(allowed))]
    arrivals = [row["arrival_s"] for row in plan["requests"]]
    starts = [[WORKERS.index(row["endpoint"]) for row in physical[name]]
              for name in ("goodserve-dispatch", "ect", "empirical-mean")]
    reference = evaluate(starts[0], arrivals, service)
    best, history = run(plan, service, starts, reference, iterations, True, allowed,
                        tail_guard=tail_guard)
    return {"interpretation": "Modeled hindsight schedule restricted to physically observed request/device service; still not deployable",
            "tail_guard": tail_guard,
            "allowed_pair_counts": {str(k): sum(len(v) == k for v in allowed) for k in (1, 2, 3)},
            "iterations_per_restart": iterations,
            "goodserve_reference": {key: reference[key] for key in
                                    ("p95_s", "p99_s", "top_20_mean_s", "mean_s", "slo_misses")},
            "best": best, "history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "headroom", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--tail-guard", action="store_true")
    args = parser.parse_args()
    result = analyze(args.root, json.loads(args.headroom.read_text(encoding="utf-8")),
                     args.iterations, args.tail_guard)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({key: result["best"][key] for key in
           ("p95_s", "p99_s", "top_20_mean_s", "mean_s", "slo_misses")})


if __name__ == "__main__":
    main()
