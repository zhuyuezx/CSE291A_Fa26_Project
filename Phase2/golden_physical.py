"""Post hoc golden-gap check on the frozen physical 1,000-request trace.

Rebuilds the same service matrix as frozen_full_hindsight.py (ECT-run output
lengths, train-measured hardware rates) and reruns the guarded and
unconstrained hindsight searches with a much larger budget, warm-started from
the physical routes and the earlier refined schedules. Diagnostic only: it
reads frozen test outcomes and must not be used to select a method.
"""

import argparse
import json
from pathlib import Path

from frozen_full_hindsight import POLICIES, WORKERS, read, rows
from online_experiment import write_json
from oracle_search import evaluate, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "model", "eval-root", "refined", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=40000)
    a = parser.parse_args()
    plan, model = read(a.plan), read(a.model)
    records = {n: rows(a.eval_root, f, plan) for n, f in POLICIES.items()}
    hw = model["hardware"]
    service = [[r["prompt_tokens"] / hw[w]["prefill_tps"] + r["output_tokens"] / hw[w]["decode_tps"]
                + hw[w]["health_rtt_s"] for w in WORKERS] for r in records["ect"]]
    arrivals = [x["arrival_s"] for x in plan["requests"]]
    routes = {n: [WORKERS.index(r["endpoint"]) for r in rr] for n, rr in records.items()}
    modeled = {n: {k: v for k, v in evaluate(r, arrivals, service).items() if k != "response"}
               for n, r in routes.items()}
    refined = read(a.refined)
    starts = [routes[n] for n in ("ect", "prior", "goodserve")] + [
        [WORKERS.index(w) for w in refined[k]["routes"]]
        for k in ("free_hindsight", "guarded_hindsight")]
    out = {"scope": "Post hoc diagnostic on the frozen physical trace; not for method selection",
           "iterations_per_restart": a.iterations, "modeled": modeled}
    for name, constrained, guard in (("guarded", True, True), ("unconstrained", False, False)):
        best, _ = run(plan, service, starts, modeled["ect"], a.iterations, constrained,
                      tail_guard=guard)
        out[name] = {k: v for k, v in best.items() if k != "routes"}
        print(name, out[name], flush=True)
    write_json(a.out, out)
    print("modeled", {n: round(m["p95_s"], 2) for n, m in modeled.items()})


if __name__ == "__main__":
    main()
