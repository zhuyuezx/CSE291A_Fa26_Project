"""Audit whether the hindsight gain relies on imputed worker service."""

import argparse
from collections import Counter
import json
from pathlib import Path

from oracle_headroom import load
from oracle_search import WORKERS, evaluate


def audit(root, headroom_path, search_path):
    plan, physical = load(root)
    observed = {i: {row["endpoint"] for rows in physical.values() for row in rows
                    if row["request_id"] == i} for i in range(400)}
    headroom = json.loads(headroom_path.read_text(encoding="utf-8"))
    search = json.loads(search_path.read_text(encoding="utf-8"))
    service = [[headroom["diagnostic_service_matrix_s"][str(i)][w] for w in WORKERS]
               for i in range(400)]
    arrivals = [row["arrival_s"] for row in plan["requests"]]
    result = {}
    for name in ("unconstrained_feasible_search", "slo_and_mean_constrained_feasible_search",
                 "ect_mean_and_slo_constrained_feasible_search"):
        routes = search[name]["routes"]
        metrics = evaluate([WORKERS.index(w) for w in routes], arrivals, service)
        response = metrics["response"]
        imputed = {i for i, w in enumerate(routes) if w not in observed[i]}
        top20 = sorted(range(400), key=response.__getitem__)[-20:]
        result[name] = {"selected_imputed_count": len(imputed),
                        "top20_selected_imputed_count": len(imputed.intersection(top20)),
                        "selected_imputed_classes": dict(Counter(plan["requests"][i]["class"]
                                                          for i in imputed)),
                        "p95_s": metrics["p95_s"]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "headroom", "search"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.headroom, args.search), indent=2))


if __name__ == "__main__":
    main()
