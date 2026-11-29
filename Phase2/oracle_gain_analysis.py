"""Explain the hindsight assignments that change old-400 p95."""

import argparse
from collections import Counter
import json
from pathlib import Path

from oracle_search import WORKERS, p95


def trace(plan, service, routes):
    available = [0., 0., 0.]
    rows = []
    for index, request in enumerate(plan["requests"]):
        now, worker = request["arrival_s"], WORKERS.index(routes[index])
        choices = [max(available[j], now) - now + service[index][j] for j in range(3)]
        response = choices[worker]
        queue = max(0., available[worker] - now)
        available[worker] = now + response
        rows.append({"response_s": response, "queue_s": queue,
                     "immediate_rank": 1 + sum(choice < response - 1e-9 for choice in choices),
                     "immediate_best_s": min(choices)})
    return rows


def analyze(root, headroom, observed_search):
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    goodserve = json.loads((root / "results" / "goodserve-dispatch" / "result.json").read_text(
        encoding="utf-8"))
    physical = json.loads((root / "results" / "goodserve-dispatch" / goodserve["attempt"] /
                           "requests.json").read_text(encoding="utf-8"))["requests"]
    baseline_routes = [row["endpoint"] for row in physical]
    best_routes = observed_search["best"]["routes"]
    service = [[headroom["diagnostic_service_matrix_s"][str(i)][w] for w in WORKERS]
               for i in range(400)]
    baseline = trace(plan, service, baseline_routes)
    best = trace(plan, service, best_routes)
    changed = [i for i in range(400) if baseline_routes[i] != best_routes[i]]
    top = sorted(range(400), key=lambda i: baseline[i]["response_s"])[-20:]
    baseline_sorted = sorted(row["response_s"] for row in baseline)
    best_sorted = sorted(row["response_s"] for row in best)
    return {"changed_assignments": len(changed),
            "changes_by_class": dict(Counter(plan["requests"][i]["class"] for i in changed)),
            "moves": dict(Counter(f"{baseline_routes[i]}->{best_routes[i]}" for i in changed)),
            "oracle_non_greedy_immediate_choices": sum(row["immediate_rank"] > 1 for row in best),
            "baseline_non_greedy_immediate_choices": sum(row["immediate_rank"] > 1 for row in baseline),
            "baseline_p95_s": p95([row["response_s"] for row in baseline]),
            "hindsight_p95_s": p95([row["response_s"] for row in best]),
            "baseline_p99_s": baseline_sorted[395],
            "hindsight_p99_s": best_sorted[395],
            "baseline_top20_mean_s": sum(baseline_sorted[-20:]) / 20,
            "hindsight_top20_mean_s": sum(best_sorted[-20:]) / 20,
            "baseline_top20_hindsight_gain_s": [
                {"request_id": i, "class": plan["requests"][i]["class"],
                 "baseline_route": baseline_routes[i], "hindsight_route": best_routes[i],
                 "baseline_response_s": baseline[i]["response_s"],
                 "hindsight_response_s": best[i]["response_s"],
                 "baseline_queue_s": baseline[i]["queue_s"],
                 "hindsight_queue_s": best[i]["queue_s"]} for i in top]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "headroom", "search"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root, json.loads(args.headroom.read_text(encoding="utf-8")),
                     json.loads(args.search.read_text(encoding="utf-8")))
    print(json.dumps({key: value for key, value in result.items()
                      if key != "baseline_top20_hindsight_gain_s"}, indent=2))
    for row in result["baseline_top20_hindsight_gain_s"]:
        print(row)


if __name__ == "__main__":
    main()
