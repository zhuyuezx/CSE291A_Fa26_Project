"""Run a paired, live comparison of calibration and routing baselines."""

import argparse
from copy import deepcopy
from http.server import ThreadingHTTPServer
import json
import math
from pathlib import Path
import random
from statistics import median
from threading import Thread

from pilot import WORKLOADS, load, make_trace, replay_options, validate_replay_options
from router import Handler, Router


class ReplayHandler(Handler):
    def log_message(self, format, *args):
        # Every request is already recorded in the replay output.
        pass


def calibration(profile):
    """Fit the same table with one sample per cell and with all supplied samples."""
    sparse, dense = deepcopy(profile), deepcopy(profile)
    costs = {"sparse": 0.0, "dense": 0.0}
    for name, endpoint in profile.items():
        for workload in WORKLOADS:
            rows = endpoint["samples"][workload]
            if len(rows) < 2 or any(not row["ok"] for row in rows):
                raise ValueError(f"{name}/{workload} requires at least two successful repetitions")
            times = [row["e2e_s"] for row in rows]
            if any(not math.isfinite(s) or s <= 0 for s in times):
                raise ValueError(f"{name}/{workload} requires finite positive service durations")
            sparse[name]["service_s"][workload] = times[0]
            dense[name]["service_s"][workload] = median(times)
            costs["sparse"] += times[0]
            costs["dense"] += sum(times)
    return sparse, dense, costs


def replay(args, trace, profile, policy, router=None):
    audit = [] if args.audit_routing else None
    router = router if router is not None else Router(profile, policy, audit)
    router.audit = audit
    with ThreadingHTTPServer(("127.0.0.1", 0), ReplayHandler) as server:
        server.router = router
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            args.url = f"http://127.0.0.1:{server.server_port}"
            summary = load(args, trace)
            with router.changed:
                summary["router_drained"] = router.changed.wait_for(
                    lambda: not router.pending and all(not queue for queue in router.queues.values()), timeout=5
                )
                return summary, list(audit) if audit is not None else None
        finally:
            server.shutdown()
            thread.join()


def state_scores(state, profile):
    scores = {}
    for name, queue in state["queues"].items():
        service = profile[name]["service_s"]
        queued = [service[workload] for workload in queue["workloads"]]
        remaining = sum(queued)
        if queue["elapsed_s"] is not None:
            remaining -= min(queued[0], queue["elapsed_s"])
        scores[name] = remaining + service[state["workload"]]
    return scores


def write_audit(path, states, sparse, dense, policy, actual_table):
    disagreements = 0
    for state in states:
        left, right = state_scores(state, sparse), state_scores(state, dense)
        active = left if actual_table == "sparse" else right
        if active != state["scores_s"]:
            raise RuntimeError("queue snapshot does not reproduce recorded dispatch scores")
        if policy == "ect" and state["endpoint"] != min(active, key=active.get):
            raise RuntimeError("queue snapshot does not reproduce the recorded ECT decision")
        state["sparse_scores_s"], state["dense_scores_s"] = left, right
        state["sparse_endpoint"] = min(left, key=left.get)
        state["dense_endpoint"] = min(right, key=right.get)
        disagreements += state["sparse_endpoint"] != state["dense_endpoint"]
    path.write_text(json.dumps(states, indent=2) + "\n", encoding="utf-8")
    return disagreements


def paired_comparison(out_dir, first, second):
    left, right = [
        json.loads((out_dir / row["trace_file"]).read_text(encoding="utf-8"))["requests"]
        for row in (first, second)
    ]
    fields = ("request_id", "arrival_s", "workload", "max_output_tokens")
    if ([tuple(row[key] for key in fields) for row in left] !=
            [tuple(row[key] for key in fields) for row in right]):
        raise ValueError("paired comparisons must share the same planned requests")
    placements = [(a["endpoint"], b["endpoint"]) for a, b in zip(left, right)
                  if a.get("endpoint") is not None and b.get("endpoint") is not None]
    comparison = {
        "repeat": first["repeat"],
        "pattern": first["pattern"],
        "first_policy": first["policy"],
        "second_policy": second["policy"],
        "requests": len(left),
        "comparable_routes": len(placements),
        "different_routes": sum(a != b for a, b in placements),
        "second_minus_first_deadline_fraction": second["deadline_fraction"] - first["deadline_fraction"],
    }
    for metric in ("p95_e2e_s", "p95_turnaround_s"):
        a, b = first[metric], second[metric]
        comparison["first_minus_second_" + metric] = a - b if a is not None and b is not None else None
    if "routing_audit_file" in first and "routing_audit_file" in second:
        orders = []
        for row in (first, second):
            states = json.loads((out_dir / row["routing_audit_file"]).read_text(encoding="utf-8"))
            orders.append([state["request_id"] for state in states])
        expected = {str(row["request_id"]) for row in left}
        complete = all(len(order) == len(expected) and set(order) == expected for order in orders)
        comparison["identical_reservation_order"] = orders[0] == orders[1] if complete else None
    return comparison


def run(args, profile, policies):
    sparse, dense, costs = calibration(profile)
    args.out_dir.mkdir(parents=True)
    manifest = {
        "profile": str(args.profile), "endpoints": list(profile),
        "calibration_cost_device_s": costs, "requested_repeats": args.reps,
        "runs": [], "paired_calibration": [], "paired_dense_control": [],
    }
    out = args.out_dir / "summary.json"
    order = random.Random(args.seed)
    for repeat in range(args.reps):
        for pattern in args.patterns:
            replay_args = argparse.Namespace(**vars(args))
            replay_args.seed = args.seed + repeat
            replay_args.pattern = pattern
            trace = make_trace(replay_args)
            sequence = list(policies)
            order.shuffle(sequence)
            pair = {}
            for label in sequence:
                index = len(manifest["runs"])
                replay_args.out = args.out_dir / f"replay-{index:03d}.json"
                print(f"repeat {repeat + 1}, {pattern}, {label}", flush=True)
                table = sparse if label == "ect-sparse" else dense
                if label in ("ect-sparse", "ect-dense", "ect-dense-control"):
                    policy = "ect"
                else:
                    policy = label.removeprefix("fixed:")
                summary, states = replay(replay_args, trace, table, policy)
                if states is not None:
                    path = replay_args.out.with_suffix(".routing.json")
                    differences = write_audit(path, states, sparse, dense, policy,
                                              "sparse" if label == "ect-sparse" else "dense")
                    summary.update(routing_audit_file=path.name, observed_decisions=len(states),
                                   profile_disagreements_at_observed_states=differences)
                row = dict(summary, repeat=repeat, policy=label, trace_file=replay_args.out.name)
                manifest["runs"].append(row)
                out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                if not summary["router_drained"]:
                    raise RuntimeError(f"replay {index} did not drain; see {out}")
                pair[label] = row
            if {"ect-sparse", "ect-dense"} <= pair.keys():
                comparison = paired_comparison(args.out_dir, pair["ect-sparse"], pair["ect-dense"])
                comparison["sparse_minus_dense_p95_e2e_s"] = comparison["first_minus_second_p95_e2e_s"]
                comparison["dense_minus_sparse_deadline_fraction"] = comparison["second_minus_first_deadline_fraction"]
                manifest["paired_calibration"].append(comparison)
            if {"ect-dense", "ect-dense-control"} <= pair.keys():
                manifest["paired_dense_control"].append(paired_comparison(
                    args.out_dir, pair["ect-dense"], pair["ect-dense-control"]
                ))
            out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--patterns", choices=("poisson", "bursty"), nargs="+",
                        default=["poisson", "bursty"])
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--policies", nargs="+",
                        help="defaults to both ECT variants, round robin, least outstanding and each fixed endpoint")
    parser.add_argument("--audit-routing", action="store_true",
                        help="save reservation order and evaluate both ECT profiles on each observed queue state")
    replay_options(parser)
    args = parser.parse_args()
    validate_replay_options(parser, args)
    if args.reps < 1:
        parser.error("replays must be repeated at least once")
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    if len(profile) < 2 or {"ect", "round-robin", "fifo", "least-outstanding"} & set(profile):
        parser.error("provide at least two endpoint names distinct from router policy names")
    defaults = ["ect-sparse", "ect-dense", "round-robin", "fifo", "least-outstanding",
                *(f"fixed:{name}" for name in profile)]
    policies = args.policies or defaults
    choices = [*defaults, "ect-dense-control"]
    if any(label not in choices for label in policies):
        parser.error(f"choose from {', '.join(choices)}")
    if "ect-dense-control" in policies and "ect-dense" not in policies:
        parser.error("the dense control requires ect-dense in the same suite")
    if len(set(policies)) != len(policies) or len(set(args.patterns)) != len(args.patterns):
        parser.error("use --reps to repeat policies or traffic patterns")
    run(args, profile, policies)


if __name__ == "__main__":
    main()
