"""Verify and summarize matched physical C4 admission and C3 withdrawal."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

from frozen_eval_report import (
    FIXED_FLEET_COMPUTE_USD_PER_H, load_run, online_updates,
    paired_sensitivity_table, quality_table, read, value,
)
from online_experiment import write_json
from paired_trace_uncertainty import compare as paired_trace_compare
from quality_comparison import compare as quality_compare
from workload_baselines import latency_metrics


CHURN = ("ect", "fifo", "round-robin", "goodserve-dispatch",
         "tail-capability-prior", "tail-capability-online")
C4_COMPUTE_USD_PER_H = 0.106
AFTER_WINDOWS = tuple((start, min(start + 100, 1000))
                      for start in range(501, 1000, 100))


def trial(plan_path, baseline_root, capability_root, kind, pool_path):
    plan = read(plan_path)
    if len(plan["requests"]) != 1000:
        raise ValueError("The frozen churn trial needs all 1000 requests")
    manifests = {"baseline": read(baseline_root / "experiment.json"),
                 "capability": read(capability_root / "experiment.json")}
    comparable = ("plan", "models_sha256", "endpoints", "generation",
                  "templates_sha256", "deployment", "hardware", "deadline",
                  "timeout", "max_inflight", "join_at", "leave_at",
                  "leaving_worker", "joining_anchor_sha256", "joining_anchor_mode")
    first, second = manifests.values()
    if (first["plan"] != plan or
            any(first.get(name) != second.get(name) for name in comparable)):
        raise ValueError(f"{kind} policies used different physical conditions")
    if kind == "join":
        if (first["join_at"] != 501 or first["leave_at"] is not None or
                "C4" not in first["endpoints"] or not first["joining_anchor_sha256"]
                or first.get("joining_anchor_mode") != "quick"):
            raise ValueError("C4 join protocol mismatch")
    elif (first["leave_at"] != 501 or first["leaving_worker"] != "C3" or
          first["join_at"] is not None or "C4" in first["endpoints"]):
        raise ValueError("C3 leave protocol mismatch")
    runs, metrics, before_rows, after_rows = {}, {}, {}, {}
    for policy in CHURN:
        folder = (capability_root if policy.startswith("tail-capability")
                  else baseline_root) / policy
        rows, whole = load_run(folder, policy, plan)
        if any(row.get("endpoint") not in first["endpoints"] for row in rows):
            raise ValueError(f"{policy} has a missing or unknown worker assignment")
        if kind == "join" and any(row.get("endpoint") == "C4" for row in rows[:501]):
            raise ValueError(f"{policy} routed to C4 before its join")
        if kind == "leave" and any(row.get("endpoint") == "C3" for row in rows[501:]):
            raise ValueError(f"{policy} routed to C3 after its withdrawal")
        runs[policy] = folder
        before_rows[policy] = rows[:501]
        after_rows[policy] = rows[501:]
        rate = FIXED_FLEET_COMPUTE_USD_PER_H + (
            C4_COMPUTE_USD_PER_H if kind == "join" else 0)
        metrics[policy] = {"all": whole,
                           "estimated_scored_compute_usd": whole["wall_s"] * rate / 3600,
                           "before": latency_metrics(rows[:501], 25.),
                           "after": latency_metrics(rows[501:], 25.),
                           "first_100_after": latency_metrics(rows[501:601], 25.),
                           "last_100_after": latency_metrics(rows[900:], 25.),
                           "after_windows": [latency_metrics(rows[start:end], 25.)
                                             for start, end in AFTER_WINDOWS],
                           "after_window_versions": [
                               dict(Counter(row.get("model_version")
                                            for row in rows[start:end]))
                               for start, end in AFTER_WINDOWS]
                           if policy.endswith("-online") else None,
                           "routes_before": dict(Counter(row.get("endpoint")
                                                         for row in rows[:501])),
                           "routes_after": dict(Counter(row.get("endpoint")
                                                        for row in rows[501:])),
                           "new_worker_assignments": sum(row.get("endpoint") == "C4"
                                                         for row in rows[501:]) if kind == "join" else None,
                           "new_worker_first_100": sum(row.get("endpoint") == "C4"
                                                       for row in rows[501:601]) if kind == "join" else None}
    return {"plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
            "rate": plan["rate"], "kind": kind,
            "baseline_model_sha256": first["models_sha256"],
            "candidate_model_sha256": second["candidate_models_sha256"],
            "joining_anchor_sha256": first["joining_anchor_sha256"],
            "joining_anchor_mode": first.get("joining_anchor_mode"),
            "policies": metrics,
            "online_update_overhead": online_updates(
                runs["tail-capability-online"], "tail-capability-online"),
            "paired_p95_sensitivity_before_event": {
                policy: paired_trace_compare(before_rows["ect"], rows)
                for policy, rows in before_rows.items() if policy != "ect"
            },
            "paired_p95_sensitivity_after_event": {
                policy: paired_trace_compare(after_rows["ect"], rows)
                for policy, rows in after_rows.items() if policy != "ect"
            },
            "quality": quality_compare(plan_path, pool_path, runs)}


def table(trial_result):
    header = '| Method | Success | All p95 s | Before event p95 s | After event p95 s | First 100 after p95 s | Last 100 p95 s | After p99 s | After mean s | After SLO % | After throughput req/s | After dispatch p95 ms | Scored EC2 compute USD | C4 assignments | C4 first 100 assignments |'
    lines = [header, "|---|" + "---:|" * (header.count("|") - 2)]
    for policy, row in trial_result["policies"].items():
        after = row["after"]
        c4 = row["new_worker_assignments"]
        lines.append(f"| {policy} | {row['all']['successful']}/1000 | "
                     f"{value(row['all'], 'turnaround_s')} | "
                     f"{value(row['before'], 'turnaround_s')} | "
                     f"{value(after, 'turnaround_s')} | "
                     f"{value(row['first_100_after'], 'turnaround_s')} | "
                     f"{value(row['last_100_after'], 'turnaround_s')} | "
                     f"{value(after, 'turnaround_s', 'p99')} | "
                     f"{value(after, 'turnaround_s', 'mean')} | "
                     f"{100 * after['deadline_fraction']:.1f} | "
                     f"{after['throughput_rps']:.3f} | "
                     f"{value(after, 'router_dispatch_s', factor=1000, decimals=3)} | "
                     f"{row['estimated_scored_compute_usd']:.3f} | "
                     f"{c4 if c4 is not None else 'NA'} | "
                     f"{row['new_worker_first_100'] if c4 is not None else 'NA'} |")
    return "\n".join(lines)


def update_table(trial_result):
    item = trial_result["online_update_overhead"]
    return "\n".join((
        "| Online method | Completed 100-request updates | Max fit wall ms | Total fit CPU ms | Versions used |",
        "|---|---:|---:|---:|---|",
        f"| tail-capability-online | {len(item['valid_training_indices'])} | "
        f"{item['max_update_wall_ms']:.3f} | "
        f"{item['total_update_cpu_ms']:.3f} | "
        f"{item['decision_versions']} |",
    ))


def route_table(trial_result):
    lines = ["| Method | C1 after | C2 after | C3 after | C4 after |",
             "|---|---:|---:|---:|---:|"]
    for policy, row in trial_result["policies"].items():
        routes = row["routes_after"]
        lines.append(f"| {policy} | " + " | ".join(
            str(routes.get(worker, 0)) for worker in ("C1", "C2", "C3", "C4"))
            + " |")
    return "\n".join(lines)


def after_window_table(trial_result):
    lines = ["| Request IDs after event | " + " | ".join(CHURN) + " |",
             "|---|" + "---:|" * len(CHURN)]
    for index, (start, end) in enumerate(AFTER_WINDOWS):
        lines.append(f"| {start}–{end - 1} | " + " | ".join(
            value(trial_result["policies"][policy]["after_windows"][index],
                  "turnaround_s") for policy in CHURN) + " |")
    return "\n".join(lines)


def after_window_versions_table(trial_result):
    online = trial_result["policies"]["tail-capability-online"]
    lines = ["| Request IDs after event | Published versions used by decisions |",
             "|---|---|"]
    for index, (start, end) in enumerate(AFTER_WINDOWS):
        versions = online["after_window_versions"][index]
        rendered = ", ".join(f"{name}: {count}" for name, count in
                             sorted(versions.items(), key=lambda item: str(item[0])))
        lines.append(f"| {start}–{end - 1} | {rendered} |")
    return "\n".join(lines)


def fixed_three_delta(join_plan, joined, join_baselines,
                      fixed_baselines, fixed_capability):
    """Compare join with the same policy's already frozen three-device run."""
    plan = read(join_plan)
    manifests = {"baselines": read(fixed_baselines / "experiment.json"),
                 "capability": read(fixed_capability / "experiment.json")}
    joined_manifest = read(join_baselines / "experiment.json")
    for name, manifest in manifests.items():
        if (manifest["plan"] != plan or
                manifest["models_sha256"] != joined["baseline_model_sha256"] or
                set(manifest["endpoints"]) != {"C1", "C2", "C3"} or
                manifest.get("join_at") is not None or
                manifest.get("leave_at") is not None):
            raise ValueError(f"Fixed three-device {name} run is not comparable")
        for field in ("endpoints", "templates_sha256", "deployment", "hardware"):
            if manifest[field] != {worker: joined_manifest[field][worker]
                                   for worker in ("C1", "C2", "C3")}:
                raise ValueError(f"Fixed and joining fleets differ on {field}")
        if manifest["generation"] != joined_manifest["generation"]:
            raise ValueError("Fixed and joining fleets use different generation settings")
        if (name == "capability" and
                manifest.get("candidate_models_sha256") !=
                joined["candidate_model_sha256"]):
            raise ValueError("Fixed and joining runs used different learned models")
    comparison = {}
    for policy in CHURN:
        root = fixed_capability if policy.startswith("tail-capability") else fixed_baselines
        rows, _ = load_run(root / policy, policy, plan)
        fixed = latency_metrics(rows[501:], 25.)
        after = joined["policies"][policy]["after"]
        fixed_p95 = fixed["turnaround_s"]["p95"]
        joined_p95 = after["turnaround_s"]["p95"]
        comparison[policy] = {
            "fixed_three_after": fixed,
            "joined_after": after,
            "p95_change_s": joined_p95 - fixed_p95,
            "p95_change_pct": 100 * (joined_p95 / fixed_p95 - 1),
            "slo_change_percentage_points": 100 * (
                after["deadline_fraction"] - fixed["deadline_fraction"]),
        }
    return comparison


def fixed_three_table(comparison):
    lines = ["| Method | Fixed 3 after-501 p95 s | C4 join after-501 p95 s | Change % | SLO change pp |",
             "|---|---:|---:|---:|---:|"]
    for policy, row in comparison.items():
        lines.append(f"| {policy} | "
                     f"{value(row['fixed_three_after'], 'turnaround_s')} | "
                     f"{value(row['joined_after'], 'turnaround_s')} | "
                     f"{row['p95_change_pct']:+.2f} | "
                     f"{row['slo_change_percentage_points']:+.1f} |")
    return "\n".join(lines)


def report(join_plan, leave_plan, pool, join_baselines, join_capability,
           leave_baselines, leave_capability, out_json, out_markdown,
           join_anchor=None, fixed_baselines=None, fixed_capability=None):
    joined = trial(join_plan, join_baselines, join_capability, "join", pool)
    left = trial(leave_plan, leave_baselines, leave_capability, "leave", pool)
    if joined["baseline_model_sha256"] != left["baseline_model_sha256"] or \
            joined["candidate_model_sha256"] != left["candidate_model_sha256"]:
        raise ValueError("Churn trials used different frozen learned models")
    result = {"join": joined, "leave": left}
    if (fixed_baselines is None) != (fixed_capability is None):
        raise ValueError("Both fixed three-device groups must be supplied")
    if fixed_baselines is not None:
        result["join"]["fixed_three_comparison"] = fixed_three_delta(
            join_plan, joined, join_baselines,
            fixed_baselines, fixed_capability)
    if join_anchor is None:
        join_anchor = join_plan.parent / "c4-quick-anchor.json"
    anchor = read(join_anchor)
    if hashlib.sha256(join_anchor.read_bytes()).hexdigest() != joined["joining_anchor_sha256"]:
        raise ValueError("Reported C4 acquisition does not match replayed anchor")
    acquisition = anchor["acquisition_wall_s"]
    if acquisition <= 0:
        raise ValueError("C4 acquisition must have positive duration")
    result["join"]["anchor_acquisition_wall_s"] = acquisition
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_markdown.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_json, result)
    out_markdown.write_text("\n".join((
        "# Frozen physical worker churn comparison", "",
        "The join and leave rows are separate load regimes. Each table compares "
        "the same 1,000 IDs and arrivals across policies. The first 501 "
        "requests (zero-based indices 0–500) run on C1/C2/C3. C4 is "
        "eligible starting at index 501 in the join trial; "
        "C3 stops receiving new assignments starting at index 501 in the graceful "
        "leave trial. Already admitted jobs may drain on C3. The first 100 "
        "after-event requests show cold-start behavior; the last 100 show "
        "behavior after several online update opportunities. Scored compute "
        "is each policy's measured wall time times the public EC2 rates "
        "recorded in the frozen runbook. It excludes boot, warm-up, idle "
        "gaps, EBS, public IPv4, data transfer, and other account usage; "
        "it is not the AWS bill. The graceful C3 withdrawal excludes C3 "
        "from new routing decisions, but C3 stays a running EC2 instance "
        "and remains in the cost estimate.", "",
        f"## C4 joins at 0.18 requests/s (plan `{joined['plan_sha256']}`)", "",
        table(joined), "", "### Reference-supported quality", "",
        quality_table(joined["quality"]), "",
        "### Consecutive 100-request windows after admission", "",
        "End-to-end p95 in seconds. The last window has 99 requests. "
        "Each replay retains queues created before the event, so a window "
        "difference cannot by itself be attributed to one online update.", "",
        after_window_table(joined), "",
        "#### Online decision versions in those windows", "",
        after_window_versions_table(joined), "",
        "### Device assignments after admission", "", route_table(joined), "",
        "### Before-admission p95 sensitivity versus ECT", "",
        paired_sensitivity_table(joined["paired_p95_sensitivity_before_event"]), "",
        "### After-join p95 sensitivity versus ECT", "",
        paired_sensitivity_table(joined["paired_p95_sensitivity_after_event"]), "",
        "### Background online update overhead", "",
        update_table(joined), "",
        "Fit wall and CPU times exclude checkpoint JSON I/O. The router "
        "continues serving requests while the new immutable snapshot is "
        "fitted and published; dispatch and decision latency remain in the "
        "main table.", "",
        "### Effect of adding C4 versus the same policy on fixed C1/C2/C3", "",
        (fixed_three_table(joined["fixed_three_comparison"])
         if "fixed_three_comparison" in joined else
         "Fixed three-device comparison was not supplied."), "",
        "The same IDs and arrivals are compared after request 501, but these "
        "are separate physical replays and response lengths or background "
        "conditions can differ.", "",
        f"C4 quick-anchor acquisition took **{acquisition:.2f} s** including "
        "warm-up and health checks. The same acquired rates and anchor hash "
        "were used by all join policies. This exploratory amendment was "
        "made after the three-device physical results but before C4 scoring. "
        "An earlier C4 grid informed training-only join simulations, so this "
        "is low-probe admission of a newly available machine rather than a "
        "test of a wholly unseen hardware type. "
        "EC2 boot and model-service startup before the first health check "
        "are outside this acquisition timer.", "",
        f"## C3 leaves at 0.10 requests/s (plan `{left['plan_sha256']}`)", "",
        table(left), "", "### Reference-supported quality", "",
        quality_table(left["quality"]), "",
        "### Consecutive 100-request windows after withdrawal", "",
        "End-to-end p95 in seconds. The last window has 99 requests; "
        "queues still reflect earlier assignments.", "",
        after_window_table(left), "",
        "#### Online decision versions in those windows", "",
        after_window_versions_table(left), "",
        "### Device assignments after withdrawal", "", route_table(left), "",
        "### Before-withdrawal p95 sensitivity versus ECT", "",
        paired_sensitivity_table(left["paired_p95_sensitivity_before_event"]), "",
        "### After-withdrawal p95 sensitivity versus ECT", "",
        paired_sensitivity_table(left["paired_p95_sensitivity_after_event"]), "",
        "### Background online update overhead", "",
        update_table(left), "",
        "Fit wall and CPU times exclude checkpoint JSON I/O; the router "
        "continues serving during the background update.", "",
        "Anchor acquisition is separate from scored request latency. "
        "This trial does not model abrupt instance failure. "
        "The paired 50-request block intervals above describe variation "
        "within the recorded after-event trace. They do not replay queues "
        "or measure independent EC2 run-to-run variation, and are not "
        "causal confidence intervals. "
        "Successful-request latency excludes failed responses; success and "
        "SLO percentages count failures.")) + "\n", encoding="utf-8")
    return {kind: {policy: row["after"]["turnaround_s"]["p95"]
                   for policy, row in value["policies"].items()}
            for kind, value in result.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("join-plan", "leave-plan", "pool", "join-baselines",
                  "join-capability", "leave-baselines", "leave-capability",
                  "out-json", "out-markdown"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--fixed-baselines", type=Path)
    parser.add_argument("--fixed-capability", type=Path)
    args = parser.parse_args()
    print(report(args.join_plan, args.leave_plan, args.pool,
                 args.join_baselines, args.join_capability,
                 args.leave_baselines, args.leave_capability,
                 args.out_json, args.out_markdown,
                 fixed_baselines=args.fixed_baselines,
                 fixed_capability=args.fixed_capability))
