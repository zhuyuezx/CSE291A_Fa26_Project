"""Verify frozen physical replays and write the matched comparison tables."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from online_experiment import write_json
from paired_trace_uncertainty import compare as paired_trace_compare
from quality_comparison import compare as quality_compare
from workload_baselines import distribution, latency_metrics


MAIN = ("ect", "fifo", "round-robin", "goodserve-dispatch",
        "goodserve-request-weakest",
        "tail-capability-prior", "tail-capability-online",
        "tail-direct-prior", "tail-direct-online")
SOTA = ("lodestar-ttft", "freshness-risk", "quartz-ttft")
FIXED_FLEET_COMPUTE_USD_PER_H = 0.145 + 0.1785 + 0.1595 + 0.0816


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_run(folder, policy, plan):
    result = read(folder / "result.json")
    if result["policy"] != policy:
        raise ValueError(f"Unexpected policy in {folder}")
    path = folder / result["attempt"] / "requests.json"
    records = read(path)["requests"]
    expected = plan["requests"]
    if (len(records) != len(expected)
            or [row["request_id"] for row in records] != list(range(len(records)))
            or any(row["workload"] != item["id"] or
                   abs(row["arrival_s"] - item["arrival_s"]) > 1e-6
                   for row, item in zip(records, expected))):
        raise ValueError(f"{policy} does not match the frozen request trace")
    observed = latency_metrics(records, 25.)
    if (observed["attempts"] != result["overall"]["attempts"] or
            observed["successful"] != result["overall"]["successful"]):
        raise ValueError(f"{policy} summary disagrees with its raw requests")
    return records, observed


def value(metrics, field, stat="p95", factor=1., decimals=2):
    item = metrics[field].get(stat)
    return "NA" if item is None else f"{item * factor:.{decimals}f}"


def metric_row(policy, metrics):
    return (f"| {policy} | {metrics['successful']}/{metrics['attempts']} | "
            f"{value(metrics, 'turnaround_s')} | {value(metrics, 'turnaround_s', 'p99')} | "
            f"{value(metrics, 'turnaround_s', 'mean')} | "
            f"{value(metrics, 'scheduled_ttft_s')} | "
            f"{value(metrics, 'inter_token_s', factor=1000)} | "
            f"{value(metrics, 'queue_s')} | "
            f"{value(metrics, 'router_dispatch_s', factor=1000, decimals=3)} | "
            f"{value(metrics, 'router_decision_s', factor=1000, decimals=3)} | "
            f"{100 * metrics['deadline_fraction']:.1f} | {metrics['throughput_rps']:.3f} | "
            f"{metrics['goodput_rps']:.3f} | "
            f"{value(metrics, 'output_tokens', 'mean')} | "
            f"{round(metrics['output_tokens']['mean'] * metrics['successful'])} | "
            f"{metrics['output_tokens_per_s']:.2f} |")


def table(rows):
    header = ("| Method | Success | E2E p95 s | p99 s | mean s | TTFT p95 s | "
              "Inter-token p95 ms | Worker wait p95 s | Dispatch p95 ms | "
              "Decision p95 ms | SLO <=25s % | Throughput req/s | "
              "Goodput req/s | Mean output tokens | Total output tokens | "
              "Output tokens/s |")
    return "\n".join((header, "|" + "---|" * 16,
                      *(metric_row(name, metrics) for name, metrics in rows.items())))


def scored_compute_cost(full):
    """Instance compute over the scored trace only, not the AWS bill."""
    return {name: {
        "scored_wall_s": metrics["wall_s"],
        "estimated_instance_compute_usd":
            metrics["wall_s"] * FIXED_FLEET_COMPUTE_USD_PER_H / 3600,
    } for name, metrics in full.items()}


def scored_compute_cost_table(costs):
    lines = ["| Method | Scored wall time h | Estimated EC2 compute USD |",
             "|---|---:|---:|"]
    for name, item in costs.items():
        lines.append(f"| {name} | {item['scored_wall_s'] / 3600:.2f} | "
                     f"{item['estimated_instance_compute_usd']:.3f} |")
    return "\n".join(lines)


def paired_sensitivity(runs, reference="ect"):
    """Summarize observed paired trace variation, not independent-run error."""
    baseline = runs[reference]
    return {
        name: paired_trace_compare(baseline, rows)
        for name, rows in runs.items()
        if name != reference
    }


def paired_sensitivity_table(sensitivity):
    lines = ["| Method vs ECT | Observed p95 difference s | 50-request block interval s | Fraction lower |",
             "|---|---:|---:|---:|"]
    for name, item in sensitivity.items():
        block = item["blocks"]["50"]
        low, high = block["descriptive_95_interval_s"]
        lines.append(f"| {name} | {item['observed_p95_difference_s']:+.2f} | "
                     f"[{low:+.2f}, {high:+.2f}] | "
                     f"{block['fraction_candidate_lower']:.3f} |")
    return "\n".join(lines)


def window_table(windows):
    columns = ("ect", "fifo", "round-robin", "goodserve-dispatch",
               "tail-capability-prior", "tail-capability-online",
               "tail-direct-prior", "tail-direct-online")
    lines = ["| Request IDs | " + " | ".join(columns) + " |",
             "|---|" + "---:|" * len(columns)]
    for index, window in enumerate(windows):
        lines.append(f"| {index * 100}–{index * 100 + 99} | " +
                     " | ".join(value(window[name], "turnaround_s")
                                for name in columns) + " |")
    return "\n".join(lines)


def identical_text_subset(reference, candidate):
    """Diagnostic only: queue interference still depends on other requests."""
    pairs = [(a, b) for a, b in zip(reference, candidate)
             if a["ok"] and b["ok"] and
             a.get("response_text", "").strip() == b.get("response_text", "").strip()]
    if not pairs:
        return {"count": 0, "ect_p95_s": None, "candidate_p95_s": None,
                "candidate_change_pct": None}
    ect = distribution(a["turnaround_s"] for a, _ in pairs)["p95"]
    changed = distribution(b["turnaround_s"] for _, b in pairs)["p95"]
    return {"count": len(pairs), "ect_p95_s": ect,
            "candidate_p95_s": changed,
            "candidate_change_pct": 100 * (changed / ect - 1)}


def identical_text_table(rows):
    lines = ["| Method vs ECT | Same generated text IDs | Matched-subset p95 change % |",
             "|---|---:|---:|"]
    for name, item in rows.items():
        change = item["candidate_change_pct"]
        formatted = f"{change:+.2f}" if change is not None else "NA"
        lines.append(f"| {name} | {item['count']} | {formatted} |")
    return "\n".join(lines)


def class_summary(plan, runs):
    """Descriptive task-stratified outcomes; sparse classes are not inference units."""
    classes = sorted({item["class"] for item in plan["requests"]})
    summaries = {}
    for policy, rows in runs.items():
        if len(rows) != len(plan["requests"]):
            raise ValueError(f"{policy} has an incomplete class diagnostic")
        summaries[policy] = {}
        for task in classes:
            selected = [row for row, item in zip(rows, plan["requests"])
                        if item["class"] == task]
            metrics = latency_metrics(selected, 25.)
            summaries[policy][task] = {
                "n": len(selected), "successful": metrics["successful"],
                "e2e_p95_s": metrics["turnaround_s"]["p95"],
                "e2e_mean_s": metrics["turnaround_s"]["mean"],
                "queue_p95_s": metrics["queue_s"]["p95"],
                "scheduled_ttft_p95_s": metrics["scheduled_ttft_s"]["p95"],
                "output_tokens_p95": metrics["output_tokens"]["p95"],
                "output_tokens_mean": metrics["output_tokens"]["mean"],
                "slo_fraction": metrics["deadline_fraction"],
                "routes": dict(Counter(row.get("endpoint") for row in selected)),
            }
    return summaries


def class_table(summaries, prior_name, online_name):
    methods = ("ect", prior_name, online_name)
    lines = ["| Task class | N | ECT p95 s | Prior p95 s | Online p95 s | Prior vs ECT % | Prior SLO % | Online SLO % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for task in sorted(summaries["ect"]):
        ect, prior, online = (summaries[name][task] for name in methods)
        p95 = ect["e2e_p95_s"]
        change = (100 * (prior["e2e_p95_s"] / p95 - 1)
                  if p95 is not None and prior["e2e_p95_s"] is not None
                  else None)
        fmt = lambda value: "NA" if value is None else f"{value:.2f}"
        lines.append(f"| {task} | {ect['n']} | {fmt(p95)} | "
                     f"{fmt(prior['e2e_p95_s'])} | "
                     f"{fmt(online['e2e_p95_s'])} | {fmt(change)} | "
                     f"{100 * prior['slo_fraction']:.1f} | "
                     f"{100 * online['slo_fraction']:.1f} |")
    return "\n".join(lines)


def quality_table(report):
    columns = ("qa_exact", "qa_f1", "math_final_number", "math_boxed_exact",
               "multiple_choice", "rouge_l_f1")
    coverage = report["scorer_coverage"]
    counts = (coverage.get("qa_em_f1", 0), coverage.get("qa_em_f1", 0),
              coverage.get("gsm8k_number", 0), coverage.get("math_boxed", 0),
              coverage.get("mc_letter", 0), coverage.get("rouge_l", 0))
    header = ("| Method | QA EM % (n={}) | QA F1 % (n={}) | GSM8K % (n={}) | "
              "Boxed math % (n={}) | Multiple choice % (n={}) | "
              "Summary ROUGE-L F1 % (n={}) | Same text as ECT % |".format(*counts))
    rows = [header, "|" + "---|" * 8]
    for policy, result in report["policies"].items():
        scores = result["mean_supported_scores"]
        formatted = [f"{100 * scores[name]:.1f}" if name in scores else "NA"
                     for name in columns]
        agreement = 100 * result["exact_output_agreement_vs_reference"]
        rows.append(f"| {policy} | " + " | ".join(formatted) +
                    f" | {agreement:.1f} |")
    return "\n".join(rows)


def online_updates(folder, policy):
    result = read(folder / "result.json")
    checkpoints = folder / result["attempt"] / "checkpoints"
    versions = [read(checkpoints / f"v{i:02d}.json") for i in range(10)]
    if ([item["version"] for item in versions] != list(range(10)) or
            any(item["training_through_index"] != i * 100 - 1
                for i, item in enumerate(versions) if i > 0) or
            any(item["valid_training_indices"] !=
                list(range((i - 1) * 100, i * 100))
                for i, item in enumerate(versions) if i > 0)):
        raise ValueError(f"{policy} has incomplete or misordered online updates")
    requests = read(folder / result["attempt"] / "requests.json")["requests"]
    if any(not isinstance(row.get("model_version"), int) or
           not 0 <= row["model_version"] <= row["request_id"] // 100
           for row in requests):
        raise ValueError(f"{policy} used a checkpoint before its training window closed")
    return {"decision_versions": result["decision_versions"],
            "valid_training_indices": [len(item["valid_training_indices"])
                                       for item in versions[1:]],
            "update_wall_s": [item["update_wall_s"] for item in versions[1:]],
            "update_cpu_s": [item["update_cpu_s"] for item in versions[1:]],
            "max_update_wall_ms": max(item["update_wall_s"]
                                      for item in versions[1:]) * 1000,
            "total_update_cpu_ms": sum(item["update_cpu_s"]
                                        for item in versions[1:]) * 1000}


def report(full_plan_path, prefix_plan_path, pool_path, main_baselines,
           main_capability, main_learned, prefix_sota, out_json,
           out_markdown):
    full_plan, prefix_plan = read(full_plan_path), read(prefix_plan_path)
    if (len(full_plan["requests"]) != 1000 or
            prefix_plan["requests"] != full_plan["requests"][:400]):
        raise ValueError("The 400-request plan must be the exact frozen prefix")
    manifests = {"main_baselines": read(main_baselines / "experiment.json"),
                 "main_capability": read(main_capability / "experiment.json"),
                 "main_learned": read(main_learned / "experiment.json"),
                 "prefix_sota": read(prefix_sota / "experiment.json")}
    for name, manifest in manifests.items():
        expected = prefix_plan if name == "prefix_sota" else full_plan
        if (manifest["plan"] != expected or manifest["join_at"] is not None
                or manifest["leave_at"] is not None):
            raise ValueError(f"{name} used different arrivals or churned devices")
    common = ("models_sha256", "endpoints", "generation", "templates_sha256", "deployment",
              "hardware", "deadline", "timeout", "max_inflight")
    reference = manifests["main_baselines"]
    for name, manifest in manifests.items():
        if any(manifest[field] != reference[field] for field in common):
            raise ValueError(f"{name} used a different physical protocol")
    frozen_models = {
        "baseline": full_plan_path.parent / "shared-and-sota.json",
        "capability": full_plan_path.parent / "capability.json",
        "direct_ablation": full_plan_path.parent / "direct.json",
    }
    model_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for name, path in frozen_models.items()}
    if (model_hashes["baseline"] != reference["models_sha256"] or
            model_hashes["capability"] !=
            manifests["main_capability"]["candidate_models_sha256"] or
            model_hashes["direct_ablation"] !=
            manifests["main_learned"]["candidate_models_sha256"]):
        raise ValueError("A fitted model differs from the replay manifest")
    fitted = {name: read(path) for name, path in frozen_models.items()}
    train_ids = fitted["baseline"]["training_ids"]
    test_ids = {item["id"] for item in full_plan["requests"]}
    if (len(train_ids) != 1000 or len(set(train_ids)) != 1000 or
            set(train_ids) & test_ids or
            any(fitted[name]["training_ids"] != train_ids or
                fitted[name]["shared_prior_sha256"] != model_hashes["baseline"]
                for name in ("capability", "direct_ablation"))):
        raise ValueError("The 1,000-ID fitted prior overlaps or differs across methods")
    if (reference["deadline"] != 25 or reference["max_inflight"] < 200
            or reference["timeout"] < 4000):
        raise ValueError("The full replay was configured with censoring risk")

    full = {}
    prefix = {}
    runs = {}
    raw_full = {}
    for name in MAIN:
        root = (main_capability if name.startswith("tail-capability") else
                main_learned if name.startswith("tail-direct") else
                main_baselines)
        folder = root / name
        records, full[name] = load_run(folder, name, full_plan)
        raw_full[name] = records
        prefix[name] = latency_metrics(records[:400], 25.)
        runs[name] = folder
    for name in SOTA:
        folder = prefix_sota / name
        records, prefix[name] = load_run(folder, name, prefix_plan)
        raw_full[name] = records
        runs[name] = folder
    quality = quality_compare(prefix_plan_path, pool_path, runs)
    full_quality = quality_compare(full_plan_path, pool_path,
                                   {name: runs[name] for name in MAIN})
    main_ect = full["ect"]["turnaround_s"]["p95"]
    prefix_ect = prefix["ect"]["turnaround_s"]["p95"]
    learning_curve = []
    for start in range(0, 1000, 100):
        window = {name: latency_metrics(rows[start:start + 100], 25.)
                  for name, rows in raw_full.items() if name in MAIN}
        learning_curve.append(window)
    online_window_versions = {
        name: [dict(Counter(row.get("model_version") for row in rows[start:start + 100]))
               for start in range(0, 1000, 100)]
        for name, rows in raw_full.items() if name in MAIN and name.endswith("-online")}
    per_class = class_summary(full_plan,
                              {name: raw_full[name] for name in MAIN})
    comparisons = {
        "full1000_candidate_vs_ect_p95_pct": {
            name: 100 * (full[name]["turnaround_s"]["p95"] / main_ect - 1)
            for name in ("tail-capability-prior", "tail-capability-online",
                         "tail-direct-prior", "tail-direct-online")},
        "prefix400_vs_ect_p95_pct": {
            name: 100 * (metrics["turnaround_s"]["p95"] / prefix_ect - 1)
            for name, metrics in prefix.items()},
    }
    result = {"full_plan_sha256": hashlib.sha256(full_plan_path.read_bytes()).hexdigest(),
              "prefix_plan_sha256": hashlib.sha256(prefix_plan_path.read_bytes()).hexdigest(),
              "baseline_model_sha256": reference["models_sha256"],
              "candidate_model_sha256": {
                  "capability": manifests["main_capability"]["candidate_models_sha256"],
                  "direct_ablation": manifests["main_learned"]["candidate_models_sha256"]},
              "full1000": full, "prefix400": prefix,
              "paired_p95_sensitivity_full1000": paired_sensitivity(
                  {name: raw_full[name] for name in MAIN}),
              "paired_p95_sensitivity_prefix400": paired_sensitivity(
                  {name: (raw_full[name][:400] if name in MAIN else raw_full[name])
                   for name in (*MAIN, *SOTA)}),
              "scored_compute_cost": scored_compute_cost(full),
              "fixed_fleet_compute_usd_per_h": FIXED_FLEET_COMPUTE_USD_PER_H,
              "learning_curve_100_request_windows": learning_curve,
              "per_class_full1000": per_class,
              "online_decision_versions_by_window": online_window_versions,
              "quality_prefix400": quality,
              "quality_full1000": full_quality,
              "online_updates": {name: online_updates(runs[name], name)
                                 for name in MAIN if name.endswith("-online")},
              "comparisons": comparisons,
              "identical_text_subset_full1000": {
                  name: identical_text_subset(raw_full["ect"], raw_full[name])
                  for name in MAIN if name != "ect"},
              "identical_text_subset_prefix400": {
                  name: identical_text_subset(raw_full["ect"][:400],
                                              raw_full[name][:400])
                  for name in (*MAIN, *SOTA) if name != "ect"},
              "routes_full1000": {name: dict(Counter(row.get("endpoint") for row in
                  read(runs[name] / read(runs[name] / "result.json")["attempt"] /
                       "requests.json")["requests"])) for name in MAIN}}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_markdown.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_json, result)
    lines = ["# Frozen three-CPU physical comparison", "",
             f"Full plan SHA-256: `{result['full_plan_sha256']}`. "
             f"Prefix plan SHA-256: `{result['prefix_plan_sha256']}`.", "",
             "All methods receive the same Qwen3.5-2B model, three CPUs, "
             "request IDs and arrivals within each table. Successful-request "
             "latency excludes failed responses; the success column and SLO "
             "percentage retain failures in the denominator.", "",
             "## Full 1,000 requests", "", table(full), "",
             "### Fixed-fleet interpretation", "",
             "The preselected 14-coefficient fixed capability prior is the "
             "provisional practical choice on this stationary fleet: its "
             f"p95 is {value(full['tail-capability-prior'], 'turnaround_s')} s "
             f"versus {value(full['ect'], 'turnaround_s')} s for ECT, and its "
             "p99, mean latency and 25-second SLO attainment also improve "
             "relative to ECT. The direct-score online ablation has a "
             f"{value(full['tail-direct-online'], 'turnaround_s')} s p95, "
             "only about 0.10 s below the fixed capability prior, while its "
             "p99 and mean are higher and its SLO attainment is lower. The "
             "12-coefficient fixed direct-score ablation has the lowest p99 "
             "among the learned policies but worse mean and SLO attainment "
             "than the 14-coefficient prior. These are descriptive tradeoffs "
             "from one physical trace, not an independent validation of "
             "post-test policy selection. The p95 block-sensitivity "
             "intervals below cross zero for the learned policies versus "
             "ECT; a material repeatable tail advantage is unproven. "
             "The CPU routing adaptations below are not complete "
             "reproductions of their source serving systems.", "",
             "### Scored-window compute estimate", "",
             scored_compute_cost_table(result["scored_compute_cost"]), "",
             f"Four running Linux EC2 instances total approximately "
             f"${FIXED_FLEET_COMPUTE_USD_PER_H:.4f}/h at the public us-west-2 "
             "rates recorded in [the runbook](FROZEN_EVAL_RUNBOOK.md). "
             "This multiplies each policy's scored wall time by that rate. "
             "It excludes boot, warm-up, calibration, idle gaps, EBS, public "
             "IPv4, data transfer, taxes, and any other account usage, so it "
             "is not the AWS bill or a budget-cap check.", "",
             "Dispatch time measures the router reservation path; for FIFO "
             "it includes waiting for an idle worker. Decision time excludes "
             "that admission wait and isolates routing computation plus lock "
             "contention. Worker wait is arrival to upstream execution start; "
             "these timing distributions must not be subtracted from one "
             "another as if their p95 values referred to the same requests.", "",
             "## Same first 400 requests, including recent routing adaptations", "",
             table(prefix), "",
             "## Paired p95 sensitivity", "",
             "The observed differences use nearest-rank p95, matching the "
             "main metric. Intervals resample contiguous request-index "
             "blocks of 50 from the completed traces. They describe "
             "sensitivity to the observed request sequence; they do not "
             "replay queue interactions, measure EC2 run-to-run variation, "
             "or establish a causal confidence interval. Block sizes 25 "
             "and 100 are in the JSON report.", "",
             "### Full 1,000 requests", "",
             paired_sensitivity_table(result["paired_p95_sensitivity_full1000"]), "",
             "### First 400 requests", "",
             paired_sensitivity_table(result["paired_p95_sensitivity_prefix400"]), "",
             "## Consecutive 100-request windows", "",
             "End-to-end p95 in seconds; windows retain the queues created "
             "by earlier requests in the same replay. Online snapshots are "
             "published after each complete factual window, so the first "
             "100 requests use the prior. Later decisions may still use the "
             "previous snapshot while background fitting finishes.", "",
             window_table(learning_curve), "",
             "## Task-class diagnostic", "",
             "Per-class p95 uses the same complete replay and is descriptive. "
             "Classes with 30-40 requests have noisy tail estimates; route "
             "counts and all-policy class outcomes are in the JSON report.", "",
             "### Capability score", "",
             class_table(per_class, "tail-capability-prior",
                         "tail-capability-online"), "",
             "### Direct-score ablation", "",
             class_table(per_class, "tail-direct-prior",
                         "tail-direct-online"), "",
             "### Identical generated text diagnostic", "",
             "For these request IDs, the response text matches ECT exactly. "
             "This subset is selected after generation and retains queue "
             "interactions with other requests; it does not identify a "
             "causal routing effect.", "",
             identical_text_table(result["identical_text_subset_full1000"]), "",
             "GoodServe, Lodestar, Freshness-Aware, and QUARTZ rows are "
             "CPU single-slot routing adaptations, not reproductions of their "
             "full serving systems. GoodServe-dispatch follows the paper's "
             "decode-capability ordering; GoodServe-request-weakest instead "
             "orders feasible CPUs by this request's predicted service, "
             "because CPU prefill and decode capability rankings cross. "
             "That second GoodServe adaptation was added after inspecting "
             "the literal adaptation's physical result and is exploratory. "
             "The prefix comparison begins from an empty "
             "queue for every method; the nine 1,000-request runs are cropped to "
             "the first 400 requests.", "",
             "## Quality and limitations", "",
             "### Full 1,000-request scored subsets", "", quality_table(full_quality), "",
             "### First 400-request scored subsets", "", quality_table(quality), "",
             "### Background update overhead", "",
             "Each online method waits for factual completions of a full "
             "100-request index window before publishing a new snapshot. "
             "The router keeps serving requests during fitting. Maximum "
             "single-update wall time and total update-thread CPU time "
             "measure fitting before JSON checkpoint I/O and are separate "
             "from the decision and dispatch latency above.", "",
             "| Method | Max update wall ms | Total update CPU ms | Versions used |",
             "|---|---:|---:|---|",
             *(f"| {name} | {item['max_update_wall_ms']:.2f} | "
               f"{item['total_update_cpu_ms']:.2f} | "
               f"{item['decision_versions']} |"
               for name, item in result["online_updates"].items()), "",
             "The quality audit scores supported QA, number, multiple-choice, "
             "boxed-math, and summary references, and counts failed responses "
             "as incorrect. Other tasks remain unscored. "
             f"Full-trace coverage: `{full_quality['scorer_coverage']}`. "
             f"Prefix coverage: `{quality['scorer_coverage']}`.", "",
             "One frozen arrival trace yields a descriptive comparison for this "
             "fleet. Policies ran sequentially in a fixed order, so EC2 drift "
             "and differences in generated output length can affect measured "
             "latency. It is not an independent-trace confidence interval or a "
             "proof of general SOTA superiority. Identical-text subsets are "
             "reported in the JSON as a generation-variance diagnostic; queue "
             "interference from other requests remains, so those subsets are "
             "not an isolated routing effect. The router serializes its own "
             "upstream requests per worker and sends cache_prompt=false, but "
             "the worker setup permits additional server slots; any direct "
             "traffic outside the router could still contend with a replay."]
    out_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("full-plan", "prefix-plan", "pool", "main-baselines",
                  "main-capability", "main-learned", "prefix-sota",
                  "out-json", "out-markdown"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    print(report(args.full_plan, args.prefix_plan, args.pool,
                 args.main_baselines, args.main_capability,
                 args.main_learned, args.prefix_sota,
                 args.out_json, args.out_markdown))


if __name__ == "__main__":
    main()
