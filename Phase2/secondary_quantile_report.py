"""Verify the independent post hoc quantile-service follow-up, if run."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

from frozen_eval_report import load_run, quality_table, read, table
from online_experiment import write_json
from quality_comparison import compare as quality_compare


POLICIES = ("ect", "tail-capability-prior", "quantile-ect",
            "quantile-capability-prior")


def report(plan_path, candidate_path, capability_path, baseline_root,
           candidate_root, pool_path, out_json, out_markdown):
    plan, selected = read(plan_path), read(candidate_path)
    if (len(plan["requests"]) != 1000 or
            selected["secondary_plan_sha256"] !=
            hashlib.sha256(plan_path.read_bytes()).hexdigest() or
            selected["capability_model_sha256"] !=
            hashlib.sha256(capability_path.read_bytes()).hexdigest()):
        raise ValueError("Secondary plan or candidate hash changed")
    first = read(baseline_root / "experiment.json")
    second = read(candidate_root / "experiment.json")
    fields = ("plan", "models_sha256", "endpoints", "generation",
              "templates_sha256", "deployment", "hardware", "deadline",
              "timeout", "max_inflight", "join_at", "leave_at")
    if (first["plan"] != plan or
            any(first.get(name) != second.get(name) for name in fields) or
            first["models_sha256"] != selected["baseline_model_sha256"] or
            second["candidate_models_sha256"] !=
            hashlib.sha256(candidate_path.read_bytes()).hexdigest()):
        raise ValueError("Secondary methods did not share physical conditions")
    folders = {name: (baseline_root if name == "ect" else candidate_root) / name
               for name in POLICIES}
    rows, metrics = {}, {}
    for name, folder in folders.items():
        rows[name], metrics[name] = load_run(folder, name, plan)
    quality = quality_compare(plan_path, pool_path, folders)
    ect = metrics["ect"]["turnaround_s"]["p95"]
    adjusted = metrics["quantile-ect"]["turnaround_s"]["p95"]
    chat_supplement = plan["achieved_classes"].get("chat", 0) >= 100
    scope = ("Independent secondary chat-tail holdout with new public WildChat prompts"
             if chat_supplement else
             "Independent secondary holdout with a different math/QA/RAG-heavy mix")
    scope += "; quantile candidate conceived after partial first-test results; no claim of primary-test preregistration"
    result = {
        "scope": scope,
        "plan_sha256": selected["secondary_plan_sha256"],
        "candidate_sha256": hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        "quotas": plan["achieved_classes"], "metrics": metrics,
        "quality": quality,
        "routes": {name: dict(Counter(row["endpoint"] for row in run))
                   for name, run in rows.items()},
        "p95_change_vs_original_ect_pct": {
            name: 100 * (metric["turnaround_s"]["p95"] / ect - 1)
            for name, metric in metrics.items()},
        "quantile_prior_vs_quantile_ect_p95_pct": 100 * (
            metrics["quantile-capability-prior"]["turnaround_s"]["p95"] /
            adjusted - 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_markdown.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_json, result)
    out_markdown.write_text("\n".join((
        "# Independent secondary CPU routing check", "",
        "This holdout was frozen after the first physical result had been inspected. "
        "Its 1,000 IDs and prompt hashes do not overlap the first test. "
        + ("It adds 100 independent WildChat chat requests to test the long-output tail. "
           if chat_supplement else
           "It is math/QA/RAG heavy because only five unused chat prompts remained. ")
        + "It is a separate robustness check, not a replacement for the original primary comparison.", "",
        f"Plan SHA-256: `{result['plan_sha256']}`. Candidate SHA-256: "
        f"`{result['candidate_sha256']}`.", "",
        table(metrics), "",
        "## Supported answer quality", "", quality_table(quality), "",
        f"Quantile-adjusted prior versus quantile-adjusted ECT p95: "
        f"{result['quantile_prior_vs_quantile_ect_p95_pct']:+.2f}%. "
        "The same quantile service prior is given to both methods.", "",
        "One physical replay per method cannot establish statistical "
        "significance; report output-token counts, failures, SLOs and router "
        "overhead with p95 before making a deployment claim.")) + "\n",
        encoding="utf-8")
    return result["p95_change_vs_original_ect_pct"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "candidate", "capability-model",
                  "baseline-root", "candidate-root",
                  "pool", "out-json", "out-markdown"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    print(report(args.plan, args.candidate, args.capability_model,
                 args.baseline_root, args.candidate_root, args.pool, args.out_json,
                 args.out_markdown))
