"""Freeze the post hoc class-quantile service prior for a new untouched test."""

import argparse
import hashlib
import json
from pathlib import Path

from online_experiment import write_json
from quantile_service_development import class_quantiles
from representative_tail_screen import load_all


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(old_root, new_plan, new_root, data, baseline_path,
           candidate_path, evidence_path, secondary_plan_path, out):
    samples, _, _, metadata = load_all(old_root, new_plan, new_root, data, 666)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    plan = json.loads(secondary_plan_path.read_text(encoding="utf-8"))
    development = json.loads(evidence_path.read_text(encoding="utf-8"))
    q = .8
    if (len(samples) != 1000 or set(samples) != set(baseline["training_ids"])
            or set(samples) != set(candidate["training_ids"])
            or development["cells"] != 48
            or str(q) not in development["summary"]
            or len(plan["requests"]) != 1000
            or set(samples) & {r["id"] for r in plan["requests"]}):
        raise ValueError("Training, development and secondary test mismatch")
    floors = {kind: value[q] for kind, value in
              class_quantiles(set(samples), samples, metadata).items()}
    frozen = {
        "purpose": "Exploratory post hoc service-prior candidate, frozen before an independent secondary physical test; never a replacement for the first frozen comparison",
        "quantile": q, "minimum_output_cap_for_floor": 512,
        "class_floor_tokens": floors,
        "training_ids_sha256": hashlib.sha256(
            "\n".join(sorted(samples)).encode("utf-8")).hexdigest(),
        "baseline_model_sha256": digest(baseline_path),
        "capability_model_sha256": digest(candidate_path),
        "development_evidence_sha256": digest(evidence_path),
        "secondary_plan_sha256": digest(secondary_plan_path),
        "selection_scope": "Quantile 0.8 selected on cross-fitted measured training IDs after inspecting partial first-test outcomes; secondary test IDs and outputs not used for selection",
    }
    if out.exists() and json.loads(out.read_text(encoding="utf-8")) != frozen:
        raise ValueError("Refusing to replace a frozen secondary candidate")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, frozen)
    return {"sha256": digest(out), "floors": floors,
            "secondary_plan_sha256": frozen["secondary_plan_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data",
                  "baseline", "candidate", "development-evidence",
                  "secondary-plan", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    print(freeze(args.old_measurements, args.new_plan, args.new_root,
                 args.data, args.baseline, args.candidate,
                 args.development_evidence, args.secondary_plan, args.out))
