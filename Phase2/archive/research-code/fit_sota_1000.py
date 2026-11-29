"""Fit CPU adaptations of Lodestar-style TTFT and freshness-risk baselines.

Both receive the same 1000 matched train request IDs and shared output prior
as the proposed method. The resulting models are adaptations to our one-slot
CPU setting, not implementations of the full published serving systems.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import warnings

import numpy as np

from dispatch_benchmark import SharedMLP, TreeCollection, export_tree, network_input, quantile
from dispatch_policy_learning import prepare_sklearn
from dispatch_screen import WORKERS
from fit_queue_prior import demands_for
from online_experiment import write_json
from queue_aware_prior import make_features, recover_features
from representative_tail_screen import load_all


def observations(old_root, new_plan, new_root, data, prior_model):
    samples, folds, hardware, metadata = load_all(old_root, new_plan, new_root, data)
    demands = demands_for(samples, metadata, prior_model["output_model"])
    old = json.loads((old_root / "observations.json").read_text(encoding="utf-8"))
    rows = {}
    for worker in WORKERS:
        observed = {row["workload"]: row for row in old[worker]}
        if len(observed) != len(old[worker]):
            raise ValueError(f"Repeated old queue observation on {worker}")
        rows[worker] = []
        for key in sorted(samples):
            if key in observed:
                raw = observed[key]
                feature = recover_features(raw, demands, hardware[worker])
                latency = raw["latency_s"]
            else:
                raw = samples[key][worker]
                feature = make_features(demands[key], 0, 0, 0, None,
                                        demands, hardware[worker])
                latency = (raw["prefill_ms"] + raw["decode_ms"]) / 1000
            rows[worker].append({"id": key, "class": metadata[key]["cls"],
                                 "features": feature, "latency_s": latency,
                                 "ttft_s": samples[key][worker]["ttft_s"]})
    if any(len(rows[w]) != 1000 for w in WORKERS):
        raise ValueError("SOTA adaptations require all 1000 matched train IDs")
    return samples, folds, hardware, rows


def fit_models(old_root, new_plan, new_root, data, prior_path, out):
    prepare_sklearn()
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    if len(prior["training_ids"]) != 1000 or prior["calibration_ids"]:
        raise ValueError("Expected the complete shared 1000-ID prior")
    samples, folds, hardware, rows = observations(old_root, new_plan, new_root,
                                                  data, prior)
    if set(prior["training_ids"]) != set(samples):
        raise ValueError("SOTA adaptation and shared prior use different train IDs")
    metadata = {row["id"]: row for row in rows[WORKERS[0]]}
    quartz_prefill = {}
    for worker in WORKERS:
        by_class = defaultdict(list)
        for key, measurements in samples.items():
            expected = measurements[worker]["prompt_tokens"] / hardware[worker]["prefill_tps"]
            residual = measurements[worker]["prefill_ms"] / 1000 - expected
            by_class[metadata[key]["class"]].append(residual)
        pooled = quantile([value for group in by_class.values() for value in group])
        quartz_prefill[worker] = {
            "offsets": {kind: quantile(values) for kind, values in by_class.items()
                        if len(values) >= 19},
            "pooled": pooled,
            "alpha": .95,
        }
    def tree_fit(x, y, seed):
        center = float(np.mean(y))
        estimator = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=.03,
                                 n_jobs=1, base_score=0., tree_method="hist",
                                 random_state=seed).fit(x, y - center)
        exported = {"trees": [export_tree(json.loads(tree), {}) for tree in
                              estimator.get_booster().get_dump(dump_format="json")],
                    "center": center}
        return exported, estimator

    risk = {}
    for worker_index, worker in enumerate(WORKERS):
        data_rows = rows[worker]
        x = np.asarray([row["features"] for row in data_rows], dtype=float)
        y = np.asarray([row["latency_s"] for row in data_rows], dtype=float)
        if np.any(y <= 0) or not np.all(np.isfinite(x)):
            raise ValueError(f"Invalid {worker} training features or latency")
        crossfit = []
        for held_index, held in enumerate(folds):
            mask = np.asarray([row["id"] not in held for row in data_rows])
            fold_model, estimator = tree_fit(x[mask], y[mask],
                                             2601125 + worker_index * 10 + held_index)
            for index in np.flatnonzero(~mask):
                crossfit.append((data_rows[index]["class"],
                                 y[index] - max(.001, float(estimator.predict(x[index:index + 1])[0] +
                                                       fold_model["center"]))))
        final, final_estimator = tree_fit(x, y, 2601125 + worker_index)
        scorer = TreeCollection(final)
        # Export parity matters because the physical router uses only this
        # lightweight tree representation, not XGBoost at dispatch.
        exported_predictions = np.asarray([scorer.score(row) for row in x])
        fitted_predictions = np.maximum(.001, final_estimator.predict(x) + final["center"])
        if not np.all(np.isfinite(exported_predictions)) or not np.allclose(
                exported_predictions, fitted_predictions, atol=1e-3):
            raise RuntimeError(f"Exported {worker} risk predictor differs from XGBoost")
        by_class = defaultdict(list)
        for kind, residual in crossfit:
            by_class[kind].append(residual)
        risk[worker] = {**final,
                        "offsets": {kind: quantile(values) for kind, values in by_class.items()
                                    if len(values) >= 19},
                        "pooled": quantile([value for _, value in crossfit]),
                        "crossfit_residual_count": len(crossfit)}

    inputs = [network_input(row["features"], hardware[worker])
              for worker in WORKERS for row in rows[worker]]
    ttft = np.asarray([row["ttft_s"] for worker in WORKERS for row in rows[worker]])
    if np.any(ttft <= 0) or not np.all(np.isfinite(ttft)):
        raise ValueError("Invalid TTFT training telemetry")
    scaler = StandardScaler().fit(inputs)
    centered = float(np.mean(ttft))
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        network = MLPRegressor(hidden_layer_sizes=(128, 128, 128), random_state=2601125,
                               max_iter=140, early_stopping=False, batch_size=64).fit(
                                   scaler.transform(inputs), ttft - centered)
    ttft_model = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                  "target_center": centered,
                  "layers": [[w.tolist(), b.tolist()] for w, b in
                             zip(network.coefs_, network.intercepts_)],
                  "training_warnings": [str(item.message) for item in recorded]}
    if not np.allclose(SharedMLP(ttft_model).score(inputs),
                       np.maximum(.001, network.predict(scaler.transform(inputs)) + centered)):
        raise RuntimeError("Exported TTFT network differs from the fitted MLP")
    result = {**prior, "purpose": "shared 1000-ID prior plus CPU SOTA adaptations",
              "ttft": ttft_model, "risk": risk,
              "quartz_prefill_quantile": quartz_prefill,
              "adaptation_notes": {"lodestar-ttft": "offline shared TTFT MLP only; no full Lodestar system",
                                   "freshness-risk": "per-device latency tree with crossfit 95th residual; no full paper system",
                                   "quartz-ttft": "95th prefill residual plus expected backlog; all three CPU workers scored; no SGLang admission heap or KV/prefix telemetry"}}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return {"out": str(out), "train_ids": len(prior["training_ids"]),
            "ttft_samples": len(ttft), "warnings": ttft_model["training_warnings"],
            "risk_crossfit": {worker: risk[worker]["crossfit_residual_count"]
                              for worker in WORKERS}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old-measurements", "new-plan", "new-root", "data", "prior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(fit_models(args.old_measurements, args.new_plan, args.new_root,
                     args.data, args.prior, args.out))
