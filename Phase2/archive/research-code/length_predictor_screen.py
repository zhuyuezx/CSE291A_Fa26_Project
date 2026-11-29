"""Train-only screen of semantic output-length predictors.

Same four request-ID folds as the routing screens. For each held fold, fit on
the other three and predict the held IDs. Reports the mean absolute error of
log1p(output tokens) and of log service time (prediction formula identical to
dispatch_policy_learning.predicted; true service as in trace_data), overall
and for chat. Decoding is greedy, so lengths are nearly deterministic.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

# The exp environment's pyarrow build is incompatible with its numpy; sklearn
# only imports it optionally (same workaround as text_output_prior_screen.py).
sys.modules["pyarrow"] = None
from sklearn.linear_model import RidgeCV  # noqa: E402

from dispatch_policy_learning import service_prior, predicted
from fit_queue_prior import predicted_output
from online_experiment import write_json
from representative_tail_screen import load_all

WORKERS = ("C1", "C2", "C3")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def prompt_text(item):
    return "\n".join(m.get("content", "") if isinstance(m.get("content"), str)
                     else json.dumps(m.get("content")) for m in item["messages"])


def embed(texts, cache):
    if cache.exists():
        return np.load(cache)
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL)
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), 32):
            batch = tok(texts[start:start + 32], padding=True, truncation=True,
                        max_length=256, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            vec = (hidden * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(vec, dim=1).numpy())
    result = np.vstack(out)
    np.save(cache, result)
    return result


def base_features(item, classes):
    return np.r_[[item["cls"] == c for c in classes],
                 math.log1p(item["prompt_tokens"]), math.log1p(item["max_tokens"])].astype(float)


def service_errors(keys, lengths_pred, samples, metadata, hardware):
    err = []
    for key, L in zip(keys, lengths_pred):
        item = metadata[key]
        rows = samples[key]
        Lmed = np.median([rows[w]["output_tokens"] for w in WORKERS])
        for w in WORKERS:
            true = (rows[w]["prefill_ms"] + rows[w]["decode_ms"] * Lmed /
                    max(1, rows[w]["output_tokens"])) / 1000 + hardware[w]["health_rtt_s"]
            est = (item["prompt_tokens"] / hardware[w]["prefill_tps"] +
                   L / hardware[w]["decode_tps"] + hardware[w]["health_rtt_s"])
            err.append(abs(math.log(est) - math.log(true)))
    return float(np.mean(err))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "cache", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    a = parser.parse_args()
    samples, folds, hardware, metadata = load_all(a.old_measurements, a.new_plan, a.new_root, a.data)
    keys = sorted(samples)
    index = {k: i for i, k in enumerate(keys)}
    started = time.perf_counter()
    emb = embed([prompt_text(metadata[k]) for k in keys], a.cache)
    embed_s = time.perf_counter() - started
    classes = sorted({metadata[k]["cls"] for k in keys})
    base = np.vstack([base_features(metadata[k], classes) for k in keys])
    y = np.log1p([np.median([samples[k][w]["output_tokens"] for w in WORKERS]) for k in keys])
    caps = np.asarray([metadata[k]["max_tokens"] for k in keys], float)
    feats = {"emb": emb, "emb+base": np.hstack([emb, base * [1] * 1])}
    preds = {name: np.empty(len(keys)) for name in ("ridge_current", "emb_ridge", "embbase_ridge",
                                                    "embbase_lgbm")}
    for held in folds:
        test = np.asarray([index[k] for k in sorted(held)])
        train = np.asarray([index[k] for k in keys if k not in held])
        prior = service_prior({keys[i] for i in train}, metadata, samples, hardware, "ridge")
        preds["ridge_current"][test] = [math.log1p(predicted_output(prior, metadata[keys[i]],
                                                                    metadata[keys[i]]["max_tokens"]))
                                        for i in test]
        for name, X in (("emb_ridge", feats["emb"]), ("embbase_ridge", feats["emb+base"])):
            model = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[train], y[train])
            preds[name][test] = model.predict(X[test])
        import lightgbm as lgb
        gbm = lgb.LGBMRegressor(n_estimators=300, learning_rate=.03, num_leaves=15,
                                min_child_samples=10, subsample=.8, colsample_bytree=.5,
                                verbose=-1).fit(feats["emb+base"][train], y[train])
        preds["embbase_lgbm"][test] = gbm.predict(feats["emb+base"][test])
    chat = np.asarray([metadata[k]["cls"] == "chat" for k in keys])
    summary = {"embedding_seconds_total": round(embed_s, 1), "n": len(keys)}
    for name, p in preds.items():
        L = np.clip(np.expm1(p), 1, caps)
        lp = np.log1p(L)
        summary[name] = {"mae_log_output": round(float(np.mean(np.abs(lp - y))), 3),
                         "chat_mae_log_output": round(float(np.mean(np.abs(lp[chat] - y[chat]))), 3),
                         "mae_log_service": round(service_errors(keys, L, samples, metadata, hardware), 3)}
    write_json(a.out, {"interpretation": "Train-only four-fold length-prediction screen",
                       "summary": summary})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
