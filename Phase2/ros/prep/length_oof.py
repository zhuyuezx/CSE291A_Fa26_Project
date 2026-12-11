"""Out-of-fold length prediction from serving-model prompt embeddings (GPU host).

Features: the serving LLM's last-token prompt embedding (2048-d) plus class
one-hot, log1p prompt length and log1p cap, parsed from the dataset text.
Models: standardized ridge with inner-CV alpha, and a small MLP. For each of
the four folds, train on every other row (fold -1 extras included) that has
an embedding, predict the held fold's EC2-measured rows. The ridge predictions are
data/length-predictor/oof-predictions.json (used by the simulator).
"""

import argparse
import json
import math
import re

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def base_features(text, classes):
    m = re.match(r"class (\S+) \| cap (\d+) \| ", text)
    cls, cap = m.group(1), int(m.group(2))
    words = len(text.split())
    return [cls == c for c in classes] + [math.log1p(cap), math.log1p(words)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--extra-labels", action="append", default=[],
                        help="JSONL with id/output_tokens/cls/max_tokens for rows not in --data")
    parser.add_argument("--out-prefix", required=True)
    a = parser.parse_args()
    rows = json.load(open(a.data, encoding="utf-8"))["rows"]
    known = {r["id"] for r in rows}
    for path in a.extra_labels:
        for line in open(path, encoding="utf-8").read().split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["id"] in known:
                continue
            known.add(r["id"])
            rows.append({"id": r["id"], "fold": -1, "y": math.log1p(r["output_tokens"]),
                         "text": f"class {r['cls']} | cap {r['max_tokens']} | " + "x " * int(r.get("prompt_tokens", 0) * .75)})
    emb = {}
    for line in open(a.embeddings, encoding="utf-8").read().split("\n"):
        if line.strip():
            r = json.loads(line)
            emb[r["id"]] = r["embedding"]
    rows = [r for r in rows if r["id"] in emb]
    classes = sorted({re.match(r"class (\S+)", r["text"]).group(1) for r in rows})
    X = np.asarray([emb[r["id"]] + base_features(r["text"], classes) for r in rows], dtype=np.float32)
    y = np.asarray([r["y"] for r in rows])
    fold = np.asarray([r["fold"] for r in rows])
    preds = {"ridge": {}, "mlp": {}}
    for k in range(4):
        tr, te = fold != k, fold == k
        scaler = StandardScaler().fit(X[tr])
        Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
        ridge = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(Xtr, y[tr])
        mlp = MLPRegressor(hidden_layer_sizes=(256,), alpha=1e-2, learning_rate_init=1e-3,
                           max_iter=200, early_stopping=True, random_state=7 + k).fit(Xtr, y[tr])
        ids = [rows[i]["id"] for i in np.flatnonzero(te)]
        preds["ridge"].update(zip(ids, map(float, ridge.predict(Xte))))
        preds["mlp"].update(zip(ids, map(float, mlp.predict(Xte))))
        print(f"fold {k}: train {int(tr.sum())} test {int(te.sum())} ridge alpha {ridge.alpha_:.3g}", flush=True)
    for name, p in preds.items():
        json.dump({"model": name, "train_rows_total": len(rows), "predictions_log1p": p},
                  open(f"{a.out_prefix}-{name}.json", "w"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
