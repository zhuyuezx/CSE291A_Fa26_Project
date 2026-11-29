"""Fit the deployable embedding length predictor on all labeled rows (GPU host).

Same features and model family as length_embed_screen.py (serving-model
last-token embedding + class one-hot + log1p cap + log1p word count of the
"class | cap | prompt" text; standardized ridge, alpha by efficient LOO CV),
fitted once on every labeled row. Exports a small JSON the router can apply
with a dot product. Evaluation numbers come from the out-of-fold screen, not
from this fit.
"""

import argparse
import json
import math
import re

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from length_embed_screen import base_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--extra-labels", action="append", default=[])
    parser.add_argument("--out", required=True)
    a = parser.parse_args()
    rows = json.load(open(a.data, encoding="utf-8"))["rows"]
    known = {r["id"] for r in rows}
    for path in a.extra_labels:
        for line in open(path, encoding="utf-8").read().split("\n"):
            if line.strip():
                r = json.loads(line)
                if r["id"] not in known:
                    known.add(r["id"])
                    rows.append({"id": r["id"], "y": math.log1p(r["output_tokens"]), "text": r["text"]})
    emb = {}
    for line in open(a.embeddings, encoding="utf-8").read().split("\n"):
        if line.strip():
            r = json.loads(line)
            emb[r["id"]] = r["embedding"]
    rows = [r for r in rows if r["id"] in emb]
    classes = sorted({re.match(r"class (\S+)", r["text"]).group(1) for r in rows})
    X = np.asarray([emb[r["id"]] + base_features(r["text"], classes) for r in rows], dtype=np.float64)
    y = np.asarray([r["y"] for r in rows])
    scaler = StandardScaler().fit(X)
    ridge = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(scaler.transform(X), y)
    json.dump({"purpose": "deployable embedding output-length predictor (log1p tokens)",
               "embedding": "Qwen3.5-2B-Q4_K_M last-token, chat template, thinking disabled",
               "classes": classes, "rows": len(rows), "alpha": float(ridge.alpha_),
               "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
               "coef": ridge.coef_.tolist(), "intercept": float(ridge.intercept_)},
              open(a.out, "w"))
    print(f"fitted on {len(rows)} rows, alpha {ridge.alpha_:.3g}", flush=True)


if __name__ == "__main__":
    main()
