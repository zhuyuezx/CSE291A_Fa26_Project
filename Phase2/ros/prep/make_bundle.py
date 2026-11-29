"""Freeze a routing bundle for one plan: length predictor, class length lists, embedding endpoints, hashes.

The live router refuses to run if the plan, baseline models or capability file differ from the
hashes pinned here.

usage: python -m ros.prep.make_bundle --predictor data/length-predictor/predictor.json
    --dataset data/length-predictor/dataset.json --plan data/plans/gpu-trace1.json
    --models data/baseline-models/shared-and-sota.json --capability data/baseline-models/capability.json
    --template-url http://T4G:8080 --embed-url http://T4G:8081 --out data/bundles/gpu-trace1.json
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("predictor", "dataset", "plan", "models", "capability", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--template-url", required=True)
    parser.add_argument("--embed-url", required=True)
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = json.loads(a.dataset.read_text(encoding="utf-8"))["rows"]
    lengths = {}
    for r in rows:
        cls = re.match(r"class (\S+)", r["text"]).group(1)
        lengths.setdefault(cls, []).append(round(math.expm1(r["y"])))
    bundle = {"purpose": "frozen EP routing inputs (training-only labels and predictor)",
              "frozen_utc": datetime.now(timezone.utc).isoformat(),
              "predictor": json.loads(a.predictor.read_text(encoding="utf-8")),
              "predictor_sha256": digest(a.predictor),
              "class_lengths": {k: sorted(v) for k, v in lengths.items()},
              "label_dataset_sha256": digest(a.dataset),
              "template_url": a.template_url, "embed_url": a.embed_url,
              "plan_sha256": digest(a.plan), "models_sha256": digest(a.models),
              "capability_sha256": digest(a.capability)}
    a.out.write_text(json.dumps(bundle), encoding="utf-8")
    print(json.dumps({k: v for k, v in bundle.items() if k not in ("predictor", "class_lengths")}, indent=1))
    print({k: len(v) for k, v in bundle["class_lengths"].items()})


if __name__ == "__main__":
    main()
