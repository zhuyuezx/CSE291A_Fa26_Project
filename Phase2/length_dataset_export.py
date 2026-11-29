"""Export a self-contained length-prediction dataset for cloud training.

Evaluation rows: the 1,000 EC2-measured training IDs with their fold index
(target = log1p of the EC2 median output length). Training-only rows (fold
-1): local and extension labels, each with prompt text. A cloud worker can
train without the project code; evaluation is done locally afterwards.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from fit_queue_prior import read_pool
from length_finetune_screen import text_of
from representative_tail_screen import load_all

WORKERS = ("C1", "C2", "C3")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--extra", action="append", default=[],
                        help="LABELS.jsonl[:PROMPTS.jsonl]; prompts default to the train pool")
    a = parser.parse_args()
    samples, folds, _, metadata = load_all(a.old_measurements, a.new_plan, a.new_root, a.data)
    fold_of = {k: i for i, f in enumerate(folds) for k in f}
    rows = [{"id": k, "text": text_of(metadata[k]), "fold": fold_of[k],
             "y": math.log1p(median(samples[k][w]["output_tokens"] for w in WORKERS)),
             "cap": metadata[k]["max_tokens"]} for k in sorted(samples)]
    pool = read_pool(a.data, "train")
    seen = set(samples)
    counts = {}
    for spec in a.extra:
        labels_path, _, prompts_path = spec.partition(":")
        texts = pool if not prompts_path else {r["id"]: r for r in read_jsonl(Path(prompts_path))}
        added = 0
        for r in read_jsonl(Path(labels_path)):
            if r["id"] in seen or r["id"] not in texts:
                continue
            seen.add(r["id"])
            rows.append({"id": r["id"], "text": text_of(texts[r["id"]]), "fold": -1,
                         "y": math.log1p(r["output_tokens"]), "cap": texts[r["id"]]["max_tokens"]})
            added += 1
        counts[labels_path] = added
    a.out.write_text(json.dumps({"rows": rows}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"eval_rows": len(samples), "extra_rows": counts, "total": len(rows)}, indent=1))


if __name__ == "__main__":
    main()
