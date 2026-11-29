"""Label training-prompt output lengths with a local llama.cpp server.

Uses the frozen generation settings (greedy, seed 0, thinking disabled) and
each prompt's own output cap. Only *train-split* pool prompts are read. The
``validate`` mode labels already-measured training IDs, so local lengths can
be compared with the EC2 measurements before unlabeled prompts are used.
Results are appended to a JSONL file, so the run is resumable.
"""

import argparse
import json
from pathlib import Path
import random
import time

import requests

from fit_queue_prior import read_pool
from queue_aware_prior import GENERATION
from representative_tail_screen import load_all


def label(url, item, timeout):
    body = {"messages": item["messages"], "max_tokens": item["max_tokens"], "stream": False,
            "cache_prompt": False, **GENERATION}
    started = time.perf_counter()
    response = requests.post(url.rstrip("/") + "/v1/chat/completions", json=body, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return {"output_tokens": data["usage"]["completion_tokens"],
            "prompt_tokens_local": data["usage"]["prompt_tokens"],
            "finish_reason": data["choices"][0].get("finish_reason"),
            "wall_s": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18085")
    parser.add_argument("--mode", choices=("validate", "unlabeled", "extension"), required=True)
    parser.add_argument("--prompts", type=Path, help="extension prompts.jsonl (mode=extension)")
    parser.add_argument("--count", type=int, default=0, help="0 means all")
    parser.add_argument("--timeout", type=float, default=900)
    a = parser.parse_args()
    samples, _, _, _ = load_all(a.old_measurements, a.new_plan, a.new_root, a.data)
    pool = read_pool(a.data, "train")
    if a.mode == "extension":
        rows = [json.loads(line) for line in a.prompts.read_text(encoding="utf-8").splitlines()]
        pool = {r["id"]: r for r in rows}
        priority = {"instruct": 0, "chat": 1, "code": 2}
        keys = [r["id"] for r in sorted(rows, key=lambda r: (priority.get(r["cls"], 3), r["id"]))]
    elif a.mode == "validate":
        keys = sorted(samples)
        random.Random(7).shuffle(keys)
    else:
        keys = sorted(k for k in pool if k not in samples and pool[k].get("messages")
                      and isinstance(pool[k].get("prompt_tokens"), int)
                      and pool[k]["prompt_tokens"] + pool[k]["max_tokens"] <= 3980)
    if a.count:
        keys = keys[:a.count]
    done = set()
    if a.out.exists():
        done = {json.loads(line)["id"] for line in a.out.read_text(encoding="utf-8").splitlines()}
    with a.out.open("a", encoding="utf-8") as handle:
        for n, key in enumerate(keys):
            if key in done:
                continue
            item = pool[key]
            row = {"id": key, "cls": item["cls"], "max_tokens": item["max_tokens"],
                   "prompt_tokens": item["prompt_tokens"], **label(a.url, item, a.timeout)}
            if key in samples:
                row["measured_output_tokens"] = {w: v["output_tokens"] for w, v in samples[key].items()}
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            print(n + 1, len(keys), key, row["output_tokens"], round(row["wall_s"], 1), flush=True)


if __name__ == "__main__":
    main()
