"""Measure the 1,000 matched training requests on one new device (e.g. a GPU).

Same measurement as collect_prior_1000.py: one sequential stream per device,
streamed chat completions with the frozen greedy settings, cache_prompt off,
and pilot.measure timings (prefill, decode, TTFT, output tokens). Training
IDs only; the frozen test plans are never read. Resume-safe JSONL journal.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import requests

BUNDLE = Path(__file__).resolve().parent
sys.path.insert(0, str(BUNDLE))

from dispatch_benchmark import MODEL_BUILD, MODEL_NAME  # noqa: E402
from pilot import measure  # noqa: E402
from queue_aware_prior import GENERATION  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=Path, required=True, help="JSON list of training IDs")
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--endpoint", required=True, help="NAME=URL")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-hours", type=float, default=8.)
    a = parser.parse_args()
    name, url = a.endpoint.split("=", 1)
    ids = json.loads(a.ids.read_text(encoding="utf-8"))
    wanted = set(ids)
    pool = {}
    for line in a.pool.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] in wanted:
            if row["split"] != "train":
                raise ValueError("A requested ID is not in the train split")
            pool[row["id"]] = row
    if set(pool) != wanted:
        raise ValueError("Some training IDs are missing from the pool")
    props = requests.get(url.rstrip("/") + "/props", timeout=10).json()
    model = props["model_path"].rsplit("/", 1)[-1]
    if (model, props["build_info"]) != (MODEL_NAME, MODEL_BUILD) or \
            props["default_generation_settings"]["n_ctx"] < 4096:
        raise RuntimeError(f"{name} has an unexpected model, build or context")
    done = set()
    if a.out.exists():
        done = {json.loads(l)["workload"] for l in a.out.read_text(encoding="utf-8").splitlines()
                if json.loads(l).get("ok")}
    deadline = time.monotonic() + a.max_hours * 3600
    with a.out.open("a", encoding="utf-8", buffering=1) as output:
        for index, key in enumerate(ids):
            if key in done:
                continue
            if time.monotonic() >= deadline:
                print("wall-time cap reached; resume later", flush=True)
                break
            source = pool[key]
            body = {"messages": source["messages"], "max_tokens": source["max_tokens"],
                    "stream": True, "stream_options": {"include_usage": True},
                    "cache_prompt": False, **GENERATION}
            measured = measure(url, body, request_id=f"device-prior-{name}-{index}", read_timeout=900)
            row = {"worker": name, "request_id": index, "workload": key, "class": source["cls"],
                   "measured_at_unix_s": time.time(), "build": props["build_info"], **measured}
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
            if not row["ok"] or row.get("output_tokens", 0) <= 0:
                raise RuntimeError(f"{name} request {index} failed; journal kept for resume")
            if (index + 1) % 50 == 0:
                print(f"{name}: {index + 1}/{len(ids)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
