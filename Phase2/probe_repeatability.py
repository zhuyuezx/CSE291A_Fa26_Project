"""Repeat a few training prompts on idle C1/C3 to audit decoding variance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from collect_prior_1000 import load_journal, load_plan
from online_experiment import write_json
from pilot import measure
from queue_aware_prior import GENERATION


INDICES = (0, 4, 5, 8, 14, 26)  # math, knowledge, long RAG, chat, tool, instruction
WORKERS = ("C1", "C3")


def probe(worker, endpoint, plan, pool, collection):
    previous = load_journal(collection / worker / "requests.jsonl", plan, worker)
    if len(previous) != 666:
        raise ValueError(f"{worker} training journal is incomplete")
    records = []
    for index in INDICES:
        request = plan["new_requests"][index]
        item = pool[request["id"]]
        body = {"messages": item["messages"], "max_tokens": item["max_tokens"],
                "stream": True, "stream_options": {"include_usage": True},
                "cache_prompt": False, **GENERATION}
        repeat = measure(endpoint, body, request_id=f"repeat-{worker}-{index}",
                         read_timeout=900)
        if not repeat["ok"]:
            raise RuntimeError(f"{worker} repeat {index} failed: {repeat}")
        original = previous[index]
        records.append({"request_id": index, "workload": request["id"],
                        "class": request["class"], "worker": worker,
                        "same_output_tokens": original["output_tokens"] == repeat["output_tokens"],
                        "same_response_text": original["response_text"] == repeat["response_text"],
                        "original_output_tokens": original["output_tokens"],
                        "repeat_output_tokens": repeat["output_tokens"],
                        "original_text": original["response_text"],
                        "repeat_text": repeat["response_text"],
                        "repeat_e2e_s": repeat["e2e_s"]})
        print(f"{worker} repeat {index} complete", flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "data", "collection", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--endpoint", action="append", required=True)
    args = parser.parse_args()
    endpoints = dict(value.split("=", 1) for value in args.endpoint)
    if tuple(endpoints) != WORKERS:
        raise ValueError("Pass C1 then C3 endpoints only")
    plan, pool = load_plan(args.plan, args.data)
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(probe, worker, endpoints[worker], plan, pool,
                                args.collection) for worker in WORKERS]
        records = [row for job in jobs for row in job.result()]
    write_json(args.out, {"purpose": "training-prompt repeatability audit only",
                          "indices": INDICES, "records": records})
    print({worker: sum(row["same_response_text"] for row in records
                       if row["worker"] == worker) for worker in WORKERS})
