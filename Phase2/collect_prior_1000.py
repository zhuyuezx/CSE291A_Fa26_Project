"""Resume-safe matched service collection for the 666 new train requests.

Run from the router host when C1/C2/C3 are idle. One sequential stream per
worker runs in parallel across workers; the same frozen prompts reach all
three devices. This script neither starts nor stops EC2 instances.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests

from dispatch_benchmark import MODEL_BUILD, MODEL_NAME, WORKERS
from online_experiment import endpoints_from, health_checks, write_json
from pilot import measure
from queue_aware_prior import GENERATION, verify_templates


def load_plan(plan_path, data):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if (plan["purpose"] != "prior learning and development only; never final evaluation"
            or plan["split"] != "train" or len(plan["new_requests"]) != 666):
        raise ValueError("Unexpected training plan")
    if plan["dataset_sha256"] != hashlib.sha256((data / "pool.jsonl").read_bytes()).hexdigest():
        raise ValueError("The training dataset hash differs from the frozen plan")
    wanted = {row["id"] for row in plan["new_requests"]}
    pool = {}
    with (data / "pool.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in wanted:
                if row["split"] != "train":
                    raise ValueError("Frozen request escaped the train split")
                pool[row["id"]] = row
    if set(pool) != wanted:
        raise ValueError("A frozen training prompt is absent from the dataset")
    return plan, pool


def load_journal(path, plan, worker):
    completed = {}
    if not path.exists():
        return completed
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        index = row["request_id"]
        if (row["worker"] != worker or index >= len(plan["new_requests"]) or
                row["workload"] != plan["new_requests"][index]["id"]):
            raise ValueError(f"Journal has a mismatched request: {path}")
        if row["ok"]:
            completed[index] = row
    return completed


def collect_worker(worker, endpoint, plan, pool, root, lock, stop, deadline=None):
    directory = root / worker
    directory.mkdir(parents=True, exist_ok=True)
    journal = directory / "requests.jsonl"
    completed = load_journal(journal, plan, worker)
    with journal.open("a", encoding="utf-8", buffering=1) as output:
        for request in plan["new_requests"]:
            if stop.is_set():
                break
            if deadline is not None and time.monotonic() >= deadline:
                stop.set()
                raise RuntimeError("Training collection wall-time cap reached; resume later")
            index = request["request_id"]
            if index in completed:
                continue
            source = pool[request["id"]]
            body = {"messages": source["messages"], "max_tokens": source["max_tokens"],
                    "stream": True, "stream_options": {"include_usage": True},
                    "cache_prompt": False, **GENERATION}
            measured = measure(endpoint, body, request_id=f"prior1000-{worker}-{index}",
                               read_timeout=900)
            row = {"worker": worker, "request_id": index, "workload": source["id"],
                   "class": source["cls"], "measured_at_unix_s": time.time(), **measured}
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
            if not row["ok"] or row.get("output_tokens", 0) <= 0:
                stop.set()
                raise RuntimeError(f"{worker} request {index} failed; journal retained for resume")
            completed[index] = row
            if (index + 1) % 25 == 0 or index + 1 == len(plan["new_requests"]):
                with lock:
                    print(f"{worker}: {len(completed)}/{len(plan['new_requests'])}", flush=True)
    return len(completed)


def inspect_workers(endpoints):
    health = health_checks(endpoints)
    if not all(row["ok"] for row in health.values()):
        raise RuntimeError(f"Selected worker health check failed: {health}")
    deployment = {}
    for worker, endpoint in endpoints.items():
        response = requests.get(endpoint + "/props", timeout=10)
        response.raise_for_status()
        props = response.json()
        model = props["model_path"].rsplit("/", 1)[-1]
        build = props["build_info"]
        context = props["default_generation_settings"]["n_ctx"]
        if (model, build) != (MODEL_NAME, MODEL_BUILD) or context < 4096:
            raise RuntimeError(f"{worker} has an unexpected model, build, or context")
        deployment[worker] = {"model": model, "build": build, "context": context}
    return deployment, verify_templates(endpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "collect"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--endpoint", action="append", required=True)
    parser.add_argument("--only", action="append", choices=WORKERS,
                        help="Collect a subset now; all three must later pass verification")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-hours", type=float, default=6.,
                        help="Stop starting new requests after this wall-time cap")
    args = parser.parse_args()
    if not 0 < args.max_hours <= 24:
        parser.error("--max-hours must be in (0, 24]")
    plan, pool = load_plan(args.plan, args.data)
    endpoints = endpoints_from(args.endpoint)
    if tuple(endpoints) != WORKERS:
        raise ValueError(f"Supply C1, C2, C3 in that order; got {tuple(endpoints)}")
    selected = tuple(args.only) if args.only else WORKERS
    if len(set(selected)) != len(selected):
        raise ValueError("--only entries must be unique")
    deployment, templates = inspect_workers({w: endpoints[w] for w in selected})
    manifest = {"plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
                "dataset_sha256": plan["dataset_sha256"], "endpoints": endpoints,
                "generation": GENERATION}
    if args.mode == "check":
        print({"ready": True, "remaining_by_worker": {
            worker: 666 - len(load_journal(args.out / worker / "requests.jsonl", plan, worker))
            for worker in selected}, "deployment": deployment,
            "templates_sha256": templates})
        return
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing collection manifest differs from this run")
    write_json(manifest_path, manifest)
    for worker in selected:
        preflight_path = args.out / worker / "preflight.json"
        preflight = {"deployment": deployment[worker],
                     "templates_sha256": templates[worker]}
        preflight_path.parent.mkdir(parents=True, exist_ok=True)
        if (preflight_path.exists() and
                json.loads(preflight_path.read_text(encoding="utf-8")) != preflight):
            raise ValueError(f"{worker} preflight changed since its earlier collection")
        write_json(preflight_path, preflight)
    lock = threading.Lock()
    stop = threading.Event()
    deadline = time.monotonic() + args.max_hours * 3600
    with ThreadPoolExecutor(max_workers=len(selected)) as executor:
        futures = {worker: executor.submit(collect_worker, worker, endpoints[worker],
                                           plan, pool, args.out, lock, stop, deadline)
                   for worker in selected}
        counts = {worker: future.result() for worker, future in futures.items()}
    if any(count != 666 for count in counts.values()):
        raise RuntimeError(f"Incomplete matched training collection: {counts}")
    print({"selected_complete": True, "requests_per_worker": counts})


if __name__ == "__main__":
    main()
