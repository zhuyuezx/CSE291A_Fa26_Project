"""Profile llama.cpp endpoints and replay a fixed, open-loop text workload."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
import time

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Phase1" / "harness"))
from run_load import arrivals
from workloads import length_prompt


WORKLOADS = ("short", "prefill", "decode")


def make_request(workload, request_id):
    prompt, limit = {
        "short": ("Write a short story about a bicycle.", 24),
        "prefill": ("", 24),
        "decode": ("Write a detailed story about a city on Mars.", 128),
    }[workload]
    if workload == "prefill":
        prompt = length_prompt(1024, seed=request_id, task="summary").split("] ", 1)[1]
    return {
        "prompt": f"Request {request_id}: {prompt}",
        "n_predict": limit,
        "ignore_eos": True,
        "cache_prompt": False,
        "temperature": 0,
        "seed": 0,
        "stream": True,
    }


def measure(url, body):
    start = time.perf_counter()
    record = {"ok": False, "ttft_s": None}
    try:
        with requests.post(url.rstrip("/") + "/completion", json=body,
                           stream=True, timeout=(5, 180)) as response:
            record["endpoint"] = response.headers.get("X-Endpoint")
            for metric, header in (
                ("queue_s", "X-Queue-Seconds"),
                ("estimated_completion_s", "X-Estimated-Completion-Seconds"),
            ):
                if header in response.headers:
                    record[metric] = float(response.headers[header])
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data:"):
                    continue
                event = json.loads(line[5:])
                if event.get("content") and record["ttft_s"] is None:
                    record["ttft_s"] = time.perf_counter() - start
                if event.get("stop") is True:
                    timings = event["timings"]
                    record.update(
                        ok=record["ttft_s"] is not None,
                        prompt_tokens=timings["prompt_n"],
                        output_tokens=timings["predicted_n"],
                        prefill_ms=timings["prompt_ms"],
                        decode_ms=timings["predicted_ms"],
                    )
                    break
        if not record["ok"]:
            record["error"] = "stream ended without tokens and final timings"
    except (requests.RequestException, ValueError, KeyError) as exc:
        record["error"] = str(exc)
    record["e2e_s"] = time.perf_counter() - start
    return record


def profile(args):
    endpoints = {}
    for entry in args.endpoint:
        name, url = entry.split("=", 1)
        warmup = measure(url, make_request("short", 0))
        if not warmup["ok"]:
            raise RuntimeError(f"{name} warm-up failed: {warmup['error']}")
        samples = {}
        for workload in WORKLOADS:
            samples[workload] = [
                measure(url, make_request(workload, i + 1)) for i in range(args.reps)
            ]
            for record in samples[workload]:
                if not record["ok"]:
                    raise RuntimeError(f"{name}/{workload}: {record['error']}")
        service = {workload: median(r["e2e_s"] for r in rows)
                   for workload, rows in samples.items()}
        endpoints[name] = {"url": url, "service_s": service, "samples": samples}
        print(f"{name}: {service}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(endpoints, indent=2), encoding="utf-8")


def load(args):
    times = arrivals(args.n, args.rate, args.pattern, args.cv, random.Random(args.seed))
    workload_rng = random.Random(args.seed)
    trace = []
    for index, arrival in enumerate(times):
        workload = WORKLOADS[index] if index < len(WORKLOADS) else workload_rng.choice(WORKLOADS)
        trace.append((index, arrival, workload, make_request(workload, index + 1)))

    def send(entry):
        index, arrival, workload, body = entry
        time.sleep(max(0, start + arrival - time.perf_counter()))
        sent = time.perf_counter() - start
        result = measure(args.url, dict(body, workload=workload))
        return dict(result, request_id=index, workload=workload, arrival_s=arrival,
                    sent_s=sent, max_output_tokens=body["n_predict"])

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.n) as pool:
        records = list(pool.map(send, trace))
    ok = [row for row in records if row["ok"]]
    elapsed = (max(row["sent_s"] + row["e2e_s"] for row in records)
               - min(row["sent_s"] for row in records))
    summary = {"offered_rps": args.rate, "pattern": args.pattern, "seed": args.seed,
               "successes": len(ok), "failures": len(records) - len(ok),
               "throughput_rps": len(ok) / elapsed if elapsed > 0 else None}
    for key in ("ttft_s", "e2e_s"):
        values = sorted(row[key] for row in ok)
        summary["p95_" + key] = values[math.ceil(.95 * len(values)) - 1] if values else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "requests": records}, indent=2),
                        encoding="utf-8")
    print(json.dumps(summary), flush=True)
    if len(ok) != len(records):
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    profiler = commands.add_parser("profile")
    profiler.add_argument("--endpoint", action="append", required=True, metavar="NAME=URL")
    profiler.add_argument("--reps", type=int, default=3)
    replay = commands.add_parser("load")
    replay.add_argument("--url", default="http://127.0.0.1:8090")
    replay.add_argument("--n", type=int, default=12)
    replay.add_argument("--rate", type=float, default=2)
    replay.add_argument("--pattern", choices=("poisson", "bursty"), default="bursty")
    replay.add_argument("--cv", type=float, default=3)
    replay.add_argument("--seed", type=int, default=0)
    for command in (profiler, replay):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "profile":
        if args.reps < 1 or any("=" not in entry for entry in args.endpoint):
            parser.error("provide at least one repetition and specify endpoints as NAME=URL")
        profile(args)
    else:
        if args.n < 1 or not math.isfinite(args.rate) or args.rate <= 0:
            parser.error("n and rate must be positive")
        if not math.isfinite(args.cv) or args.cv <= 0:
            parser.error("cv must be positive")
        load(args)


if __name__ == "__main__":
    main()
