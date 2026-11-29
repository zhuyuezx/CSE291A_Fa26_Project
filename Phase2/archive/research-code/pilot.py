"""Profile llama.cpp endpoints and replay a fixed, open-loop text workload."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
from statistics import median, pstdev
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
    return completion_body(f"Request {request_id}: {prompt}", limit)


def completion_body(prompt, limit):
    return {
        "prompt": prompt,
        "n_predict": limit,
        "ignore_eos": True,
        "cache_prompt": False,
        "temperature": 0,
        "seed": 0,
        "stream": True,
    }


def grid_body(inputs, outputs, seed):
    prompt = length_prompt(inputs, seed, task="summary").split("] ", 1)[1]
    return completion_body(f"Request {seed}: {prompt}", outputs)


def measure(url, body, on_first_token=None, request_id=None, *, read_timeout=180):
    start = time.perf_counter()
    record = {"ok": False, "ttft_s": None, "sse_line_bytes": 0}
    headers = {"X-Pilot-Request-Id": str(request_id)} if request_id is not None else None
    chat = "messages" in body
    route = "/v1/chat/completions" if chat else "/completion"
    text = []
    try:
        with requests.post(url.rstrip("/") + route, json=body, headers=headers,
                           stream=True, timeout=(5, read_timeout)) as response:
            record["endpoint"] = response.headers.get("X-Endpoint")
            record["http_status"] = response.status_code
            record["client_request_body_bytes"] = len(response.request.body)
            for metric, header, convert in (
                ("queue_s", "X-Queue-Seconds", float),
                ("estimated_completion_s", "X-Estimated-Completion-Seconds", float),
                ("router_decision_s", "X-Router-Decision-Seconds", float),
                ("router_dispatch_s", "X-Router-Dispatch-Seconds", float),
                ("model_version", "X-Router-Model-Version", int),
                ("upstream_request_body_bytes", "X-Upstream-Request-Bytes", int),
            ):
                if header in response.headers:
                    record[metric] = convert(response.headers[header])
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                record["sse_line_bytes"] += len(line)
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    break
                event = json.loads(line[5:])
                if chat:
                    choices = event.get("choices") or []
                    choice = choices[0] if choices else {}
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        text.append(delta["content"])
                    if record["ttft_s"] is None and any(delta.get(key) for key in
                            ("content", "reasoning_content", "tool_calls", "refusal")):
                        record["ttft_s"] = time.perf_counter() - start
                        if on_first_token is not None:
                            on_first_token()
                    if choice.get("finish_reason"):
                        record["finish_reason"] = choice["finish_reason"]
                    for field, timing, usage in (("prompt_tokens", "prompt_n", "prompt_tokens"),
                                                  ("output_tokens", "predicted_n", "completion_tokens")):
                        count = (event.get("timings") or {}).get(timing)
                        if count is None:
                            count = (event.get("usage") or {}).get(usage)
                        if count is not None:
                            record[field] = count
                    for field, timing in (("prefill_ms", "prompt_ms"), ("decode_ms", "predicted_ms")):
                        duration = (event.get("timings") or {}).get(timing)
                        if duration is not None:
                            record[field] = duration
                    continue
                if event.get("content") and record["ttft_s"] is None:
                    record["ttft_s"] = time.perf_counter() - start
                    if on_first_token is not None:
                        on_first_token()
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
            if chat:
                record.update(response_text="".join(text), ok=(record["ttft_s"] is not None
                              and "finish_reason" in record and "prompt_tokens" in record
                              and record.get("output_tokens", 0) > 0))
        if not record["ok"]:
            record["error"] = "stream ended without tokens and final timings"
            record["error_kind"] = "IncompleteStream"
    except (requests.RequestException, ValueError, KeyError) as exc:
        record["error"] = str(exc)
        record["error_kind"] = type(exc).__name__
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


def grid(args):
    jobs = [
        (input_size, output_size, seed, grid_body(input_size, output_size, seed))
        for input_size in args.input_grid
        for output_size in args.output_grid
        for seed in range(args.reps)
    ]
    random.Random(args.seed).shuffle(jobs)
    evidence = {}
    for entry in args.endpoint:
        name, url = entry.split("=", 1)
        warmup = measure(url, make_request("short", 0))
        if not warmup["ok"]:
            raise RuntimeError(f"{name} warm-up failed: {warmup['error']}")
        health_rtt = []
        for _ in range(5):
            start = time.perf_counter()
            requests.get(url.rstrip("/") + "/health", timeout=5).raise_for_status()
            health_rtt.append(time.perf_counter() - start)
        samples = []
        for inputs, outputs, seed, body in jobs:
            started = time.time()
            record = measure(url, body)
            samples.append(dict(record, target_input_tokens=inputs,
                                target_output_tokens=outputs, prompt_seed=seed,
                                start_unix_s=started))
        evidence[name] = {"url": url, "health_rtt_s": health_rtt, "samples": samples}
        print(f"{name}: {sum(row['ok'] for row in samples)}/{len(samples)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"order_seed": args.seed, "endpoints": evidence},
                                  indent=2) + "\n", encoding="utf-8")
    if any(not row["ok"] for endpoint in evidence.values() for row in endpoint["samples"]):
        sys.exit(1)


def make_trace(args):
    times = arrivals(args.n, args.rate, args.pattern, args.cv, random.Random(args.seed))
    if getattr(args, "match_trace_rate", False):
        first, last = times[0], times[-1]
        if not math.isfinite(last) or last <= first:
            raise ValueError("matching the trace rate needs a positive finite interarrival span")
        # Preserve the relative gaps and give both patterns the same measured span.
        step = 1 / args.rate
        times = [step + step * (len(times) - 1) * ((t - first) / (last - first)) for t in times]
    workload_rng = random.Random(args.seed)
    trace = []
    for index, arrival in enumerate(times):
        if args.mix is not None:
            workload = workload_rng.choices(WORKLOADS, weights=args.mix)[0]
        else:
            workload = WORKLOADS[index] if index < len(WORKLOADS) else workload_rng.choice(WORKLOADS)
        trace.append((index, arrival, workload, make_request(workload, index + 1)))
    return trace


def load(args, trace=None):
    if trace is None:
        trace = make_trace(args)

    def send(entry):
        index, arrival, workload, body = entry
        time.sleep(max(0, start + arrival - time.perf_counter()))
        sent = time.perf_counter() - start
        sent_unix = time.time()
        request_id = index if getattr(args, "audit_routing", False) else None
        result = measure(args.url, dict(body, workload=workload), request_id=request_id,
                         read_timeout=getattr(args, "client_read_timeout", 180))
        lag = max(0.0, sent - arrival)
        row = dict(result, request_id=index, workload=workload, arrival_s=arrival, sent_s=sent,
                   sent_unix_s=sent_unix, max_output_tokens=body.get("n_predict", body.get("max_tokens")),
                   release_lag_s=lag, turnaround_s=lag + result["e2e_s"])
        metadata = getattr(args, "request_metadata", None)
        if metadata is not None:
            row.update(metadata[index])
        if result["ok"]:
            row["scheduled_ttft_s"] = lag + result["ttft_s"]
            if result["output_tokens"] > 1:
                row["inter_token_s"] = (result["e2e_s"] - result["ttft_s"]) / (result["output_tokens"] - 1)
        observer = getattr(args, "result_observer", None)
        if observer is not None:
            observer(row)
        return row

    start = time.perf_counter()
    progress = getattr(args, "progress_path", None)
    with ThreadPoolExecutor(max_workers=min(args.n, getattr(args, "max_inflight", args.n))) as pool, (
            progress.open("x", encoding="utf-8", buffering=1) if progress is not None else nullcontext()
    ) as journal:
        records = []
        for row in pool.map(send, trace):
            records.append(row)
            if journal is not None:
                journal.write(json.dumps(row) + "\n")
                if len(records) % 100 == 0:
                    print(f"Recorded {len(records)}/{len(trace)} requests in {progress.name}", flush=True)
    ok = [row for row in records if row["ok"]]
    elapsed = (max(row["sent_s"] + row["e2e_s"] for row in records)
               - min(row["sent_s"] for row in records))
    summary = {"offered_rps": args.rate, "pattern": args.pattern, "seed": args.seed,
               "mix": args.mix, "deadline_s": args.deadline,
               "matched_trace_rate": getattr(args, "match_trace_rate", False),
               "workload_counts": dict(Counter(row["workload"] for row in records)),
               "successes": len(ok), "failures": len(records) - len(ok),
               "deadline_fraction": sum(r["turnaround_s"] <= args.deadline for r in ok) / len(records),
               "throughput_rps": len(ok) / elapsed if elapsed > 0 else None}
    arrival_span = records[-1]["arrival_s"] - records[0]["arrival_s"]
    summary["realized_interarrival_rps"] = (len(records) - 1) / arrival_span if arrival_span > 0 else None
    if arrival_span > 0:
        gaps = [b["arrival_s"] - a["arrival_s"] for a, b in zip(records, records[1:])]
        summary["realized_interarrival_cv"] = pstdev(gaps) * summary["realized_interarrival_rps"]
    else:
        summary["realized_interarrival_cv"] = None
    for key in ("ttft_s", "e2e_s", "turnaround_s", "router_decision_s",
                "router_dispatch_s", "release_lag_s"):
        source = records if key in ("router_decision_s", "router_dispatch_s",
                                    "release_lag_s") else ok
        values = sorted(row[key] for row in source if key in row)
        summary["p95_" + key] = values[math.ceil(.95 * len(values)) - 1] if values else None
    for key in ("client_request_body_bytes", "upstream_request_body_bytes", "sse_line_bytes"):
        values = [row[key] for row in records if key in row]
        summary[key] = sum(values) if values else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "requests": records}, indent=2),
                        encoding="utf-8")
    print(json.dumps(summary), flush=True)
    return summary


def replay_options(parser):
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--rate", type=float, default=2)
    parser.add_argument("--cv", type=float, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deadline", type=float, default=10.0)
    parser.add_argument("--mix", nargs=3, type=float, metavar=("SHORT", "PREFILL", "DECODE"))
    parser.add_argument("--match-trace-rate", action="store_true",
                        help="rescale interarrival gaps so the finite schedule has the requested mean rate")


def validate_replay_options(parser, args):
    if args.n < 1 or not all(math.isfinite(x) and x > 0
                             for x in (args.rate, args.cv, args.deadline)):
        parser.error("n, rate, cv and deadline must be finite and positive")
    if args.mix is not None and (not all(math.isfinite(x) and x >= 0 for x in args.mix)
                                 or not 0 < sum(args.mix) < math.inf):
        parser.error("mix weights must be finite, nonnegative and have a positive finite total")
    if args.match_trace_rate and args.n < 2:
        parser.error("matching the trace rate requires at least two requests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    profiler = commands.add_parser("profile")
    measure_grid = commands.add_parser("grid")
    measure_grid.add_argument("--input-grid", nargs="+", type=int, default=[128, 512, 1024])
    measure_grid.add_argument("--output-grid", nargs="+", type=int, default=[24, 128])
    measure_grid.add_argument("--seed", type=int, default=0)
    for command in (profiler, measure_grid):
        command.add_argument("--endpoint", action="append", required=True, metavar="NAME=URL")
        command.add_argument("--reps", type=int, default=3)
    replay = commands.add_parser("load")
    replay.add_argument("--url", default="http://127.0.0.1:8090")
    replay.add_argument("--pattern", choices=("poisson", "bursty"), default="bursty")
    replay_options(replay)
    for command in (profiler, measure_grid, replay):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "load":
        validate_replay_options(parser, args)
        if load(args)["failures"]:
            sys.exit(1)
    else:
        endpoints = [entry.partition("=") for entry in args.endpoint]
        if args.reps < 1 or any(not name or not sep or not url for name, sep, url in endpoints):
            parser.error("provide at least one repetition and specify endpoints as NAME=URL")
        if len({name for name, _, _ in endpoints}) != len(endpoints):
            parser.error("endpoint names must be distinct")
        if args.command == "grid":
            if any(size < 1 for size in (*args.input_grid, *args.output_grid)):
                parser.error("input and output grid sizes must be positive")
            grid(args)
        else:
            profile(args)


if __name__ == "__main__":
    main()
