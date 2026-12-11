"""HTTP client side of a physical run: request bodies, streamed timing, load generation, endpoint checks."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import math
from pathlib import Path
from statistics import pstdev
import sys
import time
from urllib.parse import urlsplit

import requests

from ros.common import GENERATION, TELEMETRY, verify_templates

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Phase1" / "harness"))
from workloads import length_prompt  # noqa: E402  (Phase1 prompt builder)


def chat_body(item, max_tokens):
    """The streamed chat request a physical run sends for one dataset item."""
    return {"messages": item["messages"], "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "cache_prompt": False, **GENERATION, **TELEMETRY}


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


def make_request(workload, request_id):
    prompt, limit = {
        "short": ("Write a short story about a bicycle.", 24),
        "prefill": ("", 24),
        "decode": ("Write a detailed story about a city on Mars.", 128),
    }[workload]
    if workload == "prefill":
        prompt = length_prompt(1024, seed=request_id, task="summary").split("] ", 1)[1]
    return completion_body(f"Request {request_id}: {prompt}", limit)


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


def load(args, trace):
    """Send every (index, arrival_s, workload, body) of trace at its arrival time; write all records to args.out."""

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
        if result["ok"]:
            row["scheduled_ttft_s"] = lag + result["ttft_s"]
            if result["output_tokens"] > 1:
                row["inter_token_s"] = (result["e2e_s"] - result["ttft_s"]) / (result["output_tokens"] - 1)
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


def endpoints_from(entries):
    endpoints = {}
    for entry in entries:
        name, _, origin = entry.partition("=")
        url = urlsplit(origin)
        if (not name or name in endpoints or url.scheme != "http" or not url.hostname
                or url.port is None or url.username is not None or url.path not in ("", "/")
                or url.query or url.fragment):
            raise ValueError("use unique NAME=http://HOST:PORT endpoints")
        endpoint = origin.rstrip("/")
        if endpoint in endpoints.values():
            raise ValueError(f"duplicate endpoint {endpoint}")
        endpoints[name] = endpoint
    return endpoints


def health_checks(endpoints):
    result = {}
    for name, url in endpoints.items():
        start = time.perf_counter()
        try:
            with requests.get(url + "/health", timeout=(3, 3), allow_redirects=False) as response:
                ok = response.status_code == 200 and response.json().get("status") == "ok"
                result[name] = {"ok": ok, "http_status": response.status_code,
                                "rtt_s": time.perf_counter() - start}
        except (requests.RequestException, AttributeError, ValueError) as exc:
            result[name] = {"ok": False, "error": str(exc)}
    return result


WORKERS = ("C1", "C2", "C3")


MODEL_NAME = "Qwen3.5-2B-Q4_K_M.gguf"
MODEL_BUILD = "b1-44c20b1"


def deployment_check(endpoints, expected=WORKERS):
    if tuple(endpoints) != tuple(expected) or not all(x["ok"] for x in health_checks(endpoints).values()):
        raise RuntimeError("Expected workers must be healthy before replay")
    deployment = {}
    for worker, endpoint in endpoints.items():
        response = requests.get(endpoint.rstrip("/") + "/props", timeout=10)
        response.raise_for_status()
        props = response.json()
        model = props["model_path"].rsplit("/", 1)[-1]
        build = props["build_info"]
        context = props["default_generation_settings"]["n_ctx"]
        if (model, build) != (MODEL_NAME, MODEL_BUILD) or context < 4096:
            raise RuntimeError(f"{worker} does not match the frozen model, build, or context requirement")
        deployment[worker] = {"model": model, "build": build, "context": context}
    return deployment, verify_templates(endpoints)
