"""Measure paired requests on two endpoints while varying one endpoint's backlog."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
from threading import Barrier, Event
import time

from pilot import WORKLOADS, completion_body, make_request, measure


def timed_call(url, body, origin, on_first_token=None):
    sent = time.perf_counter() - origin
    result = measure(url, body, on_first_token)
    return dict(result, sent_s=sent, completed_s=time.perf_counter() - origin)


def paired_calls(pool, endpoints, body, origin):
    gate = Barrier(len(endpoints))

    def send(endpoint):
        gate.wait(timeout=10)
        return timed_call(endpoint["url"], body, origin)

    pending = {name: pool.submit(send, endpoint) for name, endpoint in endpoints.items()}
    return {name: future.result() for name, future in pending.items()}


def compare(records, endpoints, workload, load_endpoint, background, max_skew_s):
    sent = [r["sent_s"] for r in records.values()]
    skew = max(sent) - min(sent)
    matches = (all(r["ok"] for r in records.values()) and
               len({(r["prompt_tokens"], r["output_tokens"]) for r in records.values()}) == 1)
    load_finished = background["completed_s"] if background else None
    remaining = (max(0.0, load_finished - records[load_endpoint]["sent_s"])
                 if load_finished is not None else 0.0)
    # The background completion is observed afterward. This diagnostic uses
    # more queue information than a live router has at dispatch.
    retrospective = {
        name: endpoint["service_s"][workload] + (remaining if name == load_endpoint else 0.0)
        for name, endpoint in endpoints.items()
    }
    valid = matches and skew <= max_skew_s and (background is None or background["ok"])
    return {
        "matched_tokens": matches,
        "start_skew_s": skew,
        "background_remaining_proxy_s": remaining,
        "eligible_pair": valid,
        "observed_winner": min(records, key=lambda n: records[n]["completed_s"]) if valid else None,
        "idle_profile_winner": min(endpoints, key=lambda n: endpoints[n]["service_s"][workload]),
        "retrospective_winner": min(retrospective, key=retrospective.get) if valid else None,
        "profile_plus_measured_remaining_s": retrospective,
    }


def run(args):
    endpoints = json.loads(args.profile.read_text(encoding="utf-8"))
    if len(endpoints) != 2 or args.background not in endpoints:
        raise ValueError("provide a two-endpoint profile and name one endpoint for background work")
    load_url = endpoints[args.background]["url"]
    background_body = completion_body("Write a long description of a coastal town.", args.background_tokens)
    calibration = measure(load_url, background_body)
    if not calibration["ok"] or calibration["output_tokens"] != args.background_tokens:
        raise RuntimeError(f"background calibration failed: {calibration}")

    # Preserve the same foreground request across all queue levels in a repeat.
    plan = [(workload, fraction, rep)
            for workload in args.workload
            for fraction in [None, *args.fractions]
            for rep in range(args.reps)]
    random.Random(args.seed).shuffle(plan)
    origin = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for workload, fraction, rep in plan:
            body = make_request(workload, rep + 1)
            background = None
            if fraction is not None:
                ready = Event()
                first_token = []

                def mark_started():
                    first_token.append(time.perf_counter() - origin)
                    ready.set()

                def background_call():
                    try:
                        return timed_call(load_url, background_body, origin, mark_started)
                    finally:
                        ready.set()

                future = pool.submit(background_call)
                if not ready.wait(180) or not first_token:
                    rows.append({"workload": workload, "rep": rep, "fraction": fraction,
                                 "eligible_pair": False, "error": "no background token observed",
                                 "background": future.result()})
                    continue
                target_s = first_token[0] + fraction * calibration["decode_ms"] / 1000
                time.sleep(max(0.0, target_s - (time.perf_counter() - origin)))
            records = paired_calls(pool, endpoints, body, origin)
            if fraction is not None:
                background = dict(future.result(), first_token_s=first_token[0])
                if background["ok"] and background["output_tokens"] != args.background_tokens:
                    background.update(ok=False, error="background output stopped early")
            result = compare(records, endpoints, workload, args.background, background,
                             args.max_skew_ms / 1000)
            rows.append(dict(result, workload=workload, fraction=fraction, rep=rep,
                             requests=records, background=background))
            print(f"{workload} {fraction}: {result['observed_winner']}", flush=True)

    output = {
        "profile": str(args.profile), "endpoints": list(endpoints),
        "background_endpoint": args.background, "background_tokens": args.background_tokens,
        "order_seed": args.seed, "max_skew_ms": args.max_skew_ms,
        "background_calibration": calibration, "trials": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(row['eligible_pair'] for row in rows)}/{len(rows)} eligible pairs")
    return all(row["eligible_pair"] for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--background", required=True)
    parser.add_argument("--workload", choices=WORKLOADS, nargs="+", default=list(WORKLOADS))
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.5, 0.9])
    parser.add_argument("--background-tokens", type=int, default=384)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-skew-ms", type=float, default=50.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.reps < 1 or args.background_tokens < 1:
        parser.error("repetitions and background tokens must be positive")
    if not all(0 <= f <= 1 for f in args.fractions):
        parser.error("fractions must be between 0 and 1")
    if not math.isfinite(args.max_skew_ms) or args.max_skew_ms <= 0:
        parser.error("maximum start skew must be finite and positive")
    if not run(args):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
