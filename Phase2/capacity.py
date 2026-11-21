"""Measure the isolated single-slot service rate of each endpoint under a fixed mix."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

from pilot import WORKLOADS, make_request, measure


def run(args, profile):
    block = [name for name, count in zip(WORKLOADS, args.mix) for _ in range(count)]
    rng = random.Random(args.seed)
    plan = []
    for _ in range(args.reps):
        rng.shuffle(block)
        plan.extend(block)
    jobs = [(name, make_request(name, args.seed * 10000 + i + 1))
            for i, name in enumerate(plan)]

    endpoints = {}
    for name, endpoint in profile.items():
        url = endpoint["url"]
        warmup = measure(url, make_request("short", 0))
        samples = []
        if warmup["ok"]:
            origin = time.perf_counter()
            for index, (workload, body) in enumerate(jobs):
                sample = measure(url, body)
                samples.append(dict(sample, request_id=index, workload=workload,
                                    requested_tokens=body["n_predict"]))
            elapsed = time.perf_counter() - origin
        else:
            elapsed = None
        valid = len(samples) == len(jobs) and all(
            row["ok"] and row["output_tokens"] == row["requested_tokens"] for row in samples
        )
        rate = len(samples) / elapsed if valid else None
        endpoints[name] = {"warmup": warmup, "elapsed_s": elapsed, "serial_rps": rate,
                           "samples": samples}
        print(f"{name}: {rate:.4f} requests/s" if valid else f"{name}: incomplete benchmark",
              flush=True)

    valid = all(endpoint["serial_rps"] is not None for endpoint in endpoints.values())
    matched_inputs = valid and all(
        len({endpoint["samples"][i]["prompt_tokens"] for endpoint in endpoints.values()}) == 1
        for i in range(len(jobs))
    )
    aggregate = sum(endpoint["serial_rps"] for endpoint in endpoints.values()) if matched_inputs else None
    result = {"seed": args.seed, "blocks": args.reps, "requests_per_endpoint": len(jobs),
              "workload_counts": dict(Counter(plan)), "matched_inputs": matched_inputs,
              "sum_isolated_serial_rps": aggregate, "endpoints": endpoints}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if aggregate is not None:
        print(f"sum of isolated rates for the matched mix: {aggregate:.4f} requests/s")
    return matched_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--mix", type=int, nargs=3, metavar=("SHORT", "PREFILL", "DECODE"),
                        default=[4, 3, 3])
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.reps < 1 or min(args.mix) < 0 or not sum(args.mix):
        parser.error("provide a positive repetition count and nonnegative mix counts with a positive sum")
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    if not profile:
        parser.error("provide a nonempty endpoint profile")
    if not run(args, profile):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
