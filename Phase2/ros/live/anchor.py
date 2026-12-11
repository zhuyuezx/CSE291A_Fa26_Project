"""Measure a device's speed on a fixed prompt-length x output-length grid (the anchor file).

The router derives each device's prefill and decode rates and health round trip from this file
(ros.devices.calibration). Run once per device before a physical run:

    python -m ros.live.anchor --endpoint T4=http://10.0.0.5:8080 --out data/anchors/T4.json
"""

import argparse
import json
from pathlib import Path
import random
import sys
import time

import requests

from ros.live.client import grid_body, make_request, measure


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", action="append", required=True, metavar="NAME=URL")
    parser.add_argument("--input-grid", nargs="+", type=int, default=[128, 1024])   # the grid that
    parser.add_argument("--output-grid", nargs="+", type=int, default=[32, 128])    # ros.devices.calibration
    parser.add_argument("--reps", type=int, default=2)                              # accepts
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    endpoints = [entry.partition("=") for entry in args.endpoint]
    if args.reps < 1 or any(not name or not sep or not url for name, sep, url in endpoints):
        parser.error("provide at least one repetition and specify endpoints as NAME=URL")
    if len({name for name, _, _ in endpoints}) != len(endpoints):
        parser.error("endpoint names must be distinct")
    if any(size < 1 for size in (*args.input_grid, *args.output_grid)):
        parser.error("input and output grid sizes must be positive")
    grid(args)


if __name__ == "__main__":
    main()
