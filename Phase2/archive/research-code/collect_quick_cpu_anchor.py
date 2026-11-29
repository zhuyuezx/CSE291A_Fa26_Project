"""Collect one fresh, fixed-shape C4 hardware probe before scored join runs."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import requests

from pilot import grid_body, make_request, measure
from shared_cpu_prior import quick_calibration


MODEL = "Qwen3.5-2B-Q4_K_M.gguf"
BUILD = "b1-44c20b1"


def collect(endpoint, out):
    if out.exists():
        raise FileExistsError(f"Refusing to replace an acquired anchor: {out}")
    started = time.perf_counter()
    props_response = requests.get(endpoint.rstrip("/") + "/props", timeout=10)
    props_response.raise_for_status()
    props = props_response.json()
    deployment = {"model": props["model_path"].rsplit("/", 1)[-1],
                  "build": props["build_info"],
                  "context": props["default_generation_settings"]["n_ctx"]}
    if ((deployment["model"], deployment["build"]) != (MODEL, BUILD)
            or deployment["context"] < 4096):
        raise ValueError("C4 model, build, or context differs from the CPU fleet")
    warmup = measure(endpoint, make_request("short", 0))
    if not warmup["ok"]:
        raise RuntimeError(f"C4 warm-up failed: {warmup.get('error')}")
    rtts = []
    for _ in range(5):
        begin = time.perf_counter()
        response = requests.get(endpoint.rstrip("/") + "/health", timeout=5)
        response.raise_for_status()
        rtts.append(time.perf_counter() - begin)
    probe = measure(endpoint, grid_body(128, 32, 0))
    probe.update(target_input_tokens=128, target_output_tokens=32,
                 prompt_seed=0)
    if not probe["ok"] or probe["output_tokens"] != 32:
        raise RuntimeError("C4 short probe did not produce all 32 requested tokens")
    record = {"mode": "one-fixed-128x32-probe", "collected_utc":
              datetime.now(timezone.utc).isoformat(),
              "acquisition_wall_s": time.perf_counter() - started,
              "deployment": deployment,
              "endpoints": {"C4": {"url": endpoint, "health_rtt_s": rtts,
                                   "warmup": warmup, "samples": [probe]}}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return quick_calibration(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(collect(args.endpoint, args.out))
