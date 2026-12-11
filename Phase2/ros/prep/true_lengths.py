"""Measured output length of every plan request on every device, for the ro-s-oracle diagnostic.

Greedy decoding is deterministic on one device (repeat runs never changed a length) but not across
hardware types, so lengths are kept per device. Lengths already observed in physical runs are reused;
each --measure device is sent its missing requests one at a time (the same request body as a physical
run) and every reply is appended to <raw>/<device>.jsonl, so an interrupted run resumes. --same
copies one device's lengths to an identical device (L4B=L4A: the two L4s agreed on 805 of 805).

usage (from Phase2/, on the router): python -m ros.prep.true_lengths --data data/workloads/gpu-test-holdout
    --plan data/plans/gpu-trace1.json --results results/physical --raw data/measurements/holdout-lengths
    --measure T4=http://172.31.11.54:8080 --measure L4A=http://172.31.56.6:8080 --same L4B=L4A
    --devices T4 L4A L4B --out data/true-lengths/gpu-fleet.json
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from ros.common import read, write_json
from ros.live.client import chat_body, measure
from ros.workload import read_pool


def observed(results, raw, ids):
    """{workload: {device: output tokens}} from physical-run logs and earlier measurements."""
    seen = defaultdict(dict)
    rows = []
    for path in sorted(results.glob("*/*/*/attempt-*/requests.json")):
        data = read(path)
        rows += data["requests"] if isinstance(data, dict) else data
    for path in sorted(raw.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        if r.get("ok") and r.get("output_tokens") and r.get("workload") in ids:
            device, tokens = r["endpoint"], r["output_tokens"]
            if seen[r["workload"]].setdefault(device, tokens) != tokens:
                raise ValueError(f"{r['workload']} has two lengths on {device}")
    return seen


def measure_device(device, url, todo, metadata, max_tokens, raw):
    with (raw / f"{device}.jsonl").open("a", encoding="utf-8") as out:
        for k, workload in enumerate(todo, 1):
            record = measure(url, chat_body(metadata[workload], max_tokens[workload]), read_timeout=900)
            if not record["ok"]:
                raise RuntimeError(f"{device} failed on {workload}: {record.get('error')}")
            out.write(json.dumps({"workload": workload, "endpoint": device, "ok": True,
                                  "output_tokens": record["output_tokens"],
                                  "decode_ms": record.get("decode_ms")}) + "\n")
            out.flush()
            print(f"{device} {k}/{len(todo)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for field in ("data", "plan", "results", "raw", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", required=True, help="devices the output must cover")
    parser.add_argument("--measure", action="append", default=[], metavar="DEVICE=URL")
    parser.add_argument("--same", action="append", default=[], metavar="COPY=SOURCE")
    a = parser.parse_args()
    plan = read(a.plan)
    ids = [r["id"] for r in plan["requests"]]
    max_tokens = {r["id"]: r["max_tokens"] for r in plan["requests"]}
    metadata = read_pool(a.data, "test")
    a.raw.mkdir(parents=True, exist_ok=True)
    same = dict(s.split("=") for s in a.same)

    seen = observed(a.results, a.raw, set(ids))
    jobs = {}
    for spec in a.measure:
        device, url = spec.split("=", 1)
        jobs[device] = (url, [w for w in ids if device not in seen[w]])
        print(device, "to measure:", len(jobs[device][1]), flush=True)
    with ThreadPoolExecutor(max(1, len(jobs))) as pool:        # devices in parallel, requests in sequence
        for f in [pool.submit(measure_device, d, url, todo, metadata, max_tokens, a.raw)
                  for d, (url, todo) in jobs.items()]:
            f.result()

    seen = observed(a.results, a.raw, set(ids))
    lengths = {}
    for w in ids:
        row = {d: seen[w].get(d, seen[w].get(same.get(d))) for d in a.devices}
        if None in row.values():
            raise ValueError(f"{w} has no length for {[d for d, v in row.items() if v is None]}")
        lengths[w] = row
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out, {"purpose": "measured output tokens per request and device (ro-s-oracle diagnostic)",
                       "plan_dataset_sha256": plan["dataset_sha256"], "devices": a.devices, "same": same,
                       "lengths": lengths})
    print("wrote", a.out, len(lengths), "requests x", len(a.devices), "devices")


if __name__ == "__main__":
    main()
