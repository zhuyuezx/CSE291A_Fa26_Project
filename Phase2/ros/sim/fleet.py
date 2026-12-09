"""Simulated fleets built from measured requests.

Every training request was run on the three CPU workers and on each GPU, so the simulator
replays true per-device service times. Each `--device NAME=cpu:Cx` or `--device NAME=<GPU journal>`
fills one slot (C1, C2, ...); a device may be listed more than once to build a larger fleet.
Offered load scales with the fleet's capacity relative to the three-CPU fleet.
"""

from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

import numpy as np

from ros.common import read
from ros.sim.engine import SLOTS, Request
from ros.workload import CLASS_QUOTAS, predicted_output, read_pool, train_lengths

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Phase1" / "harness"))
from run_load import arrivals  # noqa: E402  (Phase1 arrival generator)

CPU_WORKERS = ("C1", "C2", "C3")     # the measured CPU workers (cpu:Cx sources)
FOLDS = 4
CHURN_AT = 200                 # join/leave index in a 400-request simulated trace
RATES = (.14, .18, .23)        # offered load per CPU-fleet capacity unit


# ------------------------------------------------------------- measurements
def load_measurements(root):
    plan = read(root / "train-plan.json")
    samples = {}
    folds = [set() for _ in range(FOLDS)]
    for phase, waves in plan["phases"].items():
        for index, ids in enumerate(waves):
            folds[index % FOLDS].update(ids)
            for worker in CPU_WORKERS:
                directory = root / worker / f"{phase}-{index:02d}"
                attempt = read(directory / "result.json")["attempt"]
                rows = read(directory / attempt / "requests.json")["requests"]
                if [row["workload"] for row in rows] != ids or not all(row["ok"] for row in rows):
                    raise ValueError(f"Missing matched successful requests in {directory}")
                for row in rows:
                    samples.setdefault(row["workload"], {})[worker] = row
    if sum(map(len, folds)) != len(samples) or set.union(*folds) != set(samples):
        raise ValueError("Development folds must partition the measured requests")
    return samples, folds, plan["hardware"]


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


def load_all(old_root, new_plan_path, new_root, data, new_count=666):
    """CPU measurements: 400 earlier requests plus 666 later ones, split into 4 class-stratified folds."""
    old, _, hardware = load_measurements(old_root)
    plan = json.loads(new_plan_path.read_text(encoding="utf-8"))
    metadata = read_pool(data, "train")
    samples = dict(old)
    journals = {w: load_journal(new_root / w / "requests.jsonl", plan, w) for w in CPU_WORKERS}
    if not 1 <= new_count <= 666 or any(len(rows) < new_count for rows in journals.values()):
        raise ValueError(f"All three new-worker journals need at least {new_count} matched rows")
    for request in plan["new_requests"][:new_count]:
        index, key = request["request_id"], request["id"]
        if any(index not in journals[w] for w in CPU_WORKERS):
            raise ValueError(f"The three workers lack matched request index {index}")
        if key in samples:
            raise ValueError("Duplicate measured train ID")
        samples[key] = {w: journals[w][index] for w in CPU_WORKERS}
    if len(samples) != len(old) + new_count or set(samples) - set(metadata):
        raise ValueError("The matched measured train pool has unexpected IDs")
    folds = [set() for _ in range(4)]
    groups = defaultdict(list)
    for key in samples:
        groups[metadata[key]["cls"]].append(key)
    for kind, keys in groups.items():
        random.Random(f"folds:{kind}:2601125").shuffle(keys)
        for index, key in enumerate(keys):
            folds[index % 4].add(key)
    return samples, folds, hardware, metadata


def journal(path):
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if line.strip():
            row = json.loads(line)
            if row.get("ok"):
                rows[row["workload"]] = row
    return rows


def measured_hardware(rows):
    usable = [r for r in rows.values() if r["output_tokens"] >= 16 and r["prefill_ms"] > 0 and r["decode_ms"] > 0]
    return {"prefill_tps": median(1000 * r["prompt_tokens"] / r["prefill_ms"] for r in usable),
            "decode_tps": median(1000 * r["output_tokens"] / r["decode_ms"] for r in usable),
            "health_rtt_s": .002}   # same-VPC health round trip, as for the CPU anchors


def measured_service(row, length):
    return (row["prefill_ms"] + row["decode_ms"] * length / max(1, row["output_tokens"])) / 1000


def fleet_capacity(samples, hardware, slots):
    total = 0.
    for w in slots:
        mean = np.mean([measured_service(s[w], median(x["output_tokens"] for x in s.values()))
                        + hardware[w]["health_rtt_s"] for s in samples.values()])
        total += 1. / mean
    return total


def build_state(args):
    """Fill the three slots; returns samples, folds, hardware, metadata and capacity relative to the CPU fleet."""
    old, folds, cpu_hw, metadata = load_all(*args.cpu_paths)
    devices = []
    for spec in args.device:
        name, source = spec.split("=", 1)
        devices.append((name, source))
    samples, hardware = {}, {}
    SLOTS[:] = [f"C{i + 1}" for i in range(len(devices))]     # one slot per --device (3 in the main study)
    for slot, (name, source) in zip(SLOTS, devices):
        if source.startswith("cpu:"):
            cpu = source[4:]
            hardware[slot] = cpu_hw[cpu]
            for key in old:
                samples.setdefault(key, {})[slot] = old[key][cpu]
        else:
            rows = journal(source)
            missing = set(old) - set(rows)
            if missing:
                raise ValueError(f"{name} lacks {len(missing)} of the training IDs")
            hardware[slot] = measured_hardware(rows)
            for key in old:
                samples.setdefault(key, {})[slot] = rows[key]
    cpu_capacity = fleet_capacity(old, cpu_hw, CPU_WORKERS)
    capacity = fleet_capacity(samples, hardware, SLOTS)
    return samples, folds, hardware, metadata, capacity / cpu_capacity, devices


def availability(scenario, churn):
    """Devices a request may use: `churn` is absent before CHURN_AT (join) or from CHURN_AT on (leave)."""
    def avail(index):
        if scenario == "join" and index < CHURN_AT:
            return [w for w in SLOTS if w != churn]
        if scenario == "leave" and index >= CHURN_AT:
            return [w for w in SLOTS if w != churn]
        return list(SLOTS)
    return avail


def event_availability(events):
    """Devices a request may use under staged churn: events are (kind, slot, index), kind join or leave."""
    def avail(index):
        return [w for w in SLOTS if not any(slot == w and (index < at if kind == "join" else index >= at)
                                            for kind, slot, at in events)]
    return avail


# ------------------------------------------------------------------ traces
def quotas_for(count, quotas=CLASS_QUOTAS):
    total = sum(quotas.values())
    raw = {kind: quota * count / total for kind, quota in quotas.items()}
    counts = {kind: int(math.floor(value)) for kind, value in raw.items()}
    missing = count - sum(counts.values())
    for kind in sorted(raw, key=lambda key: (-(raw[key] - counts[key]), key))[:missing]:
        counts[kind] += 1
    return counts


def mixed_trace(keys, metadata, count, seed, rate, bursty, quotas=CLASS_QUOTAS):
    """Sample `count` requests with the class mix `quotas`; steady (evenly spaced) or bursty arrivals at `rate`."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for key in keys:
        groups[metadata[key]["cls"]].append(key)
    selected = []
    for kind, amount in quotas_for(count, quotas).items():
        if amount and not groups[kind]:
            raise ValueError(f"No held-out measured training IDs for class {kind}")
        selected.extend(rng.choices(sorted(groups[kind]), k=amount))
    rng.shuffle(selected)
    if bursty:
        times = arrivals(count, rate, "bursty", 2., random.Random(f"{seed}:bursts"))
        scale = (count - 1) / (rate * (times[-1] - times[0]))
        times = [(t - times[0]) * scale for t in times]
    else:
        times = [i / rate for i in range(count)]
    return [Request(t, key) for t, key in zip(times, selected)]


def service_prior(ids, metadata, samples, hardware, mode="class-median"):
    lengths = {key: median(row["output_tokens"] for row in samples[key].values()) for key in ids}
    return train_lengths(mode, lengths, metadata)


def predicted(metadata, hardware, length_model, key):
    row = metadata[key]
    output = predicted_output(length_model, row, row["max_tokens"])
    return {w: row["prompt_tokens"] / hardware[w]["prefill_tps"]
            + output / hardware[w]["decode_tps"] + hardware[w]["health_rtt_s"] for w in SLOTS}


def service_matrices(trace, metadata, hardware, prior, samples):
    """(estimate, actual): ridge-prior and true service time of each request on each slot."""
    estimate = np.asarray([[predicted(metadata, hardware, prior, r.workload)[w]
                            for w in SLOTS] for r in trace])
    actual = np.asarray([[(samples[r.workload][w]["prefill_ms"] +
                          samples[r.workload][w]["decode_ms"] *
                          median(samples[r.workload][k]["output_tokens"] for k in SLOTS)
                          / max(1, samples[r.workload][w]["output_tokens"])) / 1000 +
                          hardware[w]["health_rtt_s"] for w in SLOTS] for r in trace])
    return estimate, actual


def build_trace(state, keys, exclude, seed, rate, bursty, requests, quotas=CLASS_QUOTAS):
    """A sampled trace and its (estimate, actual) service matrices; the ridge prior trains outside `exclude`."""
    samples, hardware, metadata = state["samples"], state["hardware"], state["metadata"]
    train = set(samples) - exclude
    prior = service_prior(train, metadata, samples, hardware, "ridge")
    trace = mixed_trace(keys, metadata, requests, seed, rate, bursty, quotas)
    estimate, actual = service_matrices(trace, metadata, hardware, prior, samples)
    return trace, estimate, actual


# ------------------------------------------------------- embedding lengths
def predicted_lengths(keys, metadata, oof):
    """Out-of-fold embedding length predictions (log1p) mapped to tokens and capped."""
    return {k: min(metadata[k]["max_tokens"], max(1., float(np.expm1(oof[k])))) for k in keys}


def service_time(item, length, hw):
    return item["prompt_tokens"] / hw["prefill_tps"] + length / hw["decode_tps"] + hw["health_rtt_s"]
