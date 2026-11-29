"""Batch posterior calibration from factual routed completions only.

The direct tail score remains compiled while its service and output-length
inputs are updated every 100 completed-index observations. Updates run on a
background thread and publish an immutable snapshot without blocking route
decisions. Unchosen-worker outcomes are never treated as observed.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from queue import SimpleQueue
from threading import Lock, Thread
import time

from online_experiment import write_json


WINDOW = 100


@dataclass(frozen=True)
class Snapshot:
    version: int
    prefill_scale: dict
    decode_scale: dict
    output_scale: dict
    update_wall_s: float
    update_cpu_s: float


class BatchCalibration:
    def __init__(self, names, hardware, metadata, demands, request_count, out,
                 worker_prior=50., class_prior=20., min_change=.2):
        if not 0 <= min_change < 1.:
            raise ValueError("The publication threshold must be in [0, 1)")
        self.names = tuple(names)
        self.hardware = hardware
        self.metadata = metadata
        self.demands = demands
        self.limit = (request_count - 1) // WINDOW
        self.worker_prior = worker_prior
        self.class_prior = class_prior
        self.min_change = min_change
        self.out = Path(out)
        self.out.mkdir()
        classes = {row["cls"] for row in metadata.values()}
        self.prefill = {name: [worker_prior, worker_prior] for name in names}
        self.decode = {name: [worker_prior, worker_prior] for name in names}
        self.output = {kind: [class_prior, class_prior] for kind in classes}
        self.latest = Snapshot(0, {name: 1. for name in names},
                               {name: 1. for name in names},
                               {kind: 1. for kind in classes}, 0., 0.)
        self.pending = {}
        self.submitted = 0
        self.lock = Lock()
        self.queue = SimpleQueue()
        self.error = None
        self.save(self.latest, None, [])
        self.worker = Thread(target=self.train, daemon=True)
        self.worker.start()

    def save(self, snapshot, through, indices):
        write_json(self.out / f"v{snapshot.version:02}.json", {
            "version": snapshot.version,
            "training_through_index": through,
            "valid_training_indices": indices,
            "prefill_scale": snapshot.prefill_scale,
            "decode_scale": snapshot.decode_scale,
            "output_scale": snapshot.output_scale,
            "minimum_published_change": self.min_change,
            "raw_prefill_scale": {name: self.prefill[name][0] / self.prefill[name][1]
                                  for name in self.names},
            "raw_decode_scale": {name: self.decode[name][0] / self.decode[name][1]
                                 for name in self.names},
            "raw_output_scale": {kind: self.output[kind][0] / self.output[kind][1]
                                 for kind in self.output},
            "worker_observation_count": {name: self.prefill[name][1] - self.worker_prior
                                         for name in self.names},
            "class_observation_count": {kind: self.output[kind][1] - self.class_prior
                                        for kind in self.output},
            "update_wall_s": snapshot.update_wall_s,
            "update_cpu_s": snapshot.update_cpu_s,
            "saved_utc": datetime.now(timezone.utc).isoformat()})

    def observe_result(self, row):
        index = row["request_id"]
        with self.lock:
            batch = index // WINDOW
            if batch < self.submitted or batch >= self.limit:
                return
            self.pending.setdefault(batch, {}).setdefault(index, row if row["ok"] else None)
            while len(self.pending.get(self.submitted, {})) == WINDOW:
                self.queue.put((self.submitted + 1, self.pending.pop(self.submitted)))
                self.submitted += 1

    def train(self):
        try:
            for version, rows in iter(self.queue.get, None):
                started, cpu_started = time.perf_counter(), time.thread_time()
                valid = []
                for index, row in sorted(rows.items()):
                    if row is None or row.get("endpoint") not in self.prefill:
                        continue
                    name, workload = row["endpoint"], row["workload"]
                    if workload not in self.demands:
                        raise ValueError("Online observation has an unknown workload")
                    demand = self.demands[workload]
                    kind = self.metadata[workload]["cls"]
                    prefill_expect = demand.inputs / self.hardware[name]["prefill_tps"]
                    decode_expect = row["output_tokens"] / self.hardware[name]["decode_tps"]
                    for table, field, expected in (
                            (self.prefill, "prefill_ms", prefill_expect),
                            (self.decode, "decode_ms", decode_expect)):
                        measured_ms = row.get(field)
                        if (expected > .01 and isinstance(measured_ms, (int, float))
                                and measured_ms > 0):
                            measured = measured_ms / 1000
                            table[name][0] += min(2., max(.5, measured / expected))
                            table[name][1] += 1
                    if demand.output > 0 and row["output_tokens"] > 0:
                        self.output[kind][0] += min(2., max(.5, row["output_tokens"] / demand.output))
                        self.output[kind][1] += 1
                    valid.append(index)
                wall, cpu = time.perf_counter() - started, time.thread_time() - cpu_started
                def published(pair):
                    raw = pair[0] / pair[1]
                    return raw if abs(raw - 1.) >= self.min_change else 1.

                snapshot = Snapshot(
                    version,
                    {name: published(self.prefill[name]) for name in self.names},
                    {name: published(self.decode[name]) for name in self.names},
                    {kind: published(self.output[kind]) for kind in self.output},
                    wall, cpu)
                self.save(snapshot, version * WINDOW - 1, valid)
                self.latest = snapshot
        except Exception as exc:
            self.error = exc

    def close(self):
        self.queue.put(None)
        self.worker.join()
        if self.error is not None:
            raise RuntimeError("Background calibration failed") from self.error
        if self.latest.version != self.limit:
            raise RuntimeError("Some 100-request windows did not report outcomes")
