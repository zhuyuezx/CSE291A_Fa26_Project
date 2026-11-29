"""Check factual-only, out-of-order batch publication and service updates."""

import json
from pathlib import Path

from online_tail_calibration import BatchCalibration
from queue_aware_prior import Demand


def test_batch_calibration_publishes_after_full_first_window(tmp_path: Path):
    names = ("C1", "C2", "C3")
    hardware = {name: {"prefill_tps": 100., "decode_tps": 10.,
                       "health_rtt_s": 0.} for name in names}
    metadata = {f"r{i}": {"cls": "math", "prompt_tokens": 100,
                           "max_tokens": 200} for i in range(200)}
    demands = {key: Demand(100, 200, 100.) for key in metadata}
    learner = BatchCalibration(names, hardware, metadata, demands, 200,
                               tmp_path / "checkpoints", worker_prior=10.,
                               class_prior=10.)
    rows = [{"ok": True, "request_id": i, "endpoint": "C1",
             "workload": f"r{i}", "output_tokens": 200,
             "prefill_ms": 1500., "decode_ms": 30000.}
            for i in range(100)]
    for row in rows[1:]:
        learner.observe_result(row)
    assert learner.latest.version == 0
    learner.observe_result(rows[0])
    learner.close()
    assert learner.latest.version == 1
    assert learner.latest.prefill_scale["C1"] > 1.
    assert learner.latest.decode_scale["C1"] > 1.
    assert learner.latest.output_scale["math"] > 1.
    assert learner.latest.prefill_scale["C2"] == 1.
    assert (tmp_path / "checkpoints" / "v01.json").exists()


def test_success_without_server_timings_keeps_batch_alive(tmp_path: Path):
    hardware = {"C1": {"prefill_tps": 100., "decode_tps": 10.,
                       "health_rtt_s": 0.}}
    metadata = {f"r{i}": {"cls": "math"} for i in range(200)}
    demands = {key: Demand(100, 200, 100.) for key in metadata}
    learner = BatchCalibration(("C1",), hardware, metadata, demands, 200,
                               tmp_path / "checkpoints")
    for i in range(100):
        learner.observe_result({"ok": True, "request_id": i,
                                "endpoint": "C1", "workload": f"r{i}",
                                "output_tokens": 100})
    learner.close()
    assert learner.latest.version == 1
    assert learner.latest.prefill_scale["C1"] == 1.
    assert learner.latest.decode_scale["C1"] == 1.


def test_small_factual_change_is_checkpointed_without_changing_route_scale(tmp_path: Path):
    hardware = {"C1": {"prefill_tps": 100., "decode_tps": 10.,
                       "health_rtt_s": 0.}}
    metadata = {f"r{i}": {"cls": "math"} for i in range(200)}
    demands = {key: Demand(100, 200, 100.) for key in metadata}
    learner = BatchCalibration(("C1",), hardware, metadata, demands, 200,
                               tmp_path / "checkpoints", worker_prior=10.,
                               class_prior=10., min_change=.2)
    for i in range(100):
        learner.observe_result({"ok": True, "request_id": i,
                                "endpoint": "C1", "workload": f"r{i}",
                                "output_tokens": 110,
                                "prefill_ms": 1100., "decode_ms": 12100.})
    learner.close()
    assert learner.latest.version == 1
    assert learner.latest.prefill_scale["C1"] == 1.
    assert learner.latest.decode_scale["C1"] == 1.
    assert learner.latest.output_scale["math"] == 1.
    checkpoint = json.loads((tmp_path / "checkpoints" / "v01.json").read_text())
    assert checkpoint["raw_prefill_scale"]["C1"] > 1.
    assert checkpoint["minimum_published_change"] == .2
