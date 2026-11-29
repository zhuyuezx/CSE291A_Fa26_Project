"""Check that a one-probe join anchor has a narrow, reproducible contract."""

import json
from pathlib import Path

import pytest

from shared_cpu_prior import calibration, quick_calibration


def test_quick_anchor_matches_held_out_grid_with_small_error(tmp_path):
    source = (Path(__file__).resolve().parents[1] / "models" / "phase2" /
              "fengfei-prior-4cpu-20261122" / "anchors-c3-c4.json")
    if not source.exists():
        pytest.skip("Historical C4 grid is not available in this checkout")
    grid = json.loads(source.read_text(encoding="utf-8"))
    evidence = grid["endpoints"]["C4"]
    probe = next(p for p in evidence["samples"] if
                 (p["target_input_tokens"], p["target_output_tokens"], p["prompt_seed"])
                 == (128, 32, 0))
    quick = tmp_path / "quick.json"
    quick.write_text(json.dumps({"endpoints": {"C4": {
        "samples": [probe], "health_rtt_s": evidence["health_rtt_s"]}}}),
        encoding="utf-8")
    estimated = quick_calibration(quick)
    measured = calibration([source])["C4"]
    for rate in ("prefill_tps", "decode_tps"):
        assert abs(estimated[rate] / measured[rate] - 1) < .10
    probe["output_tokens"] = 31
    quick.write_text(json.dumps({"endpoints": {"C4": {
        "samples": [probe], "health_rtt_s": evidence["health_rtt_s"]}}}),
        encoding="utf-8")
    with pytest.raises(ValueError):
        quick_calibration(quick)
