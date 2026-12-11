"""Device speeds (prefill and decode tokens/s) from anchor measurements."""

from collections import Counter
import json
from statistics import median


def calibration(paths):
    profiles = {}
    for path in paths:
        for worker, evidence in json.loads(path.read_bytes())["endpoints"].items():
            probes = evidence["samples"]
            counts = Counter((p["target_input_tokens"], p["target_output_tokens"]) for p in probes)
            if (worker in profiles or set(counts) != {(128, 32), (128, 128), (1024, 32), (1024, 128)}
                    or set(counts.values()) != {2}
                    or any(not p["ok"] or p["output_tokens"] != p["target_output_tokens"]
                           or min(p["prefill_ms"], p["decode_ms"], p["prompt_tokens"]) <= 0 for p in probes)):
                raise ValueError(f"Invalid or repeated anchor grid for {worker}")
            profiles[worker] = {
                "prefill_tps": median(1000 * p["prompt_tokens"] / p["prefill_ms"] for p in probes),
                "decode_tps": median(1000 * p["output_tokens"] / p["decode_ms"] for p in probes),
                "health_rtt_s": median(evidence["health_rtt_s"]),
            }
    return profiles
