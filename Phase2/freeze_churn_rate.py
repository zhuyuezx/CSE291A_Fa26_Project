"""Freeze a lower-rate device-loss plan from a selected, outcome-blind trace."""

import argparse
import hashlib
import json
from pathlib import Path

from online_experiment import write_json


def freeze(source, rate, out):
    original = json.loads(source.read_text(encoding="utf-8"))
    old_rate = float(original["rate"])
    if rate <= 0 or rate >= old_rate:
        raise ValueError("The device-loss plan needs a positive lower rate")
    requests = original["requests"]
    if (not requests or requests[0]["arrival_s"] != 0
            or [row["request_id"] for row in requests] != list(range(len(requests)))):
        raise ValueError("The source must be a complete zero-based frozen trace")
    result = {**original, "rate": rate,
              "requests": [{**row, "arrival_s": row["arrival_s"] * old_rate / rate}
                           for row in requests],
              "derived_from_plan_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "reason": "Train-only capacity screen found main-rate two-worker overload after graceful leave"}
    if out.exists() and json.loads(out.read_text(encoding="utf-8")) != result:
        raise ValueError("Refusing to replace a different frozen churn plan")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return {"requests": len(requests), "rate": rate,
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(freeze(args.source, args.rate, args.out))


if __name__ == "__main__":
    main()
