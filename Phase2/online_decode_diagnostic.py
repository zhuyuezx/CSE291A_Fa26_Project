"""Post hoc diagnostic of the frozen online run; never used for model selection.

Compares each chosen C2 observation with the disjoint matched training pool.
The online run supplies only factual chosen-device outcomes. This is a
mechanism check, not an estimate of the counterfactual routing benefit.
"""

import argparse
import json
from pathlib import Path
from statistics import median

from representative_tail_screen import load_all
from online_experiment import write_json


def summarize(rows, decode_tps):
    groups = {}
    for label, lo, hi in (("1-4", 1, 4), ("5-19", 5, 19),
                          ("20+", 20, float("inf"))):
        selected = [row for row in rows if lo <= row["output_tokens"] <= hi]
        ratios = [row["decode_ms"] / 1000 /
                  (row["output_tokens"] / decode_tps) for row in selected]
        groups[label] = {
            "count": len(ratios),
            "median_unclipped": median(ratios) if ratios else None,
            "mean_clipped_0.5_2": (sum(min(2., max(.5, r)) for r in ratios) /
                                    len(ratios) if ratios else None),
        }
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-measurements", type=Path, required=True)
    parser.add_argument("--new-plan", type=Path, required=True)
    parser.add_argument("--new-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--online-requests", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    training, _, hardware, _ = load_all(args.old_measurements, args.new_plan,
                                         args.new_root, args.data)
    online = json.loads(args.online_requests.read_text(encoding="utf-8"))["requests"]
    if len(training) != 1000 or len(online) != 1000 or not all(r["ok"] for r in online):
        raise ValueError("Expected complete disjoint 1000-ID train and online runs")
    train_c2 = [row["C2"] for row in training.values()]
    live_c2 = [row for row in online if row["endpoint"] == "C2"]
    result = {
        "interpretation": "Post hoc mechanism diagnostic only; no counterfactual performance claim",
        "worker": "C2", "training_count": len(train_c2),
        "online_chosen_count": len(live_c2),
        "hardware_decode_tps": hardware["C2"]["decode_tps"],
        "training_bins": summarize(train_c2, hardware["C2"]["decode_tps"]),
        "online_bins": summarize(live_c2, hardware["C2"]["decode_tps"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({"C2 online count": len(live_c2),
           "training_bins": result["training_bins"],
           "online_bins": result["online_bins"]})


if __name__ == "__main__":
    main()
