"""Screen dispatch rules using separate measured development waves."""

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import random
from statistics import mean, median

from simulate import Request, replay, summarize


WORKERS = ("C1", "C2", "C3")
RATES = (0.10, 0.15, 0.20, 0.25)
FOLDS = 4
SEEDS = (41, 53, 67, 79, 97)


def read_json(path):
    return json.loads(path.read_bytes())


def load_measurements(root):
    plan = read_json(root / "train-plan.json")
    samples = {}
    folds = [set() for _ in range(FOLDS)]
    for phase, waves in plan["phases"].items():
        for index, ids in enumerate(waves):
            folds[index % FOLDS].update(ids)
            for worker in WORKERS:
                directory = root / worker / f"{phase}-{index:02d}"
                attempt = read_json(directory / "result.json")["attempt"]
                rows = read_json(directory / attempt / "requests.json")["requests"]
                if [row["workload"] for row in rows] != ids or not all(row["ok"] for row in rows):
                    raise ValueError(f"Missing matched successful requests in {directory}")
                for row in rows:
                    samples.setdefault(row["workload"], {})[worker] = row
    if sum(map(len, folds)) != len(samples) or set.union(*folds) != set(samples):
        raise ValueError("Development folds must partition the measured requests")
    return samples, folds, plan["hardware"]


def reference_output(rows):
    """Use a common measured output length only in the simulator's service oracle."""
    return median(row["output_tokens"] for row in rows.values())


def service_tables(samples, held, metadata, hardware):
    lengths = defaultdict(list)
    for key in sorted(samples.keys() - held):
        lengths[metadata[key]["cls"]].append(reference_output(samples[key]))
    centers = {kind: median(values) for kind, values in lengths.items()}
    fallback = median(value for values in lengths.values() for value in values)
    predicted = {worker: {} for worker in WORKERS}
    realized = {key: {} for key in held}
    for key in held:
        item = metadata[key]
        output = min(item["max_tokens"], max(1, centers.get(item["cls"], fallback)))
        common_output = reference_output(samples[key])
        for worker in WORKERS:
            hw, raw = hardware[worker], samples[key][worker]
            predicted[worker][key] = (item["prompt_tokens"] / hw["prefill_tps"]
                                      + output / hw["decode_tps"] + hw["health_rtt_s"])
            realized[key][worker] = (
                (raw["prefill_ms"] + raw["decode_ms"] * common_output / max(1, raw["output_tokens"]))
                / 1000 + hw["health_rtt_s"])
    return predicted, realized


class Lookahead:
    """Charge an assignment for the delay it could impose on the next arrival."""

    def __init__(self, predicted, mode):
        self.predicted = predicted
        self.mode = mode
        self.recent = deque(maxlen=16)
        self.gaps = deque(maxlen=16)
        self.previous_arrival = None

    def __call__(self, request, completion, service):
        if self.previous_arrival is not None:
            self.gaps.append(request.arrival_s - self.previous_arrival)
        self.previous_arrival = request.arrival_s
        scores = completion.copy()
        pair_maxima = dict.fromkeys(WORKERS, 0.)
        if self.recent:
            gap = mean(self.gaps)
            after_gap = {worker: max(0., completion[worker] - service[worker] - gap)
                         for worker in WORKERS}
            for workload in self.recent:
                next_finish = {worker: after_gap[worker] + self.predicted[worker][workload]
                               for worker in WORKERS}
                first, second, _ = sorted(WORKERS, key=next_finish.get)
                extra = max(0., completion[first] - gap) - after_gap[first]
                bypass = next_finish[second] - next_finish[first]
                impact = min(extra, bypass)
                scores[first] += impact / len(self.recent)
                if self.mode == "tail":
                    for worker in WORKERS:
                        next_latency = next_finish[first] + (impact if worker == first else 0.)
                        pair_maxima[worker] += max(completion[worker], next_latency)
        self.recent.append(request.workload)
        fastest = min(completion.values())
        cap = fastest + min(1., 0.10 * fastest) if self.mode == "limited" else float("inf")
        return min((worker for worker in WORKERS if completion[worker] <= cap),
                   key=lambda worker: (pair_maxima[worker], scores[worker]))


def arrivals(count, rate, bursty):
    if not bursty:
        return [index / rate for index in range(count)]
    times = [8 * (index // 8) + 0.2 * (index % 8) for index in range(count)]
    return [value / times[-1] * (count - 1) / rate for value in times]


def screen(root, pool):
    samples, folds, hw = load_measurements(root)
    metadata = {}
    with pool.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                if item["id"] in samples and item["split"] == "train":
                    metadata[item["id"]] = item
    if set(metadata) != set(samples):
        raise ValueError("The screen only accepts measured training requests")

    runs = []
    for fold, held in enumerate(folds):
        estimated, realized = service_tables(samples, held, metadata, hw)
        for seed in SEEDS:
            order = sorted(held)
            random.Random(seed).shuffle(order)
            durations = [realized[key] for key in order]
            for rate in RATES:
                for bursty in (False, True):
                    trace = [Request(t, key) for t, key in zip(arrivals(len(order), rate, bursty), order)]
                    policies = {"ect": "ect", "fifo": "fifo", "round-robin": "round-robin",
                                "lookahead": Lookahead(estimated, "sum"),
                                "limited-lookahead": Lookahead(estimated, "limited"),
                                "tail-lookahead": Lookahead(estimated, "tail")}
                    metrics = {name: summarize(replay(trace, durations, estimated, policy), 25.)
                               for name, policy in policies.items()}
                    runs.append({"fold": fold, "seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady", "metrics": metrics})
    return {"fold_sizes": list(map(len, folds)), "runs": runs}


def median_paired_p95_changes(runs):
    key = "p95_e2e_s"
    return {
        name: round(100 * median(run["metrics"][name][key] / run["metrics"]["ect"][key] - 1
                                 for run in runs), 2)
        for name in runs[0]["metrics"] if name != "ect"
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("pool", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = screen(args.measurements, args.pool)
    results["median_paired_p95_change_pct"] = median_paired_p95_changes(results["runs"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for rate in RATES:
        for pattern in ("steady", "bursty"):
            runs = [r for r in results["runs"] if r["rate"] == rate and r["pattern"] == pattern]
            group = [r["metrics"] for r in runs]
            scores = {name: round(median(row[name]["p95_e2e_s"] for row in group), 2)
                      for name in group[0]}
            print(rate, pattern, scores, median_paired_p95_changes(runs))
    print("Overall paired change in p95 (%)", results["median_paired_p95_change_pct"])


if __name__ == "__main__":
    main()
