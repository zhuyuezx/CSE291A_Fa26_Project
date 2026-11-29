"""Estimate offline p95 routing headroom on measured *training* folds.

The hindsight schedule is a diagnostic only. It sees all arrivals and service
times and is therefore never a deployment policy or a fair live baseline.
"""

import argparse
from pathlib import Path
from statistics import median

from dispatch_screen import (RATES, SEEDS, WORKERS, arrivals, load_measurements,
                             service_tables)
from fit_queue_prior import read_pool
from online_experiment import write_json
from oracle_search import evaluate, run
from simulate import Request, replay


def analyze(measurements, data, iterations):
    samples, folds, hardware = load_measurements(measurements)
    metadata = read_pool(data, "train")
    rows = []
    for fold, held in enumerate(folds):
        estimated, realized = service_tables(samples, held, metadata, hardware)
        for seed in SEEDS[:2]:
            import random
            order = sorted(held)
            random.Random(seed).shuffle(order)
            services = [realized[key] for key in order]
            matrix = [[row[w] for w in WORKERS] for row in services]
            for rate in (.15, .25):
                for bursty in (False, True):
                    times = arrivals(len(order), rate, bursty)
                    trace = [Request(t, key) for t, key in zip(times, order)]
                    ect_rows = replay(trace, services, estimated, "ect")
                    ect_route = [WORKERS.index(row["endpoint"]) for row in ect_rows]
                    reference = evaluate(ect_route, times, matrix)
                    plan = {"requests": [{"arrival_s": t} for t in times]}
                    best, _ = run(plan, matrix, [ect_route], reference, iterations, True)
                    floor = sorted(min(row) for row in matrix)[
                        __import__("math").ceil(.95 * len(matrix)) - 1]
                    rows.append({"fold": fold, "seed": seed, "rate": rate,
                                 "pattern": "bursty" if bursty else "steady",
                                 "ect_p95_s": reference["p95_s"],
                                 "noqueue_floor_s": floor,
                                 "searched_p95_s": best["p95_s"],
                                 "ect_mean_s": reference["mean_s"],
                                 "searched_mean_s": best["mean_s"],
                                 "ect_slo_misses": reference["slo_misses"],
                                 "searched_slo_misses": best["slo_misses"]})
    changes = [100 * (row["searched_p95_s"] / row["ect_p95_s"] - 1) for row in rows]
    return {"interpretation": "Training-only hindsight diagnostic, not a deployable algorithm",
            "iterations_per_trace": iterations, "fold_sizes": list(map(len, folds)),
            "median_searched_p95_change_pct": median(changes), "runs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("measurements", "data", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=3000)
    args = parser.parse_args()
    result = analyze(args.measurements, args.data, args.iterations)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({"median_searched_p95_change_pct": result["median_searched_p95_change_pct"],
           "runs": len(result["runs"])})


if __name__ == "__main__":
    main()
