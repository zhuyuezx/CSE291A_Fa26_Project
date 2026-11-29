"""How do golden (guarded hindsight) schedules differ from ECT? Train-only.

Reads routes saved by ``golden_gap.py --save-routes`` on development cells,
rebuilds each trace's estimates, and summarizes where golden deviates from
ECT: deviation rate by class and output-cap bucket, the worker pattern of
deviations, the ECT-estimated completion penalty golden accepts, and which
requests become slower or faster.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from dispatch_policy_learning import service_prior
from dispatch_tail_search import trace_data
from online_experiment import write_json
from oracle_search import evaluate
from representative_tail_screen import load_all, mixed_trace

WORKERS = ("C1", "C2", "C3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "routes", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    a = parser.parse_args()
    samples, folds, hardware, metadata = load_all(a.old_measurements, a.new_plan,
                                                  a.new_root, a.data)
    rows = json.loads(a.routes.read_text(encoding="utf-8"))["rows"]
    dev = Counter()
    total = Counter()
    pattern = Counter()
    penalty = []
    slower, faster = Counter(), Counter()
    by_load = defaultdict(list)
    pos_in_queue = []
    for r in rows:
        held = folds[r["fold"]]
        prior = service_prior(set(samples) - held, metadata, samples, hardware, "ridge")
        trace = mixed_trace(held, metadata, 400, r["seed"], r["rate"], r["bursty"])
        arrivals, estimate, actual, long_output = trace_data(
            held, r["seed"], r["rate"], r["bursty"], metadata, hardware, prior, samples,
            trace=trace)
        ect = [WORKERS.index(w) if isinstance(w, str) else int(w) for w in r["ect_routes"]]
        gold = [WORKERS.index(w) if isinstance(w, str) else int(w)
                for w in r["golden_guarded_routes"]]
        e_resp = evaluate(ect, arrivals.tolist(), actual.tolist())["response"]
        g_resp = evaluate(gold, arrivals.tolist(), actual.tolist())["response"]
        # ECT-estimated completion under golden's own visible state.
        queue = [[], [], []]
        available = np.zeros(3)
        deviations = 0
        for i, now in enumerate(arrivals):
            waits = np.zeros(3)
            for j in range(3):
                queue[j] = [x for x in queue[j] if x[1] > now]
                waits[j] = sum(max(0., e - max(0., now - s)) for s, f, e in queue[j])
            completion = waits + estimate[i]
            best = int(np.argmin(completion))
            g = gold[i]
            kind = metadata[trace[i].workload]["cls"]
            total[kind] += 1
            if g != best:
                dev[kind] += 1
                deviations += 1
                pattern[(WORKERS[best], WORKERS[g], "long" if long_output[i] else "short")] += 1
                penalty.append(float(completion[g] - completion[best]))
                pos_in_queue.append(len(queue[g]))
            start = max(now, available[g])
            available[g] = start + actual[i, g]
            queue[g].append((start, available[g], estimate[i, g]))
            kindr = metadata[trace[i].workload]["cls"]
            if g_resp[i] > e_resp[i] + 1:
                slower[kindr] += 1
            elif g_resp[i] < e_resp[i] - 1:
                faster[kindr] += 1
        by_load[(r["rate"], r["bursty"])].append(deviations / len(arrivals))
    summary = {
        "deviation_rate_by_class": {k: round(dev[k] / total[k], 3) for k in sorted(total)},
        "overall_deviation_rate": round(sum(dev.values()) / sum(total.values()), 3),
        "deviation_rate_by_load": {f"{k[0]}_{'bursty' if k[1] else 'steady'}": round(float(np.mean(v)), 3)
                                   for k, v in sorted(by_load.items())},
        "top_deviation_patterns_ect_best_to_golden": [
            [f"{a}->{b} ({c})", n] for (a, b, c), n in pattern.most_common(10)],
        "ect_estimated_penalty_accepted_s": {
            "median": round(median(penalty), 2), "p75": round(float(np.percentile(penalty, 75)), 2),
            "p90": round(float(np.percentile(penalty, 90)), 2)} if penalty else None,
        "golden_choice_queue_length_when_deviating": dict(Counter(pos_in_queue).most_common(6)),
        "requests_slower_by_class_vs_ect": dict(slower),
        "requests_faster_by_class_vs_ect": dict(faster),
    }
    write_json(a.out, {"interpretation": "Train-only analysis of golden vs ECT decisions",
                       "summary": summary})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
