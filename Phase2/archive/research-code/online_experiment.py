"""Run matched batch-learning experiments on existing llama.cpp endpoints."""

import argparse
from collections import Counter, defaultdict, deque
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import mean, median
import time
from urllib.parse import urlsplit

import requests

from acquisition import make_linear_prior, make_prior, replace_estimate, score_probes
from live_pilot import paired_comparison, replay
from pilot import arrivals, grid_body, make_request, measure
from simulate import Request


ACTIVE = ("uniform", "uncertainty", "fixed-state", "queue-rollout")
ROUTING_BASELINES = ("round-robin", "fifo", "ect", "least-outstanding")
DEFAULT_POLICIES = ("round-robin", "fifo", "ect", "passive", "fixed-state", "queue-rollout")
POLICIES = (*ROUTING_BASELINES, "prior", "prior-control", "passive", *ACTIVE)


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def endpoints_from(entries):
    endpoints = {}
    for entry in entries:
        name, _, origin = entry.partition("=")
        url = urlsplit(origin)
        if (not name or name in endpoints or url.scheme != "http" or not url.hostname
                or url.port is None or url.username is not None or url.path not in ("", "/")
                or url.query or url.fragment):
            raise ValueError("use unique NAME=http://HOST:PORT endpoints")
        endpoint = origin.rstrip("/")
        if endpoint in endpoints.values():
            raise ValueError(f"duplicate endpoint {endpoint}")
        endpoints[name] = endpoint
    return endpoints


def health_checks(endpoints):
    result = {}
    for name, url in endpoints.items():
        start = time.perf_counter()
        try:
            with requests.get(url + "/health", timeout=(3, 3), allow_redirects=False) as response:
                ok = response.status_code == 200 and response.json().get("status") == "ok"
                result[name] = {"ok": ok, "http_status": response.status_code,
                                "rtt_s": time.perf_counter() - start}
        except (requests.RequestException, AttributeError, ValueError) as exc:
            result[name] = {"ok": False, "error": str(exc)}
    return result


def valid_result(row, output):
    return (row.get("ok") and row.get("output_tokens") == output
            and isinstance(row.get("prompt_tokens"), int) and row["prompt_tokens"] > 0
            and math.isfinite(row["e2e_s"]) and row["e2e_s"] > 0)


def fit_prior(args, endpoints, shapes, missing, journal):
    for name, url in endpoints.items():
        warm = measure(url, make_request("short", 0))
        journal(dict(warm, stage="warmup", worker=name))
        if not valid_result(warm, 24):
            raise RuntimeError(f"{name} failed the llama.cpp streaming warm-up")
    measured = {name: defaultdict(list) for name in endpoints}
    for shape in (shape for shape in shapes if shape[0] != missing):
        for i in range(args.anchor_reps):
            seed = f"{args.seed}:anchor:{i}"
            body = grid_body(*shape, seed)
            prompt_tokens = None
            for name, url in endpoints.items():
                row = measure(url, body)
                journal(dict(row, stage="anchor", worker=name, shape=shape, prompt_seed=seed))
                if not valid_result(row, shape[1]) or prompt_tokens not in (None, row["prompt_tokens"]):
                    raise RuntimeError(f"{name}/{shape} failed the matched-token calibration check")
                prompt_tokens = row["prompt_tokens"]
                measured[name][shape].append(row["e2e_s"])
    anchors = {name: {shape: median(samples) for shape, samples in rows.items()}
               for name, rows in measured.items()}
    fit = make_linear_prior if args.prior_model == "linear" else make_prior
    return fit(anchors, shapes, missing)


class BatchLearner:
    def __init__(self, prior, window):
        self.prior = prior
        self.window = window
        self.recent = defaultdict(lambda: deque(maxlen=window))

    def propose(self, current, cell, duration):
        samples = [*self.recent.get(cell, ()), duration][-self.window:]
        worker, shape = cell
        return replace_estimate(current, cell, median([self.prior[worker][shape], *samples]))

    def publish(self, observations):
        for cell, duration in observations:
            self.recent[cell].append(duration)
        return {worker: {shape: median([value, *self.recent.get((worker, shape), ())])
                         for shape, value in costs.items()} for worker, costs in self.prior.items()}

    def spread(self, cell):
        return max(0.05, 0.25 / math.sqrt(1 + len(self.recent.get(cell, ()))))


def observed_batch(records, workloads, endpoints):
    observations = []
    for row in sorted(records, key=lambda item: item["sent_s"] + item["e2e_s"]):
        shape = workloads[row["workload"]]
        if not valid_result(row, shape[1]) or row.get("endpoint") not in endpoints or "queue_s" not in row:
            raise RuntimeError(f"request {row['request_id']} failed the routed timing/token check")
        service = row["e2e_s"] - row["queue_s"]
        if not math.isfinite(service) or service <= 0 or row["queue_s"] < 0:
            raise RuntimeError(f"request {row['request_id']} has invalid service time")
        observations.append(((row["endpoint"], shape), service))
    return observations


def choose_probe(args, policy, records, workloads, estimates, learner, missing, rng):
    candidates = [(worker, shape) for worker, costs in estimates.items() for shape, seconds in costs.items()
                  if shape[0] == missing and seconds * (1 + learner.spread((worker, shape))) <= args.probe_slot]
    if not candidates:
        return None, []
    if policy == "uniform":
        return rng.choice(candidates), []

    recent = sorted(records, key=lambda row: row["sent_s"])[-args.horizon:]
    trace = [Request(row["sent_s"] - recent[0]["sent_s"], workloads[row["workload"]]) for row in recent]

    def scenarios():
        for _ in range(args.scenarios):
            yield trace, {
                worker: {shape: value * (1 + rng.choice((-1, 0, 1)) * learner.spread((worker, shape)))
                         for shape, value in costs.items()} for worker, costs in estimates.items()
            }

    scores = score_probes(estimates, candidates, scenarios(), args.probe_slot, update=learner.propose)
    return max(scores, key=lambda cell: scores[cell][policy]), [
        {"cell": cell, **values} for cell, values in scores.items()
    ]


def evaluation_trace(args, workloads, repeat, epoch):
    prefix = f"{args.seed}:traffic:{repeat}:{epoch}"
    times = arrivals(args.n, args.rate, args.pattern, args.cv, random.Random(prefix + ":arrivals"))
    scale = (args.n - 1) / (args.rate * (times[-1] - times[0]))
    rng = random.Random(prefix + ":workloads")
    names = tuple(workloads)
    if args.balanced_mix:
        mix = list(names) * (args.n // len(names)) + rng.sample(names, args.n % len(names))
        rng.shuffle(mix)
    else:
        mix = [rng.choice(names) for _ in times]
    trace = []
    for index, (when, workload) in enumerate(zip(times, mix)):
        body = grid_body(*workloads[workload], f"{prefix}:{index}")
        trace.append((index, (when - times[0]) * scale, workload, body))
    return trace


def profile_for(endpoints, workloads, estimates):
    return {worker: {"url": url, "service_s": {label: estimates[worker][shape]
                                               for label, shape in workloads.items()}}
            for worker, url in endpoints.items()}


def run_policy(args, endpoints, workloads, prior, missing, repeat, policy, traces, expected_tokens, manifest, persist):
    estimates = prior
    learner = BatchLearner(prior, args.window)
    rows = []
    for epoch, trace in enumerate(traces):
        stem = f"r{repeat:02d}-{policy}-e{epoch:02d}"
        out = args.out_dir / f"{stem}.json"
        profile = profile_for(endpoints, workloads, estimates)
        write_json(args.out_dir / f"{stem}.profile.json", profile)
        print(f"Repeat {repeat + 1}: {policy}, epoch {epoch + 1}/{args.epochs}", flush=True)
        live = argparse.Namespace(**{**vars(args), "out": out, "mix": None,
                                    "audit_routing": True, "match_trace_rate": True})
        dispatch = policy if policy in ROUTING_BASELINES else "ect"
        summary, states = replay(live, trace, profile, dispatch)
        audit = out.with_suffix(".routing.json")
        write_json(audit, states)
        row = dict(summary, repeat=repeat, epoch=epoch, policy=policy, trace_file=out.name,
                   routing_audit_file=audit.name, probe=None, spent_device_s=0.0, reserved_device_s=0.0)
        rows.append(row)
        manifest["epochs"].append(row)
        persist()
        if not summary["router_drained"]:
            raise RuntimeError(f"{stem} did not drain")
        records = json.loads(out.read_bytes())["requests"]
        observations = observed_batch(records, workloads, endpoints)
        tokens = [(item["prompt_tokens"], item["output_tokens"]) for item in records]
        if expected_tokens.setdefault(epoch, tokens) != tokens:
            raise RuntimeError(f"inconsistent token counts across policies in epoch {epoch}")
        row.update(mean_turnaround_s=mean(item["turnaround_s"] for item in records),
                   assignments=dict(Counter(item["endpoint"] for item in records)))
        persist()
        if epoch == args.epochs - 1 or policy not in (*ACTIVE, "passive"):
            continue
        estimates = learner.publish(observations)
        if policy not in ACTIVE:
            continue

        rng = random.Random(f"{args.seed}:selection:{repeat}:{epoch}")
        cell, scores = choose_probe(args, policy, records, workloads, estimates, learner, missing, rng)
        row["probe_selection"] = {"scores": scores, "candidate": cell}
        persist()
        if cell is None:
            continue
        worker, shape = cell
        seed = f"{args.seed}:probe:{repeat}:{epoch}"
        row["reserved_device_s"] = args.probe_slot
        persist()
        measurement = measure(endpoints[worker], grid_body(*shape, seed))
        spent = measurement["e2e_s"]
        accepted = bool(valid_result(measurement, shape[1]) and spent <= args.probe_slot)
        row.update(probe={"cell": cell, "prompt_seed": seed, "accepted": accepted,
                          "measurement": measurement}, spent_device_s=spent)
        persist()
        if not accepted:
            raise RuntimeError(f"{stem} probe failed its token contract or exceeded its device-time slot")
        estimates = learner.publish([(cell, spent)])
    return rows


def run(args, endpoints):
    args.out_dir.mkdir(parents=True, exist_ok=False)
    shapes = list(product(args.inputs, args.outputs))
    workloads = {f"{x}x{y}": (x, y) for x, y in shapes}
    missing = args.inputs[1]
    manifest = {"settings": {**vars(args), "out_dir": str(args.out_dir)}, "endpoints": endpoints,
                "status": "running", "epochs": [], "comparisons": [], "offline_device_s": 0.0,
                "planned_routed_requests": args.n * args.epochs * args.repeats * len(args.policies),
                "probe_budget_per_active_policy_device_s": (args.epochs - 1) * args.repeats * args.probe_slot}

    def persist():
        write_json(args.out_dir / "summary.json", manifest)

    persist()
    try:
        manifest["health"] = health_checks(endpoints)
        persist()
        if not all(row["ok"] for row in manifest["health"].values()):
            raise RuntimeError("at least one backend failed the /health check")
        with (args.out_dir / "calibration.jsonl").open("x", encoding="utf-8") as out:
            def journal(row):
                out.write(json.dumps(row) + "\n")
                out.flush()
                manifest["offline_device_s"] += row["e2e_s"]

            prior = fit_prior(args, endpoints, shapes, missing, journal)
        write_json(args.out_dir / "prior.json", profile_for(endpoints, workloads, prior))

        for repeat in range(args.repeats):
            traces = [evaluation_trace(args, workloads, repeat, epoch) for epoch in range(args.epochs)]
            order = list(args.policies)
            random.Random(f"{args.seed}:order:{repeat}").shuffle(order)
            policies = {}
            expected_tokens = {}
            for policy in order:
                policies[policy] = run_policy(args, endpoints, workloads, prior, missing, repeat,
                                              policy, traces, expected_tokens, manifest, persist)
            comparators = ("fixed-state", "passive", "prior", "uniform", "uncertainty", *ROUTING_BASELINES)
            for left, right in (("prior", "prior-control"), *(("queue-rollout", p) for p in comparators)):
                if left in policies and right in policies:
                    for epoch, (a, b) in enumerate(zip(policies[left], policies[right])):
                        paired = paired_comparison(args.out_dir, a, b)
                        paired.update(epoch=epoch, first_minus_second_mean_turnaround_s=(
                            a["mean_turnaround_s"] - b["mean_turnaround_s"]
                        ))
                        manifest["comparisons"].append(paired)
            persist()
    except BaseException as exc:
        manifest.update(status="aborted", error=str(exc) or type(exc).__name__)
        persist()
        raise
    manifest["status"] = "complete"
    persist()
    print(f"Finished {len(manifest['epochs'])} epochs. Results: {args.out_dir / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="only send GET /health to existing backends")
    live = commands.add_parser("run", help="send calibration and matched experiment requests")
    for command in (check, live):
        command.add_argument("--endpoint", action="append", required=True, metavar="NAME=http://IP:PORT")
    live.add_argument("--out-dir", type=Path, required=True)
    live.add_argument("--rate", type=float, required=True)
    live.add_argument("--deadline", type=float, required=True)
    live.add_argument("--n", type=int, default=12, help="number of requests per update epoch")
    live.add_argument("--epochs", type=int, default=2)
    live.add_argument("--repeats", type=int, default=1)
    live.add_argument("--anchor-reps", type=int, default=1)
    live.add_argument("--prior-model", choices=("linear", "log-linear"), default="linear")
    live.add_argument("--inputs", nargs=3, type=int, default=[128, 512, 1024])
    live.add_argument("--outputs", nargs="+", type=int, default=[24, 128])
    live.add_argument("--balanced-mix", action="store_true", help="cover every shape in each epoch")
    live.add_argument("--pattern", choices=("poisson", "bursty"), default="bursty")
    live.add_argument("--cv", type=float, default=3.0)
    live.add_argument("--window", type=int, default=8, help="recent observations retained per worker and shape")
    live.add_argument("--horizon", type=int, default=24)
    live.add_argument("--scenarios", type=int, default=48)
    live.add_argument("--probe-slot", type=float, default=25.0, help="device-time limit for each scheduled probe")
    live.add_argument("--policies", nargs="+", choices=POLICIES, default=list(DEFAULT_POLICIES))
    live.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        endpoints = endpoints_from(args.endpoint)
    except ValueError as exc:
        parser.error(str(exc))
    if args.command == "check":
        result = health_checks(endpoints)
        print(json.dumps(result, indent=2))
        return 0 if all(row["ok"] for row in result.values()) else 1
    if (len(endpoints) < 2 or args.n < 2 or args.epochs < 2 or args.horizon < 2
            or min(args.repeats, args.anchor_reps, args.window, args.scenarios, *args.inputs, *args.outputs) < 1
            or any(not math.isfinite(x) or x <= 0 for x in (args.rate, args.deadline, args.cv, args.probe_slot))
            or any(len(set(items)) != len(items) for items in (args.inputs, args.outputs, args.policies))):
        parser.error("use at least two endpoints, requests, and epochs, with positive settings and unique shapes/policies")
    if args.balanced_mix and args.n < len(args.inputs) * len(args.outputs):
        parser.error("--balanced-mix requires at least one request per input/output shape in each epoch")
    args.inputs.sort()
    args.outputs.sort()
    try:
        run(args, endpoints)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Experiment failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
