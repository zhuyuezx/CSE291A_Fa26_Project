"""Freeze the original 400-request trace or replay a matched CPU trace."""

import argparse
from collections import Counter
import hashlib
from math import ceil
from pathlib import Path
import random
from statistics import median

import numpy as np
import requests

from cpu_routing_comparison import run_policy
from dispatch_screen import load_measurements
from fit_queue_prior import demands_for, read_pool, train_lengths
from online_experiment import endpoints_from, health_checks, write_json
from pilot import arrivals, measure
from queue_aware_prior import GENERATION, QueueAwareRouter, RouteContext, TELEMETRY, read, recover_features, verify_templates
from router import Router
from shared_cpu_prior import calibration, quick_calibration
from workload_baselines import load_workloads, select


WORKERS = ("C1", "C2", "C3")
BASELINES = ("ect", "fifo", "round-robin", "goodserve-dispatch",
             "goodserve-request-weakest", "lodestar-ttft", "freshness-risk", "quartz-ttft")
RATE, COUNT, SEED = .18, 400, 2411
DEADLINE, TIMEOUT, MAX_INFLIGHT = 25., 900., 64
MODEL_NAME = "Qwen3.5-2B-Q4_K_M.gguf"
MODEL_BUILD = "b1-44c20b1"


def deployment_check(endpoints, expected=WORKERS):
    if tuple(endpoints) != tuple(expected) or not all(x["ok"] for x in health_checks(endpoints).values()):
        raise RuntimeError("Expected CPU workers must be healthy before replay")
    deployment = {}
    for worker, endpoint in endpoints.items():
        response = requests.get(endpoint.rstrip("/") + "/props", timeout=10)
        response.raise_for_status()
        props = response.json()
        model = props["model_path"].rsplit("/", 1)[-1]
        build = props["build_info"]
        context = props["default_generation_settings"]["n_ctx"]
        if (model, build) != (MODEL_NAME, MODEL_BUILD) or context < 4096:
            raise RuntimeError(f"{worker} does not match the frozen model, build, or context requirement")
        deployment[worker] = {"model": model, "build": build, "context": context}
    return deployment, verify_templates(endpoints)


def preflight(endpoints, out):
    deployment, templates = deployment_check(endpoints)
    prompt = [{"role": "user", "content": "Reply with exactly one word: yes"}]
    body = {"messages": prompt, "max_tokens": 16, "stream": True,
            "stream_options": {"include_usage": True}, "cache_prompt": False, **GENERATION}
    probe = {}
    for worker, endpoint in endpoints.items():
        result = measure(endpoint, body, read_timeout=30)
        answer = result.get("response_text", "").strip().casefold().rstrip(".!?").strip()
        if not result["ok"] or answer != "yes":
            raise RuntimeError(f"{worker} failed the preflight visible-answer check")
        probe[worker] = {"output_tokens": result["output_tokens"], "ttft_s": result["ttft_s"]}
    write_json(out, {"generation": GENERATION, "templates_sha256": templates, "deployment": deployment,
                     "visible_answer_probe": probe})
def verify_training_generation(measurements, data):
    plan = read(measurements / "train-plan.json")
    fingerprints = plan.get("templates_sha256", {})
    digest = hashlib.sha256((data / "pool.jsonl").read_bytes()).hexdigest()
    if plan.get("split") != "train" or plan.get("dataset_sha256") != digest:
        raise ValueError("Training measurements must match the supplied training split")
    if (plan.get("generation") != GENERATION or set(fingerprints) != set(WORKERS)
            or len(set(fingerprints.values())) != 1):
        raise ValueError("Use development measurements collected with the declared generation settings")
    return fingerprints


def freeze(data, earlier, path):
    pool, weights, digest = load_workloads(data, "rag-enterprise")
    excluded = set()
    for source in earlier:
        rows = read(source)
        if isinstance(rows, dict):
            rows = rows["requests"]
        excluded.update(r["id"] for r in rows)
    available = [r for r in pool if r["split"] == "test" and r["id"] not in excluded
                 and r["messages"] and isinstance(r["prompt_tokens"], int)
                 and r["prompt_tokens"] + r["max_tokens"] <= 3980]
    selected, _ = select(available, weights, COUNT, SEED, True)
    times = arrivals(COUNT, RATE, "bursty", 2., random.Random(f"{SEED}:bursts"))
    scale = (COUNT - 1) / (RATE * (times[-1] - times[0]))
    plan = {"rate": RATE, "seed": SEED, "pattern": "bursty", "dataset_sha256": digest,
            "excluded_prior_request_ids": len(excluded),
            "requests": [{"request_id": i, "arrival_s": (t - times[0]) * scale, "id": x["id"],
                          "prompt_tokens": x["prompt_tokens"], "max_tokens": x["max_tokens"],
                          "class": x["cls"]} for i, (t, x) in enumerate(zip(times, selected))]}
    if path.exists() and read(path) != plan:
        raise ValueError("The requested trace differs from the frozen plan")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, plan)
    print(f"Frozen {COUNT} requests after excluding {len(excluded)} previously selected IDs")


def network_input(features, hardware):
    return (*features[1:], hardware["prefill_tps"], hardware["decode_tps"])


class SharedMLP:
    def __init__(self, model):
        self.mean, self.scale = (np.array(model[k]) for k in ("mean", "scale"))
        self.layers = [(np.array(w), np.array(b)) for w, b in model["layers"]]
        self.target_center = model["target_center"]

    def score(self, matrix):
        signal = (np.asarray(matrix) - self.mean) / self.scale
        for weights, bias in self.layers[:-1]:
            signal = np.maximum(0., signal @ weights + bias)
        weights, bias = self.layers[-1]
        return np.maximum(.001, (signal @ weights + bias).ravel() + self.target_center)


class TreeCollection:
    def __init__(self, model):
        self.trees = model["trees"]
        self.center = model["center"]

    def score(self, features):
        x = np.asarray(features, dtype=np.float32).tolist()
        value = self.center
        for tree in self.trees:
            node = tree["0"]
            while len(node) > 1:
                feature, threshold, yes, no = node
                node = tree[yes if x[feature] < threshold else no]
            value += node[0]
        return max(.001, value)


def export_tree(node, result):
    key = str(node["nodeid"])
    if "leaf" in node:
        result[key] = [node["leaf"]]
        return result
    feature = int(node["split"].removeprefix("f"))
    result[key] = [feature, float(np.float32(node["split_condition"])), str(node["yes"]), str(node["no"])]
    for child in node["children"]:
        export_tree(child, result)
    return result


def quantile(values):
    ranked = sorted(values)
    return max(0., ranked[min(len(ranked), ceil((len(ranked) + 1) * .95)) - 1])


def train(measurements, data, out):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor
    import json

    templates = verify_training_generation(measurements, data)
    matched, folds, hardware = load_measurements(measurements)
    metadata = read_pool(data, "train")
    observed = read(measurements / "observations.json")
    calibration = folds[-1]
    fitting_ids = matched.keys() - calibration
    if not fitting_ids or not calibration or set(observed) != set(WORKERS) or any(
            len(observed[w]) != len(matched) or {r["workload"] for r in observed[w]} != matched.keys()
            for w in WORKERS):
        raise ValueError("Learned baselines need complete, matched training and calibration waves")
    lengths = {key: median(r["output_tokens"] for r in matched[key].values()) for key in sorted(matched)}
    prior_model = train_lengths("class-median", lengths, metadata)
    learned_output = train_lengths("class-median", {k: lengths[k] for k in sorted(fitting_ids)}, metadata)
    demands = demands_for(matched, metadata, learned_output)
    fit_rows, y_ttft = [], []
    trees = {}
    for worker in WORKERS:
        features = [(r["workload"], recover_features(r, demands, hardware[worker]), r["latency_s"])
                    for r in observed[worker]]
        training = [(key, x, y) for key, x, y in features if key not in calibration]
        x, y = np.asarray([r[1] for r in training]), np.asarray([r[2] for r in training])
        fit_rows.extend(network_input(row, hardware[worker]) for row in x)
        y_ttft.extend(matched[key][worker]["ttft_s"] for key, _, _ in training)
        center = float(np.mean(y))
        estimator = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=.03, n_jobs=1,
                                 base_score=0., tree_method="hist", random_state=SEED).fit(x, y - center)
        exported = {"trees": [export_tree(json.loads(t), {}) for t in estimator.get_booster().get_dump(dump_format="json")],
                    "center": center}
        scorer = TreeCollection(exported)
        if not np.allclose(np.maximum(.001, estimator.predict(x) + center),
                           [scorer.score(row) for row in x], atol=1e-3):
            raise RuntimeError("Exported freshness predictor does not match training")
        residuals = [(metadata[key]["cls"], y - scorer.score(x)) for key, x, y in features if key in calibration]
        offsets = {kind: quantile(group) for kind in sorted({k for k, _ in residuals})
                   if len(group := [v for k, v in residuals if k == kind]) >= 19}
        trees[worker] = {**exported, "offsets": offsets, "pooled": quantile([v for _, v in residuals])}
    scale = StandardScaler().fit(fit_rows)
    centered = float(np.mean(y_ttft))
    network = MLPRegressor(hidden_layer_sizes=(128, 128, 128), random_state=SEED, max_iter=140,
                           early_stopping=False, batch_size=64).fit(scale.transform(fit_rows), np.asarray(y_ttft) - centered)
    model = {"mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(), "target_center": centered,
             "layers": [[w.tolist(), b.tolist()] for w, b in zip(network.coefs_, network.intercepts_)]}
    if not np.allclose(SharedMLP(model).score(fit_rows),
                       np.maximum(.001, network.predict(scale.transform(fit_rows)) + centered)):
        raise RuntimeError("Exported TTFT network does not match training")
    write_json(out, {"hardware": hardware, "generation": GENERATION, "templates_sha256": templates,
                     "output_model": prior_model, "learned_output_model": learned_output, "ttft": model, "risk": trees,
                     "training_ids": sorted(fitting_ids), "calibration_ids": sorted(calibration)})


class GoodServeDispatch(Router):
    def __init__(self, profile, hardware, variant="decode"):
        super().__init__(profile, "ect")
        self.hardware = hardware
        self.variant = variant

    def choose(self, workload, now, service):
        fallback, predictions, _ = super().choose(workload, now, service)
        eligible = [w for w in service if predictions[w] <= DEADLINE]
        if not eligible:
            selected = fallback
        elif self.variant == "request-weakest":
            selected = max(eligible, key=lambda w: (service[w], -predictions[w]))
        else:
            selected = min(eligible, key=lambda w: (self.hardware[w]["decode_tps"], predictions[w]))
        return selected, predictions, None


class LearnedBaseline(QueueAwareRouter):
    def __init__(self, profile, policy, demands, hardware, metadata, model):
        super().__init__(profile, policy, demands, hardware)
        self.metadata = metadata
        if policy == "lodestar-ttft":
            self.ttft = SharedMLP(model["ttft"])
        elif policy == "quartz-ttft":
            self.prefill_quantile = model["quartz_prefill_quantile"]
        else:
            self.models = {w: TreeCollection(p) for w, p in model["risk"].items()}
            self.offsets = {w: p["offsets"] for w, p in model["risk"].items()}
            self.pooled = {w: p["pooled"] for w, p in model["risk"].items()}

    def choose(self, workload, now, service):
        features = {w: self.features(w, workload, now)[0] for w in service}
        if self.policy == "lodestar-ttft":
            prediction = self.ttft.score([network_input(x, self.hardware[w]) for w, x in features.items()])
            scores = {w: float(s) for w, s in zip(features, prediction)}
            worker = min(scores, key=scores.get)
        elif self.policy == "quartz-ttft":
            kind = self.metadata[workload]["cls"]
            scores = {}
            for worker, x in features.items():
                # A single-slot CPU worker must finish queued decode work
                # before the new request can produce its first token.
                backlog = x[3] + x[4] + x[5] + x[6]
                quantile = self.prefill_quantile[worker]
                prefill = x[1] + quantile["offsets"].get(kind, quantile["pooled"])
                scores[worker] = max(0., backlog) + max(.001, prefill)
            worker = min(scores, key=scores.get)
        else:
            point = {w: self.models[w].score(x) for w, x in features.items()}
            kind = self.metadata[workload]["cls"]
            scores = {w: value + self.offsets[w].get(kind, self.pooled[w]) for w, value in point.items()}
            safe = [w for w in scores if scores[w] <= DEADLINE]
            worker = min(safe, key=point.get) if safe else min(scores, key=scores.get)
        return worker, scores, RouteContext(features[worker], now, 0)


def benchmark(args, candidate_build=None):
    endpoints = endpoints_from(args.endpoint)
    join_at, leave_at = getattr(args, "join_at", None), getattr(args, "leave_at", None)
    leaving_worker = getattr(args, "leaving_worker", None)
    joining_anchor = getattr(args, "joining_anchor", None)
    joining_anchor_mode = getattr(args, "joining_anchor_mode", "grid")
    if join_at is not None and leave_at is not None:
        raise ValueError("Run device joins and leaves in separate replays")
    if join_at is not None:
        if not 100 <= join_at < 1000 or joining_anchor is None:
            raise ValueError("A C4 join needs a valid index and hardware anchor")
        expected = (*WORKERS, "C4")
    else:
        expected = WORKERS
        if joining_anchor is not None:
            raise ValueError("A joining anchor requires a C4 join")
    if leave_at is not None and (not 100 <= leave_at < 1000
                                 or leaving_worker not in WORKERS):
        raise ValueError("A leave needs a valid index and one of C1/C2/C3")
    if join_at is not None and set(args.policies) & {"freshness-risk", "quartz-ttft"}:
        raise ValueError("These per-worker learned adaptations have no C4 model; use FIFO/RR/ECT/GoodServe for joins")
    deployment, templates = deployment_check(endpoints, expected)
    plan, model = read(args.plan), read(args.models)
    learned_templates = model.get("templates_sha256")
    if (model.get("generation") != GENERATION
            or learned_templates != {w: templates[w] for w in WORKERS}
            or len(set(templates.values())) != 1):
        raise ValueError("Baseline fitting and replay must use the same generation settings")
    data = args.data / "pool.jsonl"
    if hashlib.sha256(data.read_bytes()).hexdigest() != plan["dataset_sha256"]:
        raise ValueError("Evaluation data does not match the frozen plan")
    pool = read_pool(args.data, "test")
    keys = [r["id"] for r in plan["requests"]]
    expected_count = plan.get("count", COUNT)
    if (len(keys) != expected_count or len(set(keys)) != expected_count
            or set(keys) & (set(model["training_ids"]) | set(model["calibration_ids"]))):
        raise ValueError(f"The test plan requires {expected_count} unique held-out requests")
    metadata = {key: pool[key] for key in keys}
    demands = demands_for(keys, metadata, model["output_model"])
    learned_demands = demands_for(keys, metadata, model["learned_output_model"])
    hw = dict(model["hardware"])
    if join_at is not None:
        hw["C4"] = (quick_calibration(joining_anchor, "C4")
                    if joining_anchor_mode == "quick" else
                    calibration([joining_anchor])["C4"])
    profile = {w: {"url": url, "service_s": {
        key: demand.inputs / hw[w]["prefill_tps"] + demand.output / hw[w]["decode_tps"] + hw[w]["health_rtt_s"]
        for key, demand in demands.items()}} for w, url in endpoints.items()}
    trace = []
    for index, row in enumerate(plan["requests"]):
        key = row["id"]
        item = metadata[key]
        if (row["request_id"], row["prompt_tokens"], row["max_tokens"], row["class"]) != (
                index, item["prompt_tokens"], item["max_tokens"], item["cls"]):
            raise ValueError("The frozen request differs from the dataset")
        trace.append((index, row["arrival_s"], key, {
            "messages": item["messages"], "max_tokens": row["max_tokens"], "stream": True,
            "stream_options": {"include_usage": True}, "cache_prompt": False,
            **GENERATION, **TELEMETRY}))
    args.rate, args.pattern, args.seed = (plan[k] for k in ("rate", "pattern", "seed"))
    args.deadline, args.join_at, args.leave_at = DEADLINE, join_at, leave_at
    args.timeout = getattr(args, "timeout", TIMEOUT)
    args.max_inflight = getattr(args, "max_inflight", MAX_INFLIGHT)
    if args.timeout <= 0 or args.max_inflight <= 0:
        raise ValueError("Timeout and maximum in-flight requests must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "experiment.json"
    specification = {"plan": plan, "models_sha256": hashlib.sha256(args.models.read_bytes()).hexdigest(),
                     "endpoints": endpoints, "deadline": DEADLINE, "timeout": args.timeout,
                     "max_inflight": args.max_inflight, "generation": GENERATION, "templates_sha256": templates,
                     "deployment": deployment, "join_at": join_at, "leave_at": leave_at,
                     "leaving_worker": leaving_worker,
                     "joining_anchor_sha256": (hashlib.sha256(joining_anchor.read_bytes()).hexdigest()
                                               if joining_anchor is not None else None),
                     "hardware": hw}
    if join_at is not None:
        specification["joining_anchor_mode"] = joining_anchor_mode
    candidate_profile = None
    if candidate_build is not None:
        specification["candidate_models_sha256"] = hashlib.sha256(args.candidate_models.read_bytes()).hexdigest()
        previous = read(args.reference_manifest)
        if any(specification[key] != value for key, value in previous.items()):
            raise ValueError("Candidate conditions differ from the baseline protocol")
        candidate_profile = candidate_build(profile, metadata,
                                            {**model, "hardware": hw},
                                            read(args.candidate_models))
    if manifest.exists() and read(manifest) != specification:
        raise ValueError("Refusing to mix different physical evaluation conditions")
    write_json(manifest, specification)
    for policy in args.policies:
        def factory(checkpoints):
            if candidate_profile is not None:
                router, learner = candidate_profile(policy, checkpoints)
            elif policy in ("goodserve-dispatch", "goodserve-request-weakest"):
                variant = "request-weakest" if policy.endswith("request-weakest") else "decode"
                router, learner = GoodServeDispatch(profile, hw, variant), None
            elif policy in ("lodestar-ttft", "freshness-risk", "quartz-ttft"):
                router, learner = LearnedBaseline(profile, policy, learned_demands, hw, metadata, model), None
            else:
                router, learner = Router(profile, policy), None
            if join_at is not None:
                router.schedule_worker_join("C4", join_at)
            elif leave_at is not None:
                router.schedule_worker_leave(leaving_worker, leave_at)
            return router, learner

        result = run_policy(args.out, args, policy, trace, profile, hw, {}, {}, {}, factory)
        print(policy, result["overall"]["successful"], "successful, p95 turnaround",
              result["overall"]["turnaround_s"]["p95"], flush=True)
    required = tuple(args.policies)
    available = {p: read(args.out / p / "result.json") for p in required
                 if (args.out / p / "result.json").exists()}
    write_json(args.out / "summary.json", {"complete": len(available) == len(required), "results": available})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("freeze")
    plan.add_argument("--data", type=Path, required=True)
    plan.add_argument("--earlier", type=Path, action="append", required=True)
    plan.add_argument("--out", type=Path, required=True)
    fitting = commands.add_parser("fit")
    fitting.add_argument("--data", type=Path, required=True)
    fitting.add_argument("--measurements", type=Path, required=True)
    fitting.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("preflight")
    check.add_argument("--endpoint", action="append", required=True)
    check.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("run")
    several = ("data", "plan", "models", "out")
    for field in several:
        run.add_argument(f"--{field}", type=Path, required=True)
    run.add_argument("--endpoint", action="append", required=True)
    run.add_argument("--policies", nargs="+", choices=BASELINES, default=BASELINES)
    run.add_argument("--timeout", type=float, default=TIMEOUT)
    run.add_argument("--max-inflight", type=int, default=MAX_INFLIGHT)
    run.add_argument("--join-at", type=int)
    run.add_argument("--joining-anchor", type=Path)
    run.add_argument("--joining-anchor-mode", choices=("grid", "quick"), default="grid")
    run.add_argument("--leave-at", type=int)
    run.add_argument("--leaving-worker", choices=WORKERS)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.data, args.earlier, args.out)
    elif args.command == "fit":
        train(args.measurements, args.data, args.out)
    elif args.command == "preflight":
        preflight(endpoints_from(args.endpoint), args.out)
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
