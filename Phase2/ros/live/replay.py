"""Replay a plan through the router against live llama.cpp workers and record every request."""

import argparse
from collections import Counter
from http.server import ThreadingHTTPServer
from threading import Thread

from ros.analysis.runs import latency_metrics
from ros.common import read, write_json
from ros.live.client import load
from ros.routers.base import Handler, Router


class ReplayHandler(Handler):
    def log_message(self, format, *args):
        # Every request is already recorded in the replay output.
        pass


def replay(args, trace, profile, policy, router=None):
    audit = [] if args.audit_routing else None
    router = router if router is not None else Router(profile, policy, audit)
    router.audit = audit
    with ThreadingHTTPServer(("127.0.0.1", 0), ReplayHandler) as server:
        server.router = router
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            args.url = f"http://127.0.0.1:{server.server_port}"
            summary = load(args, trace)
            with router.changed:
                summary["router_drained"] = router.changed.wait_for(
                    lambda: not router.pending and all(not queue for queue in router.queues.values()), timeout=5
                )
                return summary, list(audit) if audit is not None else None
        finally:
            server.shutdown()
            thread.join()


WINDOW = 100      # requests per reporting window in result.json


def run_policy(root, args, policy, trace, profile, router_factory):
    """Run one policy once (resumable: skips a policy whose result.json exists); writes result.json."""
    policy_dir = root / policy
    policy_dir.mkdir(exist_ok=True)
    final = policy_dir / "result.json"
    if final.exists():
        return read(final)
    attempt = policy_dir / f"attempt-{len(list(policy_dir.glob('attempt-*'))) + 1:02}"
    attempt.mkdir()
    router = router_factory()
    replay_args = argparse.Namespace(n=len(trace), rate=args.rate, seed=args.seed,
                                     pattern=getattr(args, "pattern", "frozen-bursty"),
                                     deadline=args.deadline, mix=None, audit_routing=True,
                                     max_inflight=args.max_inflight,
                                     client_read_timeout=args.timeout, out=attempt / "requests.json",
                                     progress_path=attempt / "requests.progress.jsonl")
    summary, audit = replay(replay_args, trace, profile, policy, router)
    write_json(attempt / "routing.json", audit)
    rows = read(attempt / "requests.json")["requests"]
    if not summary["router_drained"] or [r["workload"] for r in rows] != [t[2] for t in trace]:
        raise RuntimeError(f"{policy} omitted a planned request or left work queued")
    if args.join_at is not None and router.joined_on is None:
        raise RuntimeError(f"{policy} never admitted the new worker")
    windows = [latency_metrics(rows[i:i + WINDOW], args.deadline) for i in range(0, len(rows), WINDOW)]
    leave_at = getattr(args, "leave_at", None)
    if leave_at is not None and router.left_on is None:
        raise RuntimeError(f"{policy} never removed the departing worker")
    result = {"policy": policy, "attempt": attempt.name, "planned_join_index": args.join_at,
              "triggered_join_index": getattr(router, "joined_on", None), "overall": latency_metrics(rows, args.deadline),
              "windows": windows, "decision_versions": dict(Counter(str(r.get("model_version")) for r in rows)),
              "routes": dict(Counter(r["endpoint"] for r in rows if "endpoint" in r))}
    if args.join_at is not None:
        suffix = rows[args.join_at:]
        result.update(after_join=latency_metrics(suffix, args.deadline),
                      first_100_after_join=latency_metrics(suffix[:WINDOW], args.deadline),
                      routes_after_join=dict(Counter(r["endpoint"] for r in suffix if "endpoint" in r)))
    if leave_at is not None:
        suffix = rows[leave_at:]
        if any(row.get("endpoint") == router.leaving_worker for row in suffix):
            raise RuntimeError(f"{policy} assigned a new request to the departed worker")
        result.update(planned_leave_index=leave_at,
                      triggered_leave_index=router.left_on,
                      departing_worker=router.leaving_worker,
                      after_leave=latency_metrics(suffix, args.deadline),
                      first_100_after_leave=latency_metrics(suffix[:WINDOW], args.deadline),
                      routes_after_leave=dict(Counter(r["endpoint"] for r in suffix if "endpoint" in r)))
    write_json(final, result)
    return result
