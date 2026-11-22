"""Single-slot request routing for a fixed-model llama.cpp fleet."""

import argparse
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Condition
import time

import requests


@dataclass(eq=False)
class Job:
    service_s: float
    workload: str
    started: float | None = None
    admission_wait_s: float = 0.0
    context: object = None


class Router:
    track_outcomes = False

    def __init__(self, endpoints, policy, audit=None):
        self.endpoints = endpoints
        self.policy = policy
        self.queues = {name: deque() for name in endpoints}
        self.pending = deque()
        self.changed = Condition()
        self.turn = 0
        self.audit = audit

    def reserve(self, workload, request_id=None):
        with self.changed:
            service = {name: endpoint["service_s"][workload]
                       for name, endpoint in self.endpoints.items()}
            admission_wait_s = 0.0
            if self.policy == "fifo":
                ticket = object()
                self.pending.append(ticket)
                start_wait = time.perf_counter()
                self.changed.wait_for(lambda: self.pending[0] is ticket and any(not q for q in self.queues.values()))
                admission_wait_s = time.perf_counter() - start_wait
                self.pending.popleft()
                self.changed.notify_all()

            now = time.monotonic()
            name, scores, context = self.choose(workload, now, service)
            if self.audit is not None:
                self.audit.append({
                    "request_id": request_id, "workload": workload, "endpoint": name,
                    "scores_s": scores,
                    **({"model_version": context.version} if context is not None else {}),
                    "queues": {
                        key: {"workloads": [job.workload for job in queue],
                              "elapsed_s": (now - queue[0].started
                                            if queue and queue[0].started is not None else None)}
                        for key, queue in self.queues.items()
                    },
                })
            job = Job(service[name], workload, admission_wait_s=admission_wait_s, context=context)
            self.queues[name].append(job)
            return name, job, scores[name]

    def choose(self, workload, now, service):
        scores = {}
        for name, queue in self.queues.items():
            queued = sum(job.service_s for job in queue)
            if queue and queue[0].started is not None:
                queued -= min(queue[0].service_s, now - queue[0].started)
            scores[name] = queued + service[name]
        if self.policy == "ect":
            name = min(scores, key=scores.get)
        elif self.policy == "fifo":
            name = next(name for name, queue in self.queues.items() if not queue)
        elif self.policy == "least-outstanding":
            name = min(self.queues, key=lambda n: len(self.queues[n]))
        elif self.policy == "round-robin":
            names = tuple(self.endpoints)
            name = names[self.turn % len(names)]
            self.turn += 1
        else:
            name = self.policy
        return name, scores, None

    def start(self, name, job):
        with self.changed:
            self.changed.wait_for(lambda: self.queues[name][0] is job)
            job.started = time.monotonic()
            return job.started

    def finish(self, name, completed_at=None):
        with self.changed:
            job = self.queues[name].popleft()
            if completed_at is not None:
                self.observe(name, job, completed_at)
            self.changed.notify_all()

    def observe(self, name, job, completed_at):
        pass


class Handler(BaseHTTPRequestHandler):
    def route_headers(self, status, content_type, endpoint, queued, estimate,
                      decision_s, upstream_bytes=None, version=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Endpoint", endpoint)
        self.send_header("X-Queue-Seconds", str(queued))
        self.send_header("X-Estimated-Completion-Seconds", str(estimate))
        self.send_header("X-Router-Decision-Seconds", str(decision_s))
        if version is not None:
            self.send_header("X-Router-Model-Version", str(version))
        if upstream_bytes is not None:
            self.send_header("X-Upstream-Request-Bytes", str(upstream_bytes))
        self.end_headers()

    def do_POST(self):
        if self.path not in ("/completion", "/v1/chat/completions"):
            self.send_error(404)
            return
        router = self.server.router
        arrived = time.monotonic()
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                raise ValueError("expected a JSON body of at most 64 KiB")
            body = json.loads(self.rfile.read(size))
            workload = body.pop("workload")
            if body.get("stream") is not True:
                raise ValueError("stream must be true")
            decision_start = time.perf_counter()
            endpoint, job, estimate = router.reserve(workload, self.headers.get("X-Pilot-Request-Id"))
            decision_s = max(0.0, time.perf_counter() - decision_start - job.admission_wait_s)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self.send_error(400, str(exc))
            return

        queued = router.start(endpoint, job) - arrived
        sent_headers = False
        completed_at = None
        finished_chat = False
        try:
            url = router.endpoints[endpoint]["url"].rstrip("/") + self.path
            with requests.post(url, json=body, stream=True, timeout=(5, 120)) as upstream:
                upstream.raise_for_status()
                self.route_headers(200, "text/event-stream", endpoint, queued, estimate,
                                   decision_s, len(upstream.request.body),
                                   job.context.version if job.context is not None else None)
                sent_headers = True
                for line in upstream.iter_lines(chunk_size=None):
                    self.wfile.write(line + b"\n")
                    self.wfile.flush()
                    if (router.track_outcomes and completed_at is None and line.startswith(b"data:")
                            and any(field in line for field in (b'"timings"', b'"usage"', b'"finish_reason"'))):
                        try:
                            event = json.loads(line[5:])
                            generated = (event.get("timings") or {}).get("predicted_n")
                            if self.path == "/completion":
                                finished = event.get("stop") is True and (
                                    not body.get("ignore_eos") or generated == body.get("n_predict")
                                )
                            else:
                                finished_chat |= any(choice.get("finish_reason") for choice in event.get("choices") or [])
                                finished = finished_chat
                                if generated is None:
                                    generated = (event.get("usage") or {}).get("completion_tokens")
                            if finished and isinstance(generated, int) and generated > 0:
                                completed_at = time.monotonic()
                        except (KeyError, TypeError, ValueError):
                            pass
        except requests.RequestException:
            if not sent_headers:
                self.route_headers(502, "text/plain", endpoint, queued, estimate, decision_s)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            router.finish(endpoint, completed_at)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--policy", default="ect")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8090, type=int)
    args = parser.parse_args()
    endpoints = json.loads(args.profile.read_text(encoding="utf-8"))
    if not endpoints or args.policy not in {*endpoints, "ect", "fifo", "least-outstanding", "round-robin"}:
        parser.error("expected a nonempty profile and a named endpoint or supported policy")
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.router = Router(endpoints, args.policy)
        print(f"{args.policy} router listening at {args.host}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
