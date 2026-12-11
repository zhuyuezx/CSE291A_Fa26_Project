"""Router core and HTTP proxy.

The router keeps one queue per device. A request is forwarded to its device only when it reaches
the head of that queue (start() blocks until then), so every device serves one request at a time
and a waiting request can still be reordered. Subclasses override estimate_service() and choose().
"""

from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
import json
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
    progress: tuple[int, int, int] = (0, 0, 0)


class Router:
    """Built-in policies: ect, fifo, round-robin, least-outstanding.

    Devices may join or leave at given request indices (one event per device, any number of
    devices); at least one device stays schedulable at every point.
    """
    track_outcomes = False
    track_progress = False

    def __init__(self, endpoints, policy, audit=None):
        self.endpoints = endpoints
        self.policy = policy
        self.queues = {name: deque() for name in endpoints}
        self.pending = deque()
        self.changed = Condition()
        self.turn = 0
        self.audit = audit
        self.events = []        # {"kind": "join" | "leave", "worker", "index", "on": index when applied}

    def schedule_worker_join(self, worker, index):
        """The worker gets no request with id < index and joins with the first request at or after it."""
        self._schedule("join", worker, index)

    def schedule_worker_leave(self, worker, index):
        """Stop new assignments from an index on; already admitted jobs drain."""
        self._schedule("leave", worker, index)

    def _schedule(self, kind, worker, index):
        if (worker not in self.endpoints or index < 0 or any(e["worker"] == worker for e in self.events)
                or len(self.endpoints) - len(self.events) < 2):
            raise ValueError(f"Invalid scheduled worker {kind}")
        self.events.append({"kind": kind, "worker": worker, "index": index, "on": None})

    def _first_applied(self, kind):
        applied = [e["on"] for e in self.events if e["kind"] == kind and e["on"] is not None]
        return min(applied) if applied else None

    @property
    def joined_on(self):
        return self._first_applied("join")

    @property
    def left_on(self):
        return self._first_applied("leave")

    def reserve(self, workload, request_id=None):
        with self.changed:
            available = self.eligible(request_id)
            admission_wait_s = 0.0
            if self.policy == "fifo":
                ticket = object()
                self.pending.append(ticket)
                start_wait = time.perf_counter()
                self.changed.wait_for(lambda: self.pending[0] is ticket
                                      and any(not self.queues[name] for name in self.eligible(request_id)))
                admission_wait_s = time.perf_counter() - start_wait
                self.pending.popleft()
                self.changed.notify_all()
                available = self.eligible(request_id)

            now = time.monotonic()
            service = self.estimate_service(workload, available)
            name, scores, context = self.choose(workload, now, service)
            if self.audit is not None:
                self.audit.append({
                    "request_id": request_id, "workload": workload, "endpoint": name,
                    "scores_s": scores,
                    **({"model_scores": context.state["model_scores"]}
                       if context is not None and isinstance(getattr(context, "state", None), dict)
                       and "model_scores" in context.state else {}),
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
            self.enqueued(name, job)
            return name, job, scores[name]

    def enqueued(self, name, job):
        pass

    def estimate_service(self, workload, available):
        return {name: self.endpoints[name]["service_s"][workload]
                for name in available}

    def eligible(self, request_id):
        """Devices request `request_id` may use. A leave, once applied, holds for every later call;
        a join admits requests with id at or after its index (a late-arriving older request still
        cannot use the new device)."""
        rid = None if request_id is None else int(request_id)
        absent = set()
        for e in self.events:
            if e["kind"] == "leave":
                if e["on"] is not None or (rid is not None and rid >= e["index"]):
                    if e["on"] is None:
                        e["on"] = e["index"]
                        self.changed.notify_all()
                    absent.add(e["worker"])
            elif rid is not None:
                if rid < e["index"]:
                    absent.add(e["worker"])
                elif e["on"] is None:
                    e["on"] = rid
                    self.changed.notify_all()
            elif e["on"] is None:
                absent.add(e["worker"])
        return tuple(name for name in self.endpoints if name not in absent)

    def choose(self, workload, now, service):
        scores = {}
        for name in service:
            queue = self.queues[name]
            queued = sum(job.service_s for job in queue)
            if queue and queue[0].started is not None:
                queued -= min(queue[0].service_s, now - queue[0].started)
            scores[name] = queued + service[name]
        if self.policy == "ect":
            name = min(scores, key=scores.get)
        elif self.policy == "fifo":
            name = next(name for name in service if not self.queues[name])
        elif self.policy == "least-outstanding":
            name = min(service, key=lambda n: len(self.queues[n]))
        elif self.policy == "round-robin":
            names = tuple(service)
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
            self.finished(name, job, completed_at)
            self.changed.notify_all()

    def finished(self, name, job, completed_at):
        if completed_at is not None:
            self.observe(name, job, completed_at)

    def observe(self, name, job, completed_at):
        pass

    def stream_progress(self, job, event):
        processed, total, decoded = job.progress
        prompt = event.get("prompt_progress") or {}
        timings = event.get("timings") or {}
        job.progress = (max(processed, prompt.get("processed", 0)),
                        max(total, prompt.get("total", 0)),
                        max(decoded, timings.get("predicted_n", 0)))


class Handler(BaseHTTPRequestHandler):
    """Proxies one streamed chat request: reserve a device, wait for the queue head, stream, finish."""
    def route_headers(self, status, content_type, endpoint, queued, estimate,
                      decision_s, upstream_bytes=None, version=None,
                      dispatch_s=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Endpoint", endpoint)
        self.send_header("X-Queue-Seconds", str(queued))
        self.send_header("X-Estimated-Completion-Seconds", str(estimate))
        self.send_header("X-Router-Decision-Seconds", str(decision_s))
        if dispatch_s is not None:
            self.send_header("X-Router-Dispatch-Seconds", str(dispatch_s))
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
            dispatch_s = time.perf_counter() - decision_start
            decision_s = max(0.0, dispatch_s - job.admission_wait_s)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self.send_error(400, str(exc))
            return

        queued = router.start(endpoint, job) - arrived
        sent_headers = False
        completed_at = None
        finished_chat = False
        try:
            url = router.endpoints[endpoint]["url"].rstrip("/") + self.path
            # Long CPU generations still emit streaming tokens. Keep the
            # upstream read budget aligned with the collection preflight so a
            # temporarily slow first token does not censor a valid request.
            with requests.post(url, json=body, stream=True, timeout=(5, 900)) as upstream:
                upstream.raise_for_status()
                self.route_headers(200, "text/event-stream", endpoint, queued, estimate,
                                   decision_s, len(upstream.request.body),
                                   job.context.version if job.context is not None else None,
                                   dispatch_s)
                sent_headers = True
                for line in upstream.iter_lines(chunk_size=None):
                    self.wfile.write(line + b"\n")
                    self.wfile.flush()
                    needs_outcome = router.track_outcomes and completed_at is None
                    if ((router.track_progress or needs_outcome) and line.startswith(b"data:")
                            and any(field in line for field in (b'"timings"', b'"usage"', b'"finish_reason"',
                                                                b'"prompt_progress"'))):
                        try:
                            event = json.loads(line[5:])
                            if router.track_progress:
                                router.stream_progress(job, event)
                            if not needs_outcome:
                                continue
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
                self.route_headers(502, "text/plain", endpoint, queued, estimate,
                                   decision_s, dispatch_s=dispatch_s)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            router.finish(endpoint, completed_at)


@dataclass(frozen=True)
class RouteContext:
    features: tuple
    arrived_at: float
    version: int | None
    state: dict | None = None
