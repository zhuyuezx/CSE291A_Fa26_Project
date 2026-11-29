"""Exercise the real HTTP proxy and online checkpoints with local fake workers."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread

from cpu_routing_comparison import run_policy
from dispatch_tail_shape import TailShapeRouter
from online_tail_calibration import BatchCalibration
from queue_aware_prior import Demand


class FakeWorker(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers["Content-Length"])
        self.rfile.read(size)
        payload = (
            'data: {"choices":[{"delta":{"content":"yes"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            '"timings":{"prompt_n":10,"predicted_n":2,'
            '"prompt_ms":1,"predicted_ms":1}}\n\n'
            'data: [DONE]\n\n'
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_online_runner_routes_all_requests_and_publishes_checkpoint(tmp_path: Path):
    with ThreadingHTTPServer(("127.0.0.1", 0), FakeWorker) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            profile = {name: {"url": url,
                              "service_s": {f"r{i}": .002 for i in range(200)}}
                       for name in ("C1", "C2")}
            hardware = {name: {"prefill_tps": 10000.,
                               "decode_tps": 1000., "health_rtt_s": 0.}
                        for name in profile}
            metadata = {f"r{i}": {"cls": "math", "max_tokens": 8}
                        for i in range(200)}
            demands = {key: Demand(10, 8, 2.) for key in metadata}
            model = {"weights": [1., 1.] + [0.] * 10, "target_s": 25.}
            body = {"messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 8, "stream": True}
            trace = [(i, i * .02, f"r{i}", body) for i in range(200)]
            args = argparse.Namespace(rate=50., seed=1, pattern="steady",
                                      deadline=25., timeout=5., max_inflight=16,
                                      join_at=None, leave_at=None)

            def factory(checkpoints):
                learner = BatchCalibration(tuple(profile), hardware,
                                           metadata, demands, 200, checkpoints)
                return (TailShapeRouter(profile, metadata, model, learner,
                                        demands, hardware), learner)

            result = run_policy(tmp_path, args, "tail-direct-online", trace,
                                profile, hardware, {}, {}, {}, factory)
            assert result["overall"]["successful"] == 200
            assert result["overall"]["router_decision_s"]["p95"] < .1
            assert result["overall"]["router_dispatch_s"]["p95"] < .1
            attempt = tmp_path / "tail-direct-online" / result["attempt"]
            assert (attempt / "checkpoints" / "v01.json").exists()
            assert int(result["decision_versions"].get("1", 0)) > 0
            rows = json.loads((attempt / "requests.json").read_text())["requests"]
            assert [row["request_id"] for row in rows] == list(range(200))
        finally:
            server.shutdown()
            thread.join()
