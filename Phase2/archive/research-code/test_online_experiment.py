import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
from unittest.mock import patch

from online_experiment import BatchLearner, main, measure


class FakeWorker(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/health":
            self.send_error(404)
            return
        self.send_response(200 if self.server.ready else 503)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}' if self.server.ready else b'{"status":"loading"}')

    def do_POST(self):
        if self.path not in ("/completion", "/v1/chat/completions"):
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.posts.append(body)
        self.server.active += 1
        self.server.peak = max(self.server.peak, self.server.active)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if "messages" in body:
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
            else:
                self.wfile.write(b'data: {"content":"x","stop":false}\n\n')
            self.wfile.flush()
            time.sleep(self.server.delay)
            if "messages" in body:
                self.wfile.write(b'data: {"choices":[{"finish_reason":"stop"}]}\n\n')
                final = {"choices": [], "usage": {
                    "prompt_tokens": len(body["messages"][0]["content"].split()),
                    "completion_tokens": 1,
                }}
            else:
                final = {"stop": True, "timings": {"prompt_n": len(body["prompt"].split()),
                         "predicted_n": body["n_predict"], "prompt_ms": 1, "predicted_ms": 2}}
            self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")
        finally:
            self.server.active -= 1


@contextlib.contextmanager
def fake_fleet(count):
    with contextlib.ExitStack() as stack:
        workers = []
        for index in range(count):
            worker = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), FakeWorker))
            worker.ready = True
            worker.delay = 0.002 * (index + 1)
            worker.posts = []
            worker.active = worker.peak = 0
            thread = Thread(target=worker.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            stack.callback(thread.join)
            stack.callback(worker.shutdown)
            workers.append(worker)
        endpoints = [value for i, worker in enumerate(workers)
                     for value in ("--endpoint", f"w{i}=http://127.0.0.1:{worker.server_port}")]
        yield workers, endpoints


class OnlineExperimentTest(unittest.TestCase):
    def cli(self, *args):
        with patch.object(sys, "argv", ["online_experiment.py", *args]), contextlib.redirect_stdout(io.StringIO()):
            return main()

    def test_four_worker_check_and_matched_batch_run(self):
        with fake_fleet(4) as (workers, endpoints), TemporaryDirectory() as scratch:
            self.assertEqual(self.cli("check", *endpoints), 0)
            self.assertTrue(all(not worker.posts for worker in workers))
            out = Path(scratch) / "run"
            active = ["uniform", "uncertainty", "fixed-state", "queue-rollout"]
            policies = ["prior", "prior-control", "passive", *active, "round-robin", "fifo", "ect", "least-outstanding"]
            status = self.cli("run", *endpoints, "--out-dir", str(out), "--rate", "120", "--deadline", "1",
                              "--inputs", "32", "64", "96", "--outputs", "4", "--n", "6", "--scenarios", "3",
                              "--epochs", "3", "--balanced-mix", "--probe-slot", "1", "--policies", *policies)
            self.assertEqual(status, 0)
            result = json.loads((out / "summary.json").read_bytes())
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(result["epochs"]), len(policies) * 3)
            self.assertEqual(len(result["comparisons"]), 30)
            self.assertEqual(result["settings"]["prior_model"], "linear")
            self.assertTrue(all(row["router_drained"] and row["successes"] == 6 for row in result["epochs"]))
            self.assertTrue(all(row["workload_counts"] == {"32x4": 2, "64x4": 2, "96x4": 2}
                                for row in result["epochs"]))
            probes = [row for row in result["epochs"] if row["probe"] is not None]
            self.assertEqual({row["policy"] for row in probes}, set(active))
            self.assertEqual(len(probes), 8)
            self.assertTrue(all(row["epoch"] in (0, 1) and row["probe"]["accepted"] for row in probes))
            self.assertEqual(sum(len(worker.posts) for worker in workers), 12 + 198 + 8)
            self.assertTrue(all(worker.peak == 1 for worker in workers))
            initial = (out / "prior.json").read_bytes()
            self.assertTrue(all((out / f"r00-{policy}-e00.profile.json").read_bytes() == initial
                                for policy in policies))
            self.assertEqual((out / "r00-prior-e01.profile.json").read_bytes(), initial)
            self.assertEqual((out / "r00-ect-e01.profile.json").read_bytes(), initial)
            self.assertNotEqual((out / "r00-passive-e01.profile.json").read_bytes(), initial)
            order = json.loads((out / "r00-round-robin-e00.routing.json").read_bytes())
            self.assertEqual([row["endpoint"] for row in order], ["w0", "w1", "w2", "w3", "w0", "w1"])

    def test_failed_health_or_expensive_probe_does_not_start_more_work(self):
        with fake_fleet(2) as (workers, endpoints), TemporaryDirectory() as scratch:
            args = ["run", *endpoints, "--rate", "100", "--deadline", "1", "--inputs", "32", "64", "96",
                    "--outputs", "4", "--n", "3", "--scenarios", "2", "--probe-slot", "1", "--policies", "uniform"]
            unavailable = Path(scratch) / "bad-health"
            workers[1].ready = False
            self.assertEqual(self.cli(*args, "--out-dir", str(unavailable)), 1)
            self.assertTrue(all(not worker.posts for worker in workers))
            workers[1].ready = True

            def cost_overrun(url, body, *args, **kwargs):
                result = measure(url, body, *args, **kwargs)
                if ":probe:" in body["prompt"]:
                    result["e2e_s"] = 1.5
                return result

            overrun = Path(scratch) / "overrun"
            with patch("online_experiment.measure", side_effect=cost_overrun):
                self.assertEqual(self.cli(*args, "--out-dir", str(overrun)), 1)
            result = json.loads((overrun / "summary.json").read_bytes())
            self.assertEqual(result["status"], "aborted")
            self.assertEqual(len(result["epochs"]), 1)
            self.assertEqual(result["epochs"][0]["spent_device_s"], 1.5)
            self.assertFalse(result["epochs"][0]["probe"]["accepted"])
            self.assertEqual(sum(len(worker.posts) for worker in workers), 6 + 3 + 1)

    def test_scoring_and_batch_publish_use_identical_updates(self):
        learner = BatchLearner({"a": {(1, 2): 1.0}}, window=2)
        cell = ("a", (1, 2))
        current = learner.publish([(cell, 2.0), (cell, 3.0)])
        hypothetical = learner.propose(current, cell, 4.0)
        self.assertEqual(learner.publish([]), current)
        self.assertEqual(learner.publish([(cell, 4.0)]), hypothetical)


if __name__ == "__main__":
    unittest.main()
