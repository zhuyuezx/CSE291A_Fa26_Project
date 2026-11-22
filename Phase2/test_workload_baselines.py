from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_online_experiment import fake_fleet
from workload_baselines import main, ROOT


class WorkloadBaselineTest(unittest.TestCase):
    def test_all_policies_send_same_original_test_messages(self):
        with fake_fleet(2) as (workers, entries), TemporaryDirectory() as directory:
            endpoints = [entry.replace("w0=", "C1=").replace("w1=", "C2=") for entry in entries]
            target = Path(directory) / "results"
            argv = ["workload_baselines.py", *endpoints, "--out-dir", str(target), "--n", "3",
                    "--rate", "100", "--deadline", "2", "--mix", "dev-balanced", "--classes",
                    "math", "knowledge", "rag_short", "--cover-classes", "--generation-cap", "16"]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                main()
            def read(file):
                return json.loads((target / file).read_bytes())

            report = read("summary.json")
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(report["comparisons"]), 3)
            source = {row["id"]: row for line in (ROOT / "data" / "workloads" / "pool.jsonl").read_bytes().splitlines()
                      for row in (json.loads(line),)}
            recorded = [body for worker in workers for body in worker.posts]
            for row in read("trace-plan.json"):
                item = source[row["id"]]
                self.assertEqual(item["split"], "test")
                matches = [body for body in recorded if body["messages"] == item["messages"]]
                self.assertEqual(len(matches), 3)
                self.assertTrue(all(body["max_tokens"] == min(item["max_tokens"], 16) for body in matches))
            self.assertTrue(all(row["successes"] == 3 for row in report["runs"]))
            for row in report["runs"]:
                self.assertEqual(row["metrics"]["overall"]["within_deadline"], 3)
                self.assertIsNotNone(row["metrics"]["overall"]["turnaround_s"]["p99"])
                self.assertEqual(set(row["metrics"]["by_class"]), {"math", "knowledge", "rag_short"})
                progress = (target / row["trace_file"]).with_suffix(".progress.jsonl")
                self.assertEqual(len(progress.read_bytes().splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
