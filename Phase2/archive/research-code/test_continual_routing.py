import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from continual_routing import ContinualLearner, GaussianPrior, ModelRouter, ROOT, group_samples, main
from test_online_experiment import fake_fleet


FEATURE_ROW = (1.0, 128 / 1024, 24 / 128, 0.0, 0.0, 0.0, 0.0, 0.0)


class ContinualRoutingTest(unittest.TestCase):
    def test_batch_of_one_thousand_trains_without_blocking_dispatch(self):
        profile = {"arm": {"service_s": {"128x24": 500.0}}, "intel": {"service_s": {"128x24": 0.01}}}
        prior = GaussianPrior(profile, 0.1)
        prior.add(group_samples([("arm", FEATURE_ROW, 1.0), ("intel", FEATURE_ROW, 2.0)]))
        update_started = Event()
        allow_update = Event()
        add = prior.add

        def controlled_add(samples):
            update_started.set()
            if not allow_update.wait(5):
                raise RuntimeError("test timed out waiting to publish")
            add(samples)

        learner = ContinualLearner(prior, batch_size=1000)
        router = ModelRouter(profile, "bayes-online", {"128x24": (128, 24)}, learner=learner)
        with patch.object(prior, "add", side_effect=controlled_add):
            try:
                for _ in range(999):
                    learner.observe(("arm", FEATURE_ROW, 10.0))
                self.assertFalse(update_started.is_set())
                self.assertEqual(len(learner.pending), 999)
                learner.observe(("arm", FEATURE_ROW, 10.0))
                self.assertTrue(update_started.wait(5))
                name, job, _ = router.reserve("128x24")
                self.assertEqual((name, job.context.version), ("arm", 0))
                router.finish(name)
                for _ in range(1001):
                    learner.observe(("arm", FEATURE_ROW, 10.0))
            finally:
                allow_update.set()
                learner.close()
        self.assertEqual(learner.last_snapshot.version, 2)
        self.assertEqual(len(learner.pending), 1)
        name, job, _ = router.reserve("128x24")
        self.assertEqual((name, job.context.version), ("intel", 2))
        router.finish(name)

    def test_one_continuous_http_trace_uses_updated_versions(self):
        with fake_fleet(2) as (_, endpoints), TemporaryDirectory() as scratch:
            out = Path(scratch) / "experiment"
            argv = ["continual_routing.py", *endpoints, "--out-dir", str(out), "--n", "13", "--prior-n", "12",
                    "--rate", "35", "--deadline", "2", "--batch-size", "3", "--max-inflight", "16",
                    "--inputs", "32", "64", "96", "--outputs", "4"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                main()
            report = json.loads((out / "summary.json").read_bytes())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(report["comparisons"]), 4)
            self.assertTrue(all(row["successes"] == 13 for row in report["runs"]))
            online = next(row for row in report["runs"] if row["policy"] == "bayes-online")
            frozen = next(row for row in report["runs"] if row["policy"] == "bayes-frozen")
            self.assertEqual((online["published_updates"], online["trained_completions"],
                              online["untrained_tail_completions"]), (4, 12, 1))
            self.assertGreater(sum(n for version, n in online["decision_versions"].items() if version != "0"), 0)
            self.assertEqual(frozen["decision_versions"], {"0": 13})

    def test_real_pool_uses_disjoint_splits_and_compares_batch_sizes(self):
        with fake_fleet(2) as (_, entries), TemporaryDirectory() as scratch:
            endpoints = [entry.replace("w0=", "C1=").replace("w1=", "C2=") for entry in entries]
            out = Path(scratch) / "experiment"
            data = ROOT / "data" / "workloads"
            argv = ["continual_routing.py", *endpoints, "--out-dir", str(out), "--data", str(data),
                    "--classes", "knowledge", "rag_short", "--prior-n", "4", "--n", "7",
                    "--rate", "35", "--deadline", "2", "--batch-sizes", "2", "3", "--policies",
                    "bayes-frozen", "bayes-online", "--generation-cap", "16"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                main()
            report = json.loads((out / "summary.json").read_bytes())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(report["comparisons"]), 3)
            samples = {row["id"]: row["split"] for line in (data / "pool.jsonl").read_bytes().splitlines()
                       for row in (json.loads(line),)}
            for role, split in (("prior", "train"), ("test", "test")):
                plan = json.loads((out / f"{role}-trace-plan.json").read_bytes())
                self.assertTrue(all(samples[row["id"]] == split for row in plan))
            online = {row["batch_size"]: row for row in report["runs"] if "batch_size" in row}
            self.assertEqual({size: row["published_updates"] for size, row in online.items()}, {2: 3, 3: 2})
            self.assertTrue(all(row["untrained_tail_completions"] == 1 for row in online.values()))


if __name__ == "__main__":
    unittest.main()
