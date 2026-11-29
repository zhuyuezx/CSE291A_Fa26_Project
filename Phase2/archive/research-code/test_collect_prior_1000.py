"""Local checks for the resumable remote training collector."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from collect_prior_1000 import collect_worker, load_journal


class PriorCollectorTests(unittest.TestCase):
    def test_resume_skips_completed_prompt_without_duplicate_stream(self):
        plan = {"new_requests": [{"request_id": 0, "id": "train-a"}]}
        pool = {"train-a": {"id": "train-a", "cls": "chat",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 8}}
        fake = {"ok": True, "output_tokens": 1, "prompt_tokens": 2,
                "prefill_ms": 1., "decode_ms": 2., "e2e_s": .01}
        with tempfile.TemporaryDirectory() as directory, patch(
                "collect_prior_1000.measure", return_value=fake) as measure:
            root = Path(directory)
            for _ in range(2):
                count = collect_worker("C1", "http://worker:8080", plan, pool, root,
                                       threading.Lock(), threading.Event())
                self.assertEqual(count, 1)
            self.assertEqual(measure.call_count, 1)
            journal = root / "C1" / "requests.jsonl"
            self.assertEqual(len(journal.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(set(load_journal(journal, plan, "C1")), {0})

    def test_failure_is_journaled_and_signals_stop(self):
        plan = {"new_requests": [{"request_id": 0, "id": "train-a"}]}
        pool = {"train-a": {"id": "train-a", "cls": "chat",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 8}}
        stop = threading.Event()
        with tempfile.TemporaryDirectory() as directory, patch(
                "collect_prior_1000.measure", return_value={"ok": False,
                "output_tokens": 0, "error": "offline"}):
            with self.assertRaisesRegex(RuntimeError, "journal retained"):
                collect_worker("C1", "http://worker:8080", plan, pool, Path(directory),
                               threading.Lock(), stop)
            self.assertTrue(stop.is_set())
            rows = [json.loads(line) for line in (Path(directory) / "C1" /
                    "requests.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertFalse(rows[0]["ok"])


if __name__ == "__main__":
    unittest.main()
