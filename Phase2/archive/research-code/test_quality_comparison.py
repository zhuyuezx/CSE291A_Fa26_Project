"""Reference-scoring checks for the supported deterministic tasks."""

import unittest
import json
from pathlib import Path

from quality_comparison import (boxed_score, choice_score, number_score,
                                qa_score, rouge_l_f1, compare)


class QualityComparisonTests(unittest.TestCase):
    def test_qa_normalization_and_partial_f1(self):
        self.assertEqual(qa_score("The Dutch.", ["dutch"]), (1, 1.))
        exact, f1 = qa_score("The Dutch language", ["dutch"])
        self.assertEqual(exact, 0)
        self.assertAlmostEqual(f1, 2 / 3)

    def test_final_number_must_be_explicit(self):
        self.assertEqual(number_score("First 10, then 45", "45"), 0)
        self.assertEqual(number_score("work\n#### 1,234.50", "1234.5"), 1)

    def test_multiple_choice(self):
        self.assertEqual(choice_score("Answer: C", "C"), 1)
        self.assertEqual(choice_score("A because of B", "A"), 0)

    def test_strict_boxed_answer_and_word_rouge_l(self):
        self.assertEqual(boxed_score(r"work \boxed{y = 2x + 3}", "y=2x+3"), 1)
        self.assertEqual(boxed_score(r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"), 1)
        self.assertEqual(boxed_score("y=2x+3", "y=2x+3"), 0)
        self.assertAlmostEqual(rouge_l_f1("The fast fox", "fast fox"), 4 / 5)
        self.assertEqual(rouge_l_f1("unrelated", "fast fox"), 0)


def test_failed_response_counts_as_incorrect(tmp_path: Path):
    plan = tmp_path / "plan.json"
    pool = tmp_path / "pool.jsonl"
    plan.write_text(json.dumps({"requests": [{"id": "q", "request_id": 0,
                                               "arrival_s": 0.}]}))
    pool.write_text(json.dumps({"id": "q", "scorer": "qa_em_f1",
                                "reference": ["yes"]}) + "\n")
    runs = {}
    for name, ok in (("ect", True), ("failed", False)):
        root = tmp_path / name
        attempt = root / "attempt-01"
        attempt.mkdir(parents=True)
        (root / "result.json").write_text(json.dumps({"attempt": "attempt-01"}))
        (attempt / "requests.json").write_text(json.dumps({"requests": [{
            "request_id": 0, "workload": "q", "arrival_s": 0.,
            "ok": ok, **({"response_text": "yes", "output_tokens": 1} if ok else {})}]}))
        runs[name] = root
    result = compare(plan, pool, runs)
    assert result["policies"]["failed"]["mean_supported_scores"]["qa_exact"] == 0
    assert result["policies"]["failed"]["failed_or_missing_response_indices"] == [0]


if __name__ == "__main__":
    unittest.main()
