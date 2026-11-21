import unittest

from simulate import Request, replay, run


class ReplayTests(unittest.TestCase):
    def test_completions_remove_finished_work_but_not_waiting_jobs(self):
        trace = [Request(t, "short") for t in (0, 0.2, 0.7, 1.1)]
        costs = {"A": {"short": 1.0}, "B": {"short": 5.0}}
        service = [{"A": 1.0, "B": 5.0} for _ in trace]
        rows = replay(trace, service, costs, "A")
        for row, wait in zip(rows, (0, 0.8, 1.3, 1.9)):
            self.assertAlmostEqual(row["queue_s"], wait)
            self.assertAlmostEqual(row["e2e_s"], wait + 1.0)
            self.assertAlmostEqual(row["estimated_completion_s"]["A"], wait + 1.0)

    def test_ect_can_observe_completions_but_cannot_see_future_service(self):
        trace = [Request(0, "short"), Request(0.9, "short")]
        costs = {"A": {"short": 1.0}, "B": {"short": 2.0}}
        actual = [{"A": 9.0, "B": 2.0}, {"A": 1.0, "B": 2.0}]
        rows = replay(trace, actual, costs)
        self.assertEqual([row["endpoint"] for row in rows], ["A", "A"])
        self.assertAlmostEqual(rows[1]["estimated_completion_s"]["A"], 1.1)
        self.assertAlmostEqual(rows[1]["fixed_state_regret_s"], 7.1)

    def test_initial_placement_changes_the_later_queues(self):
        costs = {"A": {"short": 1.0, "long": 3.0}, "B": {"short": 1.2, "long": 5.0}}
        trace = [Request(t, c) for t, c in zip(
            (0, 0.1, 0.2, 0.3), ("short", "long", "short", "short")
        )]
        service = [{i: cost[r.workload] for i, cost in costs.items()} for r in trace]
        best_first = replay(trace, service, costs, "oracle", force_first="A")
        slower_first = replay(trace, service, costs, "oracle", force_first="B")
        self.assertAlmostEqual(slower_first[0]["fixed_state_regret_s"], 0.2)
        self.assertAlmostEqual(sum(row["e2e_s"] for row in best_first), 8.4)
        self.assertAlmostEqual(sum(row["e2e_s"] for row in slower_first), 9.7)
        self.assertTrue(all(row["fixed_state_regret_s"] == 0 for row in slower_first[1:]))

    def test_calibration_never_reads_the_evaluation_sample(self):
        profile = {
            "A": {"samples": {"short": [
                {"e2e_s": s, "ok": True} for s in (1, 1, 10)
            ]}},
            "B": {"samples": {"short": [
                {"e2e_s": s, "ok": True} for s in (2, 2, 2)
            ]}},
        }
        runs = run(profile, [Request(0, "short")], seed=0, deadline_s=3)
        self.assertEqual(runs["sparse-ect"]["requests"][0]["endpoint"], "A")
        self.assertEqual(runs["dense-ect"]["requests"][0]["endpoint"], "A")
        self.assertEqual(runs["oracle-ect"]["requests"][0]["endpoint"], "B")


if __name__ == "__main__":
    unittest.main()
