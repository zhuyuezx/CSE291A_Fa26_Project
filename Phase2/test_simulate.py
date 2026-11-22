import unittest

from acquisition import experiment, make_linear_prior, score_probes
from simulate import Request, replay, run


class ReplayTests(unittest.TestCase):
    def test_linear_prior_uses_both_token_lengths_and_preserves_anchors(self):
        shapes = [(x, y) for x in (128, 512, 1024) for y in (24, 64)]
        expected = {
            "A": {shape: 1 + 0.01 * shape[0] + 0.02 * shape[1] for shape in shapes},
            "B": {shape: 2 + 0.004 * shape[0] + 0.1 * shape[1] for shape in shapes},
        }
        anchors = {worker: {shape: duration for shape, duration in times.items() if shape[0] != 512}
                   for worker, times in expected.items()}
        result = make_linear_prior(anchors, shapes, 512)
        for worker, costs in expected.items():
            for shape, duration in costs.items():
                self.assertAlmostEqual(result[worker][shape], duration)
                if shape[0] != 512:
                    self.assertEqual(result[worker][shape], anchors[worker][shape])

    def test_fifo_waits_for_first_free_worker(self):
        trace = [Request(t, "short") for t in (0, 0, 0.1, 0.2)]
        estimate = {"A": {"short": 10.0}, "B": {"short": 1.0}}
        actual = [{"A": 10.0, "B": 1.0} for _ in trace]
        rows = replay(trace, actual, estimate, "fifo")
        self.assertEqual([row["endpoint"] for row in rows], ["A", "B", "B", "B"])
        for row, delay in zip(rows, (0, 0, 0.9, 1.8)):
            self.assertAlmostEqual(row["queue_s"], delay)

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

    def test_probe_ranking_changes_when_later_queues_are_included(self):
        costs = {
            "A": {"burst-first": 1.0, "long": 3.0, "short": 1.0, "isolated": 1.0},
            "B": {"burst-first": 1.2, "long": 5.0, "short": 1.2, "isolated": 1.3},
        }
        trace = [Request(0.0, "burst-first"), Request(0.1, "long"),
                 Request(0.2, "short"), Request(0.3, "short"), Request(10.0, "isolated")]
        actual = [{worker: cells[request.workload] for worker, cells in costs.items()}
                  for request in trace]
        prior = {"A": dict(costs["A"], isolated=1.4), "B": costs["B"]}
        prior["A"]["burst-first"] = 1.3
        baseline = replay(trace, actual, prior)

        # Both probes run for one second on idle worker A before the trace.
        isolated_probe = replay(trace, actual, {**prior, "A": dict(prior["A"], isolated=1.0)})
        burst_probe = replay(trace, actual, {**prior, "A": {**prior["A"], "burst-first": 1.0}})

        immediate_isolated = baseline[4]["e2e_s"] - isolated_probe[4]["e2e_s"]
        immediate_burst = baseline[0]["e2e_s"] - burst_probe[0]["e2e_s"]
        baseline_total = sum(row["e2e_s"] for row in baseline)
        trajectory_isolated = baseline_total - sum(row["e2e_s"] for row in isolated_probe)
        trajectory_burst = baseline_total - sum(row["e2e_s"] for row in burst_probe)
        self.assertAlmostEqual(immediate_isolated, 0.3)
        self.assertAlmostEqual(immediate_burst, 0.2)
        self.assertAlmostEqual(trajectory_isolated, 0.3)
        self.assertAlmostEqual(trajectory_burst, 1.3)
        self.assertGreater(immediate_isolated, immediate_burst)
        self.assertGreater(trajectory_burst, trajectory_isolated)

        candidates = [("A", "isolated"), ("A", "burst-first")]
        scores = score_probes(prior, candidates, [(trace, costs)], slot_s=1.0)
        self.assertEqual(max(scores, key=lambda cell: scores[cell]["fixed-state"]), candidates[0])
        self.assertEqual(max(scores, key=lambda cell: scores[cell]["queue-rollout"]), candidates[1])
        expired = score_probes(prior, candidates, [(trace, costs)], slot_s=0.5)
        for values in expired.values():
            self.assertEqual(values["expected_device_s"], 0.5)
            self.assertEqual(values["fixed-state"], 0.0)
            self.assertEqual(values["queue-rollout"], 0.0)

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

    def test_probe_selection_uses_only_revealed_prior_cells(self):
        shapes = [(x, 1) for x in (1, 2, 3)]
        calibration = {worker: dict(zip(shapes, times))
                       for worker, times in (("A", (1.0, 2.0, 3.0)), ("B", (2.1, 3.1, 4.1)))}
        changed_calibration = {worker: {**cells, shapes[0]: 9.0} for worker, cells in calibration.items()}
        changed_evaluation = {worker: {shape: 2 * time for shape, time in cells.items()}
                              for worker, cells in calibration.items()}
        args = (shapes, [1, 2, 3], [1.0], 16, 4, 1, 10.0, 10.0, 0)
        baseline = next(experiment({0: calibration, 1: calibration}, *args))
        changed = next(experiment({0: changed_calibration, 1: changed_evaluation}, *args))
        self.assertEqual(baseline["scores"], changed["scores"])
        for policy in baseline["runs"]:
            self.assertEqual(baseline["runs"][policy]["probe"], changed["runs"][policy]["probe"])
        self.assertNotEqual(baseline["runs"]["prior"]["mean_e2e_s"], changed["runs"]["prior"]["mean_e2e_s"])


if __name__ == "__main__":
    unittest.main()
