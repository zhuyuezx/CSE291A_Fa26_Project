"""Checks for the optimistic-bound and feasible-search bookkeeping."""

import unittest

import numpy as np

from dispatch_tail_search import replay
from oracle_search import evaluate, p95, run


class TailHeadroomTests(unittest.TestCase):
    def test_noqueue_order_statistic_is_below_every_feasible_assignment(self):
        arrival = [0., 0., 1., 2., 3., 4.]
        service = [[2., 3., 4.], [1., 2., 3.], [3., 2., 4.],
                   [5., 2., 3.], [1., 3., 2.], [3., 4., 1.]]
        floor = p95([min(row) for row in service])
        for route in ([0] * 6, [0, 1, 2, 0, 1, 2], [2, 0, 1, 2, 0, 1]):
            self.assertLessEqual(floor, evaluate(route, arrival, service)["p95_s"])

    def test_constrained_search_retains_valid_initial_route(self):
        arrival = [0., 1., 2., 3., 4., 5.]
        service = [[2., 3., 4.]] * len(arrival)
        route = [0, 1, 2, 0, 1, 2]
        reference = evaluate(route, arrival, service)
        plan = {"requests": [{"arrival_s": t} for t in arrival]}
        best, _ = run(plan, service, [route], reference, 0, True)
        self.assertEqual(best["iteration"], -1)
        self.assertEqual(best["p95_s"], reference["p95_s"])

    def test_policy_replay_counts_all_requests(self):
        data = (np.array([0., 0., 1.]), np.ones((3, 3)),
                np.ones((3, 3)), np.array([False, True, False]))
        result = replay(data, np.array([1., 0., 0., 0., 0., 0.]), True)
        self.assertEqual(sum(result["routes"].values()), 3)
        self.assertGreaterEqual(result["p95_s"], 1.)


if __name__ == "__main__":
    unittest.main()
