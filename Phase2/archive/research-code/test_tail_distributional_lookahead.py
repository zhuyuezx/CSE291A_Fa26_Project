"""Checks that prospective tail externality has the expected sign."""

import unittest

import numpy as np

from tail_distributional_lookahead import future_externality, replay
from tail_externality_critic import replay as ect_replay


class DistributionalLookaheadTests(unittest.TestCase):
    def test_occupying_unique_fast_worker_has_positive_externality(self):
        waits = np.zeros(3)
        service = np.array([40., 50., 35.])
        future = np.array([[42., 60., 30.]])
        values = future_externality(waits, service, future, np.array([1.]), .18)
        self.assertGreater(values[2], values[1])
        self.assertGreaterEqual(min(values), 0.)

    def test_zero_weight_is_ect(self):
        data = (np.array([0., 0., 1.]), np.ones((3, 3)),
                np.ones((3, 3)), np.array([False, True, False]))
        result = replay(data, np.ones((1, 3)), np.array([1.]), beta=0.)
        self.assertEqual(result["p95_s"], ect_replay(data)["p95_s"])


if __name__ == "__main__":
    unittest.main()
