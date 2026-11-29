"""Capacity-price calculation and zero-price baseline checks."""

import unittest

import numpy as np

from tail_opportunity_policy import replay, shadow_price
from tail_externality_critic import replay as ect_replay


class OpportunityTests(unittest.TestCase):
    def test_price_is_higher_for_scarce_fast_worker(self):
        price = shadow_price(np.array([[40., 60., 30.], [41., 60., 31.]]))
        self.assertGreater(price[2], price[0])
        self.assertEqual(price[1], 0.)

    def test_zero_price_matches_ect(self):
        data = (np.array([0., 0., 1.]), np.ones((3, 3)),
                np.ones((3, 3)), np.array([False, True, False]))
        self.assertEqual(replay(data, np.zeros(3))["p95_s"], ect_replay(data)["p95_s"])


if __name__ == "__main__":
    unittest.main()
