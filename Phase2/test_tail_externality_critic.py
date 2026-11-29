"""Small deterministic checks of the counterfactual critic mechanics."""

import unittest

import numpy as np

from tail_externality_critic import action_labels, features, replay, screen


class TailCriticTests(unittest.TestCase):
    def setUp(self):
        self.data = (np.array([0., .2, .4, .6, .8, 1., 1.2, 1.4]),
                     np.array([[2., 3., 1.5], [1., 2., 1.], [4., 2., 3.],
                               [2., 1., 3.], [2., 3., 1.5], [1., 2., 1.],
                               [4., 2., 3.], [2., 1., 3.]]),
                     np.array([[2.1, 3.1, 1.4], [1.1, 2.1, 1.2], [4.1, 2.1, 3.2],
                               [2.1, 1.1, 3.2], [2.1, 3.1, 1.4], [1.1, 2.1, 1.2],
                               [4.1, 2.1, 3.2], [2.1, 1.1, 3.2]]),
                     np.array([False, False, True, False] * 2))

    def test_action_labels_do_not_mutate_replay(self):
        before = replay(self.data, capture=True)
        rows = action_labels(self.data, 3., stride=2)
        after = replay(self.data, capture=True)
        self.assertEqual(before, after)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0][0].shape, (3, 13))
        self.assertTrue(np.allclose(rows[0][1].mean(), 0.))

    def test_screen_keeps_zero_correction_as_candidate(self):
        policy, runs = screen([self.data], [self.data], stride=2)
        self.assertIn(policy["alpha"], (0., .125, .25, .5, 1.))
        self.assertEqual(len(runs), 1)
        self.assertGreaterEqual(policy["states"], 1)


if __name__ == "__main__":
    unittest.main()
