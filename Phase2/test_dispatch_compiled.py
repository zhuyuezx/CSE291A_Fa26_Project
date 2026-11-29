"""Checks for the compiled pairwise routing prototype."""

import unittest

from dispatch_compiled import CompiledPolicy, shape_bin, threshold


class CompiledRoutingTests(unittest.TestCase):
    def test_pairwise_threshold_separates_training_preferences(self):
        self.assertEqual(threshold([(0., True, 1.), (2., False, 1.)]), 1.)
        # Equal queue differences cannot be separated by one threshold.
        self.assertGreaterEqual(threshold([(0., True, 2.), (0., False, 1.)]), 0.)

    def test_no_model_inference_in_choose_fast(self):
        policy = CompiledPolicy(((0., 0., 0.),) * 4)
        self.assertEqual(policy.choose_fast(1, (2., 3., 1.)), 2)
        idle = CompiledPolicy(((0., 0., 0.),) * 4, (2, 1, 0, 2))
        self.assertEqual(idle.choose_fast(1, (0., 0., 0.)), 1)
        data = {"x": {"prompt_tokens": 511, "max_tokens": 512}}
        self.assertEqual(shape_bin(data, "x"), 1)


if __name__ == "__main__":
    unittest.main()
