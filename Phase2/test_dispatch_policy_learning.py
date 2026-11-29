"""Small analytical checks for the direct action-value prototype."""

import unittest

import numpy as np

from dispatch_policy_learning import action_features, counterfactual, fit
from dispatch_screen import WORKERS
from simulate import Request


class DirectPolicyTests(unittest.TestCase):
    def test_future_queue_cost_can_reverse_current_fastest_choice(self):
        trace = [Request(0., "short"), Request(.1, "long")]
        actual = {"short": dict(zip(WORKERS, (2., 3., 100.))),
                  "long": dict(zip(WORKERS, (10., 30., 100.)))}
        label = counterfactual(trace, 0, np.zeros(3), actual, actual)
        self.assertEqual(int(np.argmin(label)), 1)
        self.assertAlmostEqual(float(label.sum()), 0., places=10)

    def test_shared_features_and_fitted_scores_are_finite(self):
        metadata = {"a": {"prompt_tokens": 200, "max_tokens": 64}}
        hardware = {w: {"prefill_tps": 80 + 20 * i, "decode_tps": 10 + 5 * i}
                    for i, w in enumerate(WORKERS)}
        features = action_features("a", metadata, hardware,
                                   {"a": dict(zip(WORKERS, (4., 3., 2.)))},
                                   np.asarray([[0., 0., 0.], [2., 1., 1.], [4., 1., 2.]]), 1.)
        model = fit([(features, np.asarray([1., -2., 1.])),
                     (features * 1.01, np.asarray([1., -2., 1.]))])
        self.assertEqual(features.shape[0], len(WORKERS))
        self.assertTrue(np.isfinite(model.score(features)).all())


if __name__ == "__main__":
    unittest.main()
