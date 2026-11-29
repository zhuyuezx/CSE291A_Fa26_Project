"""Checks for the frozen-mix development replay builder."""

from collections import Counter
import unittest

import numpy as np

from representative_tail_screen import (FINAL_CLASS_QUOTAS, baseline_goodserve,
                                        mixed_trace, quotas_for)


class RepresentativeScreenTests(unittest.TestCase):
    def test_quota_scaling_and_arrivals(self):
        metadata = {kind: {"cls": kind} for kind in FINAL_CLASS_QUOTAS}
        trace = mixed_trace(set(metadata), metadata, 400, 811, .18, True)
        self.assertEqual(len(trace), 400)
        self.assertEqual(Counter(request.workload for request in trace), quotas_for(400))
        self.assertEqual(trace[0].arrival_s, 0.)
        self.assertTrue(all(left.arrival_s <= right.arrival_s
                            for left, right in zip(trace, trace[1:])))

    def test_goodserve_response_matches_obvious_idle_choice(self):
        from simulate import Request
        trace = [Request(0., "a")]
        data = (np.asarray([0.]), np.asarray([[1., 2., 3.]]),
                np.asarray([[1., 2., 3.]]), np.asarray([False]))
        hardware = {"C1": {"decode_tps": 20.}, "C2": {"decode_tps": 10.},
                    "C3": {"decode_tps": 30.}}
        result = baseline_goodserve(trace, data, hardware)
        self.assertEqual(result["p95_s"], 2.)


if __name__ == "__main__":
    unittest.main()
