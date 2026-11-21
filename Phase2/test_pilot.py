import argparse
import math
from statistics import pstdev
import unittest

from pilot import make_trace


class MatchedTraceRateTest(unittest.TestCase):
    def test_same_mean_preserves_gap_shape_and_requests(self):
        args = argparse.Namespace(n=6, rate=1.4, cv=3, seed=19, mix=[1, 0, 0])
        for pattern in ("poisson", "bursty"):
            with self.subTest(pattern=pattern):
                args.pattern = pattern
                args.match_trace_rate = False
                original = make_trace(args)
                args.match_trace_rate = True
                matched = make_trace(args)
                self.assertEqual([(i, klass, body) for i, _, klass, body in original],
                                 [(i, klass, body) for i, _, klass, body in matched])
                a = [row[1] for row in original]
                b = [row[1] for row in matched]
                gaps_a = [end - start for start, end in zip(a, a[1:])]
                gaps_b = [end - start for start, end in zip(b, b[1:])]
                self.assertAlmostEqual((args.n - 1) / (b[-1] - b[0]), args.rate)
                self.assertTrue(all(gap >= 0 and math.isfinite(gap) for gap in gaps_b))
                self.assertAlmostEqual(pstdev(gaps_a) / sum(gaps_a), pstdev(gaps_b) / sum(gaps_b))


if __name__ == "__main__":
    unittest.main()
