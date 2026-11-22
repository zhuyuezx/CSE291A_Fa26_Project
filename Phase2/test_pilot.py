import argparse
import math
from queue import Queue
from statistics import pstdev
from threading import Semaphore, Thread
import unittest
from unittest.mock import patch

from live_pilot import state_scores
from pilot import make_trace
from router import Router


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


class RoutingAuditTest(unittest.TestCase):
    def test_global_fifo_admits_the_oldest_waiter_to_the_first_idle_worker(self):
        profile = {worker: {"service_s": {"short": 1.0}} for worker in ("A", "B")}
        router = Router(profile, "fifo")
        self.assertEqual([router.reserve("short")[0] for _ in profile], ["A", "B"])

        blocked = Semaphore(0)
        admitted = Queue()
        wait = router.changed.wait

        def signal_wait(timeout=None):
            blocked.release()
            return wait(timeout)

        def arrive(label):
            worker, job, _ = router.reserve("short", label)
            admitted.put((label, worker, job.admission_wait_s))

        with patch.object(router.changed, "wait", side_effect=signal_wait):
            for label in ("older", "newer"):
                Thread(target=arrive, args=(label,), daemon=True).start()
                self.assertTrue(blocked.acquire(timeout=2))
            router.finish("B")
            self.assertEqual(admitted.get(timeout=2)[:2], ("older", "B"))
            self.assertTrue(admitted.empty())
            router.finish("A")
            self.assertEqual(admitted.get(timeout=2)[:2], ("newer", "A"))

    def test_replays_both_profiles_on_the_same_active_queue(self):
        sparse = {"a": {"service_s": {"short": 2, "decode": 8}},
                  "b": {"service_s": {"short": 4, "decode": 13}}}
        dense = {"a": {"service_s": {"short": 6, "decode": 3}},
                 "b": {"service_s": {"short": 8, "decode": 13}}}
        audit = []
        router = Router(sparse, "ect", audit)
        with patch("router.time.monotonic", side_effect=[100, 100, 103]):
            first, job, _ = router.reserve("decode", "0")
            router.start(first, job)
            second, _, _ = router.reserve("short", "1")
        state = audit[1]
        self.assertEqual([row["request_id"] for row in audit], ["0", "1"])
        self.assertEqual(first, "a")
        self.assertEqual(second, "b")
        self.assertEqual(state["queues"]["a"], {"workloads": ["decode"], "elapsed_s": 3})
        self.assertEqual(state_scores(state, sparse), state["scores_s"])
        self.assertEqual(state_scores(state, dense), {"a": 6, "b": 8})


if __name__ == "__main__":
    unittest.main()
