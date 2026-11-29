"""Bounded-commitment router: equivalence, waiting, ordering and churn."""

import math
import threading
import time
import unittest

import numpy as np

from late_binding_policy import _reference_lb_replay, lb_replay
from late_binding_router import LateBindingRouter
from tail_capability_policy import BASE, capabilities, replay


ECT_MODEL = {"weights": [1., 1.] + [0.] * 10, "target_s": 50.,
             "capability_features": False}


def profile(services):
    return {name: {"url": "http://localhost:8080", "service_s": {"job": value}}
            for name, value in services.items()}


class LateBindingRouterTests(unittest.TestCase):
    def make(self, services, tau):
        names = tuple(services)
        metadata = {"job": {"cls": "chat", "max_tokens": 128}}
        hardware = {n: {"prefill_tps": 100., "decode_tps": 10., "health_rtt_s": 0.}
                    for n in names}
        return LateBindingRouter(profile(services), metadata, ECT_MODEL, tau,
                                 hardware=hardware, policy_name="ect-lb")

    def test_idle_worker_commits_immediately(self):
        router = self.make({"C1": 2., "C2": 1.}, 0.)
        name, job, _ = router.reserve("job", "0")
        self.assertEqual(name, "C2")
        self.assertLess(job.admission_wait_s, .05)

    def test_busy_fleet_waits_until_a_worker_frees(self):
        router = self.make({"C1": 50., "C2": 50.}, 0.)
        first = [router.reserve("job", str(i)) for i in range(2)]
        for name, job, _ in first:
            router.start(name, job)
        result = {}

        def late():
            result["value"] = router.reserve("job", "2")

        thread = threading.Thread(target=late)
        thread.start()
        time.sleep(.2)
        self.assertNotIn("value", result)          # held centrally, not queued
        self.assertEqual(sum(len(q) for q in router.queues.values()), 2)
        router.finish(first[1][0])
        thread.join(2.)
        self.assertEqual(result["value"][0], first[1][0])
        self.assertGreater(result["value"][1].admission_wait_s, .15)

    def test_older_pending_request_commits_first(self):
        router = self.make({"C1": 50.}, 0.)
        name, job, _ = router.reserve("job", "0")
        router.start(name, job)
        order = []

        def waiter(index):
            router.reserve("job", str(index))
            order.append(index)

        threads = []
        for index in (1, 2):
            threads.append(threading.Thread(target=waiter, args=(index,)))
            threads[-1].start()
            time.sleep(.05)
        router.finish("C1")
        time.sleep(.2)
        self.assertEqual(order, [1])               # 2 waits behind committed 1
        router.finish("C1")
        for thread in threads:
            thread.join(2.)
        self.assertEqual(order, [1, 2])

    def test_leave_never_assigns_new_requests_to_leaving_worker(self):
        router = self.make({"C1": 5., "C2": 1., "C3": .5}, 0.)
        router.schedule_worker_leave("C3", 1)
        name, _, _ = router.reserve("job", "1")
        self.assertNotEqual(name, "C3")

    def test_tau_must_be_finite(self):
        with self.assertRaises(ValueError):
            self.make({"C1": 1.}, math.inf)


class LateBindingReplayTests(unittest.TestCase):
    def test_infinite_tau_matches_early_binding(self):
        rng = np.random.default_rng(7)
        arrivals = np.sort(rng.uniform(0, 200, 60))
        estimate = rng.uniform(1, 30, (60, 3))
        actual = estimate * rng.uniform(.6, 1.6, (60, 3))
        long_output = rng.random(60) < .3
        caps = capabilities({w: {"prefill_tps": p, "decode_tps": d}
                             for w, p, d in (("C1", 90, 14), ("C2", 160, 8), ("C3", 110, 20))})
        data = (arrivals, estimate, actual, long_output, caps)
        theta = np.r_[BASE[:12], .5, .3]
        self.assertEqual(lb_replay(data, theta, 40., math.inf), replay(data, theta, 40.))
        lb = lb_replay(data, theta, 40., 0.)
        self.assertTrue(np.isfinite(lb["p95_s"]))

    def test_vectorized_replay_matches_reference_scan(self):
        rng = np.random.default_rng(11)
        n = 150
        arrivals = np.sort(rng.uniform(0, 300, n))       # overloaded bursts
        estimate = rng.uniform(1, 40, (n, 3))
        actual = estimate * rng.uniform(.5, 2., (n, 3))
        long_output = rng.random(n) < .4
        caps = capabilities({w: {"prefill_tps": p, "decode_tps": d}
                             for w, p, d in (("C1", 90, 14), ("C2", 160, 8), ("C3", 110, 20))})
        data = (arrivals, estimate, actual, long_output, caps)
        for theta in (np.r_[BASE[:12], 0., 0.],
                      np.r_[rng.uniform(.05, 2, 2), rng.uniform(0, .5, 10), 2., 1.]):
            for tau in (0., 7.):
                for mode in ("wait", "conserve"):
                    self.assertEqual(lb_replay(data, theta, 40., tau, True, mode),
                                     _reference_lb_replay(data, theta, 40., tau, True, mode))

    def test_late_binding_avoids_committing_behind_unexpected_long_job(self):
        # Request 0 is predicted short but runs long on C1. With early binding,
        # request 1 (predicted to finish soonest behind it) queues there; late
        # binding holds it until the first worker actually frees.
        arrivals = np.array([0., 0., 1.])
        estimate = np.array([[1., 9., 9.], [1., 1.5, 9.], [1., 1.6, 9.]])
        actual = np.array([[40., 9., 9.], [1., 1.5, 9.], [1., 1.6, 9.]])
        data = (arrivals, estimate, actual, np.zeros(3, bool),
                np.ones((3, 2)))
        theta = np.r_[BASE[:12], 0., 0.]
        early = replay(data, theta, 40.)
        # Waiting for the preferred (overrunning) worker gains nothing here...
        self.assertEqual(lb_replay(data, theta, 40., 0., mode="wait")["mean_s"],
                         early["mean_s"])
        # ...while committing to the best idle worker avoids the long job.
        late = lb_replay(data, theta, 40., 0., mode="conserve")
        self.assertLess(late["mean_s"], early["mean_s"])

    def test_conserve_router_uses_idle_worker_when_preferred_is_busy(self):
        metadata = {"job": {"cls": "chat", "max_tokens": 128}}
        hardware = {n: {"prefill_tps": 100., "decode_tps": 10., "health_rtt_s": 0.}
                    for n in ("C1", "C2")}
        router = LateBindingRouter(profile({"C1": 1., "C2": 30.}), metadata,
                                   ECT_MODEL, 0., hardware=hardware,
                                   policy_name="ect-lb", mode="conserve")
        name, job, _ = router.reserve("job", "0")
        router.start(name, job)
        self.assertEqual(name, "C1")
        self.assertEqual(router.reserve("job", "1")[0], "C2")


if __name__ == "__main__":
    unittest.main()
