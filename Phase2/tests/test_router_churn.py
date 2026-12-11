"""Reproducible worker admission and withdrawal boundaries."""

import unittest

from ros.routers.base import Router


class RouterChurnTests(unittest.TestCase):
    def setUp(self):
        profile = {name: {"url": "http://localhost:8080", "service_s": {"job": 1.}}
                   for name in ("C1", "C2", "C3", "C4")}
        self.profile = profile

    def test_join_at_boundary(self):
        router = Router(self.profile, "ect")
        router.schedule_worker_join("C4", 501)
        with router.changed:
            self.assertEqual(tuple(router.eligible("500")), ("C1", "C2", "C3"))
            self.assertEqual(tuple(router.eligible("501")), tuple(self.profile))
        self.assertEqual(router.joined_on, 501)

    def test_join_does_not_admit_older_request_that_arrives_late(self):
        router = Router(self.profile, "ect")
        router.schedule_worker_join("C4", 501)
        with router.changed:
            self.assertEqual(tuple(router.eligible("501")), tuple(self.profile))
            self.assertEqual(tuple(router.eligible("500")), ("C1", "C2", "C3"))

    def test_leave_drains_existing_worker_but_excludes_new_jobs(self):
        router = Router(self.profile, "ect")
        router.schedule_worker_leave("C3", 501)
        with router.changed:
            self.assertIn("C3", router.eligible("500"))
            self.assertNotIn("C3", router.eligible("501"))
            self.assertNotIn("C3", router.eligible(None))
            self.assertNotIn("C3", router.eligible("500"))
        self.assertIn("C3", router.queues)
        self.assertEqual(router.left_on, 501)

    def test_leave_keeps_an_already_reserved_job_executable(self):
        profile = {name: {"url": "http://localhost:8080",
                          "service_s": {"job": .5 if name == "C3" else 2.}}
                   for name in ("C1", "C2", "C3")}
        router = Router(profile, "ect")
        router.schedule_worker_leave("C3", 501)
        old_worker, old_job, _ = router.reserve("job", "500")
        self.assertEqual(old_worker, "C3")
        new_worker, _, _ = router.reserve("job", "501")
        self.assertNotEqual(new_worker, "C3")
        self.assertEqual(len(router.queues["C3"]), 1)
        router.start(old_worker, old_job)
        router.finish(old_worker)
        self.assertEqual(len(router.queues["C3"]), 0)

    def test_staged_leaves(self):
        router = Router(self.profile, "ect")
        router.schedule_worker_leave("C4", 300)
        router.schedule_worker_leave("C3", 600)
        with router.changed:
            self.assertEqual(tuple(router.eligible("299")), ("C1", "C2", "C3", "C4"))
            self.assertEqual(tuple(router.eligible("300")), ("C1", "C2", "C3"))
            self.assertEqual(tuple(router.eligible("600")), ("C1", "C2"))
        self.assertEqual(router.left_on, 300)

    def test_staged_joins(self):
        router = Router(self.profile, "ect")
        router.schedule_worker_join("C3", 300)
        router.schedule_worker_join("C4", 600)
        with router.changed:
            self.assertEqual(tuple(router.eligible("299")), ("C1", "C2"))
            self.assertEqual(tuple(router.eligible("300")), ("C1", "C2", "C3"))
            self.assertEqual(tuple(router.eligible("600")), ("C1", "C2", "C3", "C4"))
        self.assertEqual(router.joined_on, 300)

    def test_schedule_keeps_one_device_and_one_event_per_device(self):
        router = Router(self.profile, "ect")
        router.schedule_worker_leave("C4", 300)
        with self.assertRaises(ValueError):
            router.schedule_worker_join("C4", 600)
        router.schedule_worker_leave("C3", 600)
        router.schedule_worker_leave("C2", 700)
        with self.assertRaises(ValueError):
            router.schedule_worker_leave("C1", 800)


if __name__ == "__main__":
    unittest.main()
