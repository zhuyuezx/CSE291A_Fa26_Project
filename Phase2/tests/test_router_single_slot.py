"""Router admission must serialize requests on each worker."""

import threading
import unittest

from ros.routers.base import Router


class SingleSlotTests(unittest.TestCase):
    def test_second_request_waits_until_first_finishes(self):
        router = Router({"C1": {"url": "http://localhost:8080",
                                 "service_s": {"job": 1.}}}, "C1")
        first_worker, first_job, _ = router.reserve("job", "0")
        second_worker, second_job, _ = router.reserve("job", "1")
        router.start(first_worker, first_job)

        entered = threading.Event()
        second_started = threading.Event()

        def start_second():
            entered.set()
            router.start(second_worker, second_job)
            second_started.set()

        thread = threading.Thread(target=start_second, daemon=True)
        thread.start()
        self.assertTrue(entered.wait(1))
        self.assertFalse(second_started.wait(0.05))
        router.finish(first_worker)
        self.assertTrue(second_started.wait(1))
        router.finish(second_worker)
        thread.join(1)
        self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
