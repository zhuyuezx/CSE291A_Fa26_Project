"""RO-S queue insertion: where a new request goes in a device's waiting list."""

import unittest

from ros.routers.ros import insertion


class InsertionTests(unittest.TestCase):
    def test_empty_queue_appends(self):
        self.assertEqual(insertion(0., [], [], 5.), (0, 0.))

    def test_short_request_overtakes_a_long_fresh_one(self):
        pos, delta = insertion(0., [100.], [0.], 1.)
        self.assertEqual(pos, 0)
        self.assertAlmostEqual(delta, (1 + 101 ** 2 - 100 ** 2) - 101 ** 2)

    def test_overtakes_at_most_m_requests(self):
        pos, _ = insertion(0., [100., 100.], [0., 0.], 1., m=1)
        self.assertEqual(pos, 1)

    def test_long_waiting_request_is_not_overtaken(self):
        pos, delta = insertion(0., [100.], [1000.], 50.)
        self.assertEqual((pos, delta), (1, 0.))


if __name__ == "__main__":
    unittest.main()
