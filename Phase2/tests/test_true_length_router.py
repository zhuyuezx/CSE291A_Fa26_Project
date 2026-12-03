"""ro-s-oracle: per-device measured lengths replace the prediction; the embedding call still runs."""

import unittest

from ros.lengths import ClassRemainder, LinearLengthPredictor
from ros.routers.ros import TrueLengthROSRouter


class TrueLengthRouterTests(unittest.TestCase):
    def test_service_uses_each_devices_true_length(self):
        metadata = {"a": {"cls": "chat", "max_tokens": 1024, "prompt_tokens": 100,
                          "messages": [{"role": "user", "content": "hi"}]}}
        hardware = {"T4": {"prefill_tps": 100., "decode_tps": 50., "health_rtt_s": 0.},
                    "C2": {"prefill_tps": 10., "decode_tps": 10., "health_rtt_s": 0.}}
        profile = {n: {"url": "http://x", "service_s": {}} for n in hardware}
        predictor = LinearLengthPredictor({"classes": ["chat"], "mean": [0.] * 4, "scale": [1.] * 4,
                                           "coef": [0.] * 4, "intercept": 0.})
        calls = []
        pool = {"rows": [{"prompt_tokens": 10, "predicted_length": 10, "weight": 1.}]}
        router = TrueLengthROSRouter(profile, metadata, hardware, predictor, ClassRemainder({"chat": [10]}),
                                     lambda m: calls.append(m) or [0.], "ro-s-oracle", pool, 1., 0,
                                     beta=.25, true_lengths={"a": {"T4": 200, "C2": 150}})
        service = router.estimate_service("a", ("T4", "C2"))
        self.assertAlmostEqual(service["T4"], 100 / 100 + 200 / 50)
        self.assertAlmostEqual(service["C2"], 100 / 10 + 150 / 10)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
