"""EP router: predictor math, conditional remainder, progress backlog, caching."""

import math
import unittest

import numpy as np

from ros.lengths import ClassRemainder, LinearLengthPredictor
from ros.routers.baselines import EmbedProgressRouter
from ros.routers.base import Job

ECT = {"weights": [1., 1.] + [0.] * 10, "target_s": 50., "capability_features": False}


def setup(use_progress=True):
    metadata = {"a": {"cls": "chat", "max_tokens": 1024, "prompt_tokens": 100,
                      "messages": [{"role": "user", "content": "hi"}]},
                "b": {"cls": "chat", "max_tokens": 1024, "prompt_tokens": 100,
                      "messages": [{"role": "user", "content": "long please"}]}}
    hardware = {n: {"prefill_tps": 100., "decode_tps": 10., "health_rtt_s": 0.} for n in ("C1", "C2")}
    profile = {n: {"url": "http://x", "service_s": {}} for n in hardware}
    classes = ["chat"]
    dim = 3
    predictor = LinearLengthPredictor({"classes": classes, "mean": [0.] * (dim + 3), "scale": [1.] * (dim + 3),
                                       "coef": [1., 0., 0., 0., 0., 0.], "intercept": 0.})
    calls = []

    def embedder(messages):
        calls.append(messages)
        return [math.log1p(49.) if messages[0]["content"] == "hi" else math.log1p(499.), 0., 0.]

    remainder = ClassRemainder({"chat": [10, 20, 400, 600]})
    router = EmbedProgressRouter(profile, metadata, ECT, hardware, predictor, remainder, embedder,
                                 "ect-ep", use_progress)
    return router, calls


class EmbedProgressRouterTests(unittest.TestCase):
    def test_predictor_and_cache(self):
        router, calls = setup()
        service = router.estimate_service("a", ("C1", "C2"))
        self.assertAlmostEqual(service["C1"], 100 / 100 + 49 / 10, places=6)
        router.estimate_service("a", ("C1",))
        self.assertEqual(len(calls), 1)            # cached per request

    def test_conditional_remainder(self):
        rem = ClassRemainder({"chat": [10, 20, 400, 600]})
        self.assertAlmostEqual(rem.remaining("chat", 0, 1024), np.mean([10, 20, 400, 600]))
        self.assertAlmostEqual(rem.remaining("chat", 100, 1024), 500 - 100)   # E[L|L>100]=500
        self.assertEqual(rem.remaining("chat", 50, 60), 10)                   # capped by cap - d

    def test_running_job_uses_streamed_progress(self):
        router, _ = setup()
        router.predicted_length("b")
        job = Job(service_s=1., workload="b", started=0.)
        job.progress = (100, 100, 100)              # prefill done, 100 tokens streamed
        router.queues["C1"].append(job)
        # Plain estimate would say 0 s left (overran); progress says (500-100)/10 = 40 s.
        self.assertAlmostEqual(router.running_remainder("C1", job, now=50.), 40.)
        _, completion, _ = router.choose("a", 50., {"C1": 5., "C2": 5.})
        self.assertAlmostEqual(completion["C1"], 45.)
        self.assertAlmostEqual(completion["C2"], 5.)

    def test_progress_off_matches_plain_remainder(self):
        router, _ = setup(use_progress=False)
        job = Job(service_s=30., workload="b", started=0.)
        self.assertAlmostEqual(router.running_remainder("C1", job, now=10.), 20.)


if __name__ == "__main__":
    unittest.main()
