"""Check the documented prefill-quantile plus backlog adaptation."""

import time

from dispatch_benchmark import LearnedBaseline
from queue_aware_prior import Demand
from router import Job


def test_quartz_prefill_score_includes_full_cpu_backlog():
    profile = {name: {"url": "http://example.invalid", "service_s": {"r": 10.}}
               for name in ("C1", "C2")}
    hardware = {"C1": {"prefill_tps": 100., "decode_tps": 10.},
                "C2": {"prefill_tps": 50., "decode_tps": 10.}}
    model = {"quartz_prefill_quantile": {
        name: {"offsets": {"math": 0.}, "pooled": 0.}
        for name in profile}}
    router = LearnedBaseline(profile, "quartz-ttft", {"r": Demand(1000, 20, 10.)},
                             hardware, {"r": {"cls": "math"}}, model)
    choice, scores, _ = router.choose("r", time.monotonic(), {"C1": 10., "C2": 10.})
    assert choice == "C1" and scores["C1"] < scores["C2"]
    queued = Job(30., "r", started=time.monotonic())
    router.queues["C1"].append(queued)
    router.enqueued("C1", queued)
    choice, scores, _ = router.choose("r", time.monotonic(), {"C1": 10., "C2": 10.})
    assert choice == "C2" and scores["C1"] > scores["C2"]
