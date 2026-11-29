"""The deployed direct scorer uses one model version per decision."""

from dispatch_tail_shape import TailShapeRouter
from online_tail_calibration import Snapshot
from queue_aware_prior import Demand
from tail_capability_policy import capabilities, features

import numpy as np


class DummyLearner:
    def __init__(self):
        self.latest = Snapshot(0, {"C1": 1., "C2": 1.},
                               {"C1": 1., "C2": 1.}, {"math": 1.}, 0., 0.)


def test_router_publishes_updated_service_inputs_without_changing_weights():
    profile = {name: {"url": "http://localhost:1",
                      "service_s": {"r": 11.}}
               for name in ("C1", "C2")}
    hardware = {"C1": {"prefill_tps": 100., "decode_tps": 10.,
                       "health_rtt_s": 0.},
                "C2": {"prefill_tps": 100., "decode_tps": 10.,
                       "health_rtt_s": 0.}}
    model = {"weights": [1., 1.] + [0.] * 10, "target_s": 25.}
    learner = DummyLearner()
    router = TailShapeRouter(profile, {"r": {"cls": "math",
                                             "max_tokens": 200}},
                             model, learner, {"r": Demand(100, 200, 100.)},
                             hardware)
    first, job, estimate = router.reserve("r", "0")
    assert first == "C1"
    assert estimate == 11.
    assert job.context.version == 0
    router.start(first, job)
    router.finish(first)

    learner.latest = Snapshot(1, {"C1": 2., "C2": 1.},
                              {"C1": 2., "C2": 1.}, {"math": 1.}, 0., 0.)
    second, job, estimate = router.reserve("r", "1")
    assert second == "C2"
    assert estimate == 11.
    assert job.context.version == 1


def test_capability_router_matches_training_score_after_device_join():
    names = ("C1", "C2", "C3", "C4")
    profile = {name: {"url": "http://localhost:1", "service_s": {"r": 5.}}
               for name in names}
    hardware = {name: {"prefill_tps": prefill, "decode_tps": decode,
                       "health_rtt_s": 0.}
                for name, prefill, decode in zip(
                    names, (80., 100., 120., 90.), (10., 15., 25., 18.))}
    weights = (1.8, 1.3, .2, .4, .1, .2, .3, -1., .1, .1, .2, .1,
               2.5, 1.5)
    model = {"weights": weights, "target_s": 40.,
             "capability_features": True}
    router = TailShapeRouter(profile, {"r": {"max_tokens": 512}}, model,
                             hardware=hardware, policy_name="tail-capability-prior")
    for available in (names[:2], names[:3], names):
        service = {name: 12. + index * 3. for index, name in enumerate(available)}
        chosen, _, _ = router.choose("r", 0., service)
        matrix = features(np.array(list(service.values())),
                          np.zeros(len(service)), True, 40.,
                          capabilities(hardware, available))
        assert chosen == available[int(np.argmin(matrix @ weights))]
