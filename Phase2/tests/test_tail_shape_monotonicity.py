"""Check the scorer's service and backlog monotonicity conditions."""

import random

from ros.routers.baselines import choose_fast


def test_constrained_score_does_not_reward_worse_service_or_queue():
    rng = random.Random(2601125)
    names = ("C1", "C2", "C3", "C4")
    for _ in range(2000):
        weights = [rng.uniform(.05, 3.), rng.uniform(.05, 3.),
                   rng.uniform(0., 1.), rng.uniform(0., 1.),
                   rng.uniform(0., 1.), rng.uniform(0., 1.),
                   rng.uniform(0., 1.), -rng.uniform(0., 2.),
                   rng.uniform(.1, 1.), rng.uniform(0., 1.),
                   rng.uniform(0., 1.), rng.uniform(0., 1.)]
        service = {name: rng.uniform(1., 150.) for name in names}
        queue = {name: rng.uniform(0., 200.) for name in names}
        long_output = rng.randrange(2)
        _, original = choose_fast(service, queue, long_output, weights, 90.)
        name = rng.choice(names)
        slower = dict(service)
        slower[name] += rng.uniform(.01, 100.)
        _, changed = choose_fast(slower, queue, long_output, weights, 90.)
        assert changed[name] - min(changed.values()) >= \
            original[name] - min(original.values()) - 1e-9
        longer = dict(queue)
        longer[name] += rng.uniform(.01, 100.)
        _, changed = choose_fast(service, longer, long_output, weights, 90.)
        assert changed[name] - min(changed.values()) >= \
            original[name] - min(original.values()) - 1e-9


def test_constrained_score_chooses_fastest_when_all_queues_empty():
    weights = (1.2, .6, .3, .4, .2, .1, .5, -1., .1, .2, .3, .4)
    service = {"C1": 8., "C2": 5., "C3": 12., "C4": 6.}
    queue = {name: 0. for name in service}
    for long_output in (False, True):
        selected, _ = choose_fast(service, queue, long_output, weights, 90.)
        assert selected == "C2"
