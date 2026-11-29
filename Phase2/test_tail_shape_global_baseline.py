"""Fitting one fold must not change the ECT reference in later folds."""

import numpy as np

from tail_shape_policy import BASE, fit, replay


def test_fit_preserves_global_ect_weights():
    arrivals = np.arange(20, dtype=float) * 10.
    service = np.tile(np.array([[2., 3., 4.]]), (20, 1))
    frame = (arrivals, service, service.copy(), np.zeros(20, dtype=bool))
    before = BASE.copy()
    reference = replay(frame, BASE)

    fit([frame], [reference], np.random.default_rng(1), candidates=0,
        stable=True)

    np.testing.assert_array_equal(BASE, before)
    assert replay(frame, BASE) == reference
