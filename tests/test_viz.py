"""Regression tests for the plotting data pipeline.

The bifurcation figure once shipped with vertical stripes because ``np.repeat``
was used where ``np.tile`` was needed, silently misaligning parameters and
orbits. These tests pin the pairing.
"""

import numpy as np
import pytest

from chaoslab import maps, viz


def test_histogram_pairs_each_parameter_with_its_own_orbit():
    # r=2.5 has a stable fixed point x=0.6; r=3.9 is chaotic and visits a
    # broad range. If the r/x pairing is broken, column 0 will contain chaotic
    # samples and the assertion below fails.
    r = np.array([2.5, 3.9])
    points = np.empty((400, 2))
    x = np.full(2, 0.123456789)
    for _ in range(1000):
        x = maps.logistic(r, x)
    for i in range(400):
        x = maps.logistic(r, x)
        points[i] = x

    hist, extent = viz.bifurcation_histogram(r, points, x_bins=1000)
    assert hist.shape == (2, 1000)
    assert extent == (2.5, 3.9, 0.0, 1.0)

    # Column 0 (r=2.5) may only contain mass around x=0.6.
    outside = np.r_[0:590, 611:1000]
    assert hist[0, outside].sum() == 0
    assert hist[0, 590:611].sum() == 400
    # Column 1 (chaotic) must spread out.
    assert np.count_nonzero(hist[1]) > 50


def test_histogram_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        viz.bifurcation_histogram(np.array([3.0, 3.5]), np.zeros((10, 3)))
    with pytest.raises(ValueError):
        viz.bifurcation_histogram(np.array([3.0, 3.5]), np.zeros(10))
