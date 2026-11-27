"""Tests for the Hénon dimensions and the Mandelbrot renderer."""

import numpy as np
import pytest

from chaoslab import fractals


@pytest.fixture(scope="module")
def henon_points():
    return fractals.henon(n=30000)


def test_correlation_dimension_of_henon_is_about_1_2(henon_points):
    d2, radii, c_r, mask = fractals.correlation_dimension(henon_points)
    assert 1.14 < d2 < 1.30
    assert mask.sum() >= 5
    assert np.all(np.diff(c_r) > 0)
    assert np.all(np.diff(radii) > 0)


def test_box_counting_dimension_agrees_with_correlation_estimate(henon_points):
    d0, _, counts, keep = fractals.box_counting_dimension(henon_points)
    assert 1.1 < d0 < 1.4
    # Occupied boxes must be non-decreasing as the box size grows.
    assert np.all(np.diff(counts) >= 0)


def test_mandelbrot_interior_never_escapes_and_exterior_does():
    _, inside = fractals.mandelbrot(
        x_min=0.0, x_max=0.1, y_min=0.0, y_max=0.1, width=16, height=16, max_iter=50
    )
    assert np.all(inside == 50)

    _, outside = fractals.mandelbrot(
        x_min=2.0, x_max=2.1, y_min=2.0, y_max=2.1, width=16, height=16, max_iter=50
    )
    assert np.all(outside < 10)


def test_mandelbrot_shape_and_dtype():
    extent, counts = fractals.mandelbrot(width=32, height=24, max_iter=30)
    assert counts.shape == (24, 32)
    assert extent == (-2.1, 0.7, -1.25, 1.25)
    assert counts.dtype == np.int32
