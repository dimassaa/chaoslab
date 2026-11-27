"""Tests for the Feigenbaum cascade.

The exact anchor r_1 = 1 + sqrt(5) makes this more than a convergence test:
it validates the root search and the "first sign change" bracketing rule.
"""

import numpy as np
import pytest

from chaoslab import feigenbaum


def test_first_superstable_period_two_is_golden_ratio_value():
    rs = feigenbaum.superstable_parameters(levels=2, scan=4000)
    # f_r^2(1/2) = 1/2 has the root r = 1 + sqrt(5) for the 2-cycle.
    assert rs[1] == pytest.approx(1.0 + np.sqrt(5.0), abs=1e-12)


def test_superstable_parameters_are_increasing_and_below_accumulation():
    rs = feigenbaum.superstable_parameters(levels=8, scan=8000)
    assert np.all(np.diff(rs) > 0)
    assert np.all(rs < feigenbaum.R_INFINITY)


def test_feigenbaum_delta_converges():
    rs = feigenbaum.superstable_parameters(levels=9, scan=20000)
    deltas = feigenbaum.feigenbaum_deltas(rs)
    assert deltas[-1] == pytest.approx(4.669201609102990, abs=1e-4)
    # Convergence is geometric, so successive estimates must get closer.
    errors = np.abs(deltas - 4.669201609102990)
    assert errors[-1] < errors[-2]


def test_gap_ratio_matches_delta_definition():
    rs = np.array([0.0, 1.0, 1.1, 1.11])
    d = feigenbaum.feigenbaum_deltas(rs)
    assert np.allclose(d, [(1.0 - 0.0) / (1.1 - 1.0), (1.1 - 1.0) / (1.11 - 1.1)])
