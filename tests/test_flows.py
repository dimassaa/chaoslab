"""Tests for the Lorenz flow and the Benettin QR spectrum.

The sum rule sum(lambda) = trace(J) = -(sigma + 1 + beta) is exact for the
Lorenz system, so it is a sharp check that the tangent integration and the QR
renormalisation are consistent.
"""

import numpy as np
import pytest

from chaoslab import flows


def test_sum_of_exponents_equals_trace_of_jacobian():
    sp = flows.lyapunov_spectrum(
        flows.lorenz_rhs,
        flows.lorenz_jac,
        [1.0, 1.0, 1.0],
        t_end=200.0,
        dt=0.1,
    )
    expected = -(flows.LORENZ_SIGMA + 1.0 + flows.LORENZ_BETA)
    assert sp.sum() == pytest.approx(expected, abs=1e-8)


def test_exponents_have_the_right_sign_structure():
    sp = flows.lyapunov_spectrum(
        flows.lorenz_rhs,
        flows.lorenz_jac,
        [1.0, 1.0, 1.0],
        t_end=200.0,
        dt=0.1,
    )
    assert sp[0] > 0.7          # chaotic: one positive exponent
    assert sp[1] == pytest.approx(0.0, abs=0.02)  # flow direction
    assert sp[2] < -12.0        # strongly contracting
    assert np.all(np.diff(sp) < 0)


def test_spectrum_is_ordered_and_history_matches_final():
    sp, hist = flows.lyapunov_spectrum(
        flows.lorenz_rhs,
        flows.lorenz_jac,
        [1.0, 1.0, 1.0],
        t_end=5.0,
        dt=0.1,
        return_history=True,
    )
    assert hist.shape == (50, 3)
    assert np.allclose(hist[-1], sp)


def test_integration_returns_requested_grid():
    t, y = flows.integrate(flows.lorenz_rhs, [1.0, 1.0, 1.0], t_end=2.0, n_points=101)
    assert t.shape == (101,)
    assert y.shape == (101, 3)
    assert np.all(np.abs(y) < 60)  # Lorenz attractor is bounded


def test_divergence_rate_recovers_positive_exponent():
    # Completely independent of the QR spectrum: two trajectories only.
    slope, intercept, t, distance, mask = flows.divergence_rate(
        flows.lorenz_rhs, [1.0, 1.0, 1.0], t_end=40.0
    )
    assert 0.70 < slope < 1.05
    assert mask.sum() > 100
    # The separation is not a perfect exponential (finite-time fluctuations on
    # the two Lorenz wings), but log|δy| is still strongly linear in t.
    assert np.corrcoef(t[mask], np.log(distance[mask]))[0, 1] > 0.95


def test_kaplan_yorke_dimension():
    known = np.array([0.9056, 0.0, -14.5723])
    # D_KY = 2 + 0.9056/14.5723
    assert flows.kaplan_yorke_dimension(known) == pytest.approx(
        2.0 + 0.9056 / 14.5723, abs=1e-12
    )
    assert flows.kaplan_yorke_dimension(np.array([-1.0, -2.0])) == 0.0
    assert flows.kaplan_yorke_dimension(np.array([1.0, 0.5])) == 2.0
