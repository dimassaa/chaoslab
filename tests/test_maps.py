"""Tests for the one-dimensional map numerics.

These are not smoke tests: each one pins a number that would silently drift if
the iteration, the derivative or the orbit finder were wrong.
"""

import numpy as np
import pytest

from chaoslab import maps


def test_logistic_lyapunov_at_r4_is_ln2():
    # r=4 is smoothly conjugate to the tent map, whose slope is 2 everywhere,
    # so the Lyapunov exponent is exactly log 2.
    lam = maps.lyapunov_logistic(
        np.array([4.0]), n=400_000, transient=10_000, x0=0.123456789
    )[0]
    assert lam == pytest.approx(np.log(2.0), abs=2e-4)


def test_critical_point_seed_would_be_trapped_at_r4():
    # Regression guard: x0=1/2 reaches 1 then 0 exactly, a repelling cycle.
    # The default seed must not be the critical point.
    lam = maps.lyapunov_logistic(np.array([4.0]), n=1000, transient=100, x0=0.5)[0]
    assert lam == pytest.approx(np.log(4.0), abs=1e-12)


def test_iterate_matches_manual_loop():
    r, x0 = 3.7, 0.2
    x = x0
    for _ in range(50):
        x = r * x * (1 - x)
    assert float(maps.iterate(r, x0, n=0, transient=50)) == pytest.approx(
        x, rel=1e-14
    )


def test_period_three_window_detected():
    # The famous period-3 window opens near r = 3.8284 (Li & Yorke 1975).
    assert maps.detect_period(3.83, x0=0.3141592653589793) == 3
    assert maps.detect_period(3.9) is None  # chaotic band


def test_period_orbit_is_actually_periodic():
    orbit = maps.period_orbit(3.83, 3)
    assert orbit.shape == (3,)
    r = 3.83
    nxt = r * orbit * (1 - orbit)
    assert np.allclose(nxt, np.roll(orbit, -1), atol=1e-12)
    # Newton-refined orbit has multiplier close to (but below) 1 in modulus,
    # confirming it is the attracting 3-cycle of the window.
    multiplier = np.prod(r * (1 - 2 * orbit))
    assert abs(multiplier) < 1.0


def test_trajectory_matches_iterate():
    traj = maps.trajectory(3.7, x0=0.5, n=20, transient=5)
    last = float(maps.iterate(3.7, 0.5, n=0, transient=25))
    assert traj.shape == (20,)
    assert traj[-1] == pytest.approx(last, rel=1e-14)
    assert np.all((traj >= 0) & (traj <= 1))


def test_generic_lyapunov_helper_matches_logistic_implementation():
    f = lambda x, r: r * x * (1 - x)
    df = lambda x, r: r * (1 - 2 * x)
    r = np.array([3.2, 3.7, 3.99])
    generic = maps.lyapunov_spectrum_map(f, df, r, n=20_000, transient=2_000)
    direct = maps.lyapunov_logistic(r, n=20_000, transient=2_000)
    assert np.allclose(generic, direct, atol=1e-12)


def test_bifurcation_shapes():
    r, pts = maps.bifurcation_diagram(n_r=50, transient=10, samples=7)
    assert r.shape == (50,)
    assert pts.shape == (7, 50)
    assert np.all((pts >= 0) & (pts <= 1))
