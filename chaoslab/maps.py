"""One-dimensional maps: iteration, Lyapunov exponents, periodic windows.

Everything here is vectorised over the parameter, which is what makes a
million-point bifurcation diagram a sub-second operation.
"""

from __future__ import annotations

import numpy as np


def logistic(r, x):
    """Logistic map x -> r*x*(1-x). Works elementwise on arrays."""
    return r * x * (1.0 - x)


def iterate(r, x0, n, transient=0):
    """Iterate the logistic map ``n`` times after discarding ``transient`` steps.

    Parameters
    ----------
    r : float or array_like
        Control parameter(s); broadcasts against ``x0``.
    x0 : float or array_like
        Initial condition(s).
    n : int
        Number of iterates to return (the last one).
    transient : int
        Iterations discarded before the returned one, used to land on the
        attractor.

    Returns
    -------
    numpy.ndarray
        State(s) after ``transient + n`` iterations.
    """
    if n < 0 or transient < 0:
        raise ValueError("n and transient must be non-negative")
    x = np.asarray(x0, dtype=float) * np.ones_like(np.asarray(r, dtype=float))
    r = np.asarray(r, dtype=float)
    for _ in range(transient):
        x = logistic(r, x)
    for _ in range(n):
        x = logistic(r, x)
    return x


def trajectory(r, x0=0.5, n=1000, transient=1000):
    """Return a single scalar trajectory as a 1-D array of length ``n``."""
    r = float(r)
    x = float(x0)
    out = np.empty(n, dtype=float)
    for _ in range(transient):
        x = r * x * (1.0 - x)
    for i in range(n):
        x = r * x * (1.0 - x)
        out[i] = x
    return out


def bifurcation_diagram(
    r_min=2.4,
    r_max=4.0,
    n_r=3000,
    transient=1000,
    samples=200,
    x0=0.5,
):
    """Compute a bifurcation diagram.

    Returns
    -------
    r : ndarray, shape (n_r,)
    points : ndarray, shape (samples, n_r)
        The last ``samples`` iterates for every parameter value; plotting these
        as a scatter/heatmap yields the familiar diagram.
    """
    if not (0 < n_r and samples > 0):
        raise ValueError("n_r and samples must be positive")
    r = np.linspace(r_min, r_max, n_r)
    x = np.full_like(r, x0)
    for _ in range(transient):
        x = logistic(r, x)
    points = np.empty((samples, n_r), dtype=float)
    for i in range(samples):
        x = logistic(r, x)
        points[i] = x
    return r, points


def lyapunov_logistic(r, n=20000, transient=2000, x0=0.3141592653589793):
    """Lyapunov exponent of the logistic map, vectorised over ``r``.

    lambda = lim (1/N) * sum log|f'(x_i)|, with f'(x) = r*(1-2x).
    The derivative can vanish (x=0.5), so it is floored at a tiny positive
    value; a single such term contributes at most one large negative spike and
    does not bias the average.

    The default ``x0`` is deliberately not the critical point 1/2: at r=4 the
    exact orbit of 1/2 is 1/2 -> 1 -> 0 -> 0, a repelling cycle that floating
    point reproduces exactly and that would yield log 4 instead of log 2.
    Any generic irrational-like seed samples the absolutely continuous
    invariant measure and avoids this measure-zero trap.
    """
    r = np.atleast_1d(np.asarray(r, dtype=float))
    x = np.full_like(r, x0)
    for _ in range(transient):
        x = logistic(r, x)
    acc = np.zeros_like(r)
    for _ in range(n):
        x = logistic(r, x)
        deriv = np.abs(r * (1.0 - 2.0 * x))
        acc += np.log(np.maximum(deriv, 1e-300))
    return acc / n


def lyapunov_spectrum_map(f, df, r, n=20000, transient=2000, x0=0.3141592653589793):
    """Lyapunov exponent for an arbitrary 1-D map ``f(x, r)`` with derivative
    ``df(x, r)``. Vectorised over ``r``. See ``lyapunov_logistic`` for why the
    seed is generic rather than the critical point."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    x = np.full_like(r, x0)
    for _ in range(transient):
        x = f(x, r)
    acc = np.zeros_like(r)
    for _ in range(n):
        x = f(x, r)
        acc += np.log(np.maximum(np.abs(df(x, r)), 1e-300))
    return acc / n


def detect_period(r, x0=0.5, max_period=256, tol=1e-9, transient=20000):
    """Smallest p in [1, max_period] with |f^p(x) - x| < tol, or None.

    Uses x0=0.5 (the critical point) so that even-period superstable windows
    are found reliably. Returns None if no period is detected, which is the
    expected outcome in a genuinely chaotic band.
    """
    r = float(r)
    x = float(x0)
    for _ in range(transient):
        x = r * x * (1.0 - x)
    x0_attractor = x
    for p in range(1, max_period + 1):
        x = r * x * (1.0 - x)
        if abs(x - x0_attractor) < tol:
            return p
    return None


def period_orbit(r, period, x0=0.5, transient=20000, tol=1e-12, max_newton=50):
    """Refine one point of a period-``period`` orbit with Newton's method.

    Returns the orbit as an array of ``period`` points in iteration order.
    Raises RuntimeError if Newton does not converge, which signals that the
    requested periodic window does not exist at this ``r``.
    """
    r = float(r)
    x = float(x0)
    for _ in range(transient):
        x = r * x * (1.0 - x)

    def f_p(z):
        y = z
        for _ in range(period):
            y = r * y * (1.0 - y)
        return y

    def df_p(z):
        y = z
        d = 1.0
        for _ in range(period):
            d *= r * (1.0 - 2.0 * y)
            y = r * y * (1.0 - y)
        return d

    for _ in range(max_newton):
        g = f_p(x) - x
        dg = df_p(x) - 1.0
        if dg == 0.0:
            break
        step = g / dg
        x -= step
        if abs(step) < tol:
            break
    else:
        raise RuntimeError(f"Newton did not converge for r={r}, period={period}")

    if abs(f_p(x) - x) > 1e-8:
        raise RuntimeError(
            f"Newton returned a non-periodic point for r={r}, period={period}"
        )

    orbit = np.empty(period)
    y = x
    for i in range(period):
        orbit[i] = y
        y = r * y * (1.0 - y)
    return orbit
