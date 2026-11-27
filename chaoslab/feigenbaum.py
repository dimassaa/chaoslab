"""Feigenbaum period-doubling cascade for the logistic map.

The cascade is located through *superstable* parameters: values of r for which
the critical point x=1/2 belongs to the attracting cycle. Between two
consecutive superstable parameters of period 2^n and 2^(n+1) the cycle doubles,
and the ratios of successive parameter gaps converge to the Feigenbaum
constant delta = 4.669201609102990...

Using superstable points (instead of bifurcation points, where the multiplier
equals -1) avoids evaluating a derivative of a high iterate and is numerically
much better conditioned: the equation is simply f_r^(2^n)(1/2) - 1/2 = 0,
whose root is also a critical point of the map, hence isolated and repelling
root-finding errors.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

# Accumulation point of the period-doubling cascade for the logistic map.
R_INFINITY = 3.569945671870944


def superstable_parameters(levels=10, scan=20000):
    """Return [r_0, r_1, ..., r_levels] superstable parameters of period 2^n.

    r_0 = 2 is the superstable fixed point of period 1. Each subsequent r_n is
    the first root of f_r^(2^n)(1/2) - 1/2 above r_(n-1), found by scanning a
    dense grid for a sign change and polishing with Brent's method.

    Parameters
    ----------
    levels : int
        Highest period exponent; the last returned period is 2**levels.
    scan : int
        Number of grid points used to bracket each root. The grid must be
        dense enough to separate consecutive cascade windows; 20k is ample
        for levels up to ~10.
    """
    if levels < 1:
        raise ValueError("levels must be >= 1")
    if scan < 10:
        raise ValueError("scan must be >= 10")

    rs = [2.0]
    for n in range(1, levels + 1):
        period = 2**n
        lo = rs[-1] + 1e-13
        hi = R_INFINITY - 1e-10
        grid = np.linspace(lo, hi, scan)
        vals = _iterate_scalar_grid(grid, period) - 0.5

        changes = np.nonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
        if changes.size == 0:
            raise RuntimeError(
                f"no superstable root found for period {period}; increase scan"
            )
        a = grid[changes[0]]
        b = grid[changes[0] + 1]

        def h(r):
            return float(_iterate_scalar_grid(np.array([r]), period)[0]) - 0.5

        root = brentq(h, a, b, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=200)
        rs.append(root)
    return np.array(rs)


def _iterate_scalar_grid(r, n):
    """Iterate the logistic map n times starting from x=1/2, vectorised in r."""
    x = np.full_like(np.asarray(r, dtype=float), 0.5)
    rr = np.asarray(r, dtype=float)
    for _ in range(n):
        x = rr * x * (1.0 - x)
    return x


def feigenbaum_deltas(rs):
    """Successive estimates delta_n = (r_(n-1)-r_(n-2))/(r_n-r_(n-1))."""
    rs = np.asarray(rs, dtype=float)
    if rs.size < 3:
        raise ValueError("need at least three parameters")
    return (rs[1:-1] - rs[:-2]) / (rs[2:] - rs[1:-1])
