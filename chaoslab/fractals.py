"""Fractal geometry: Hénon attractor, correlation dimension, Mandelbrot set.

Two independent dimension estimators are provided for the same point cloud:

* correlation dimension D2 (Grassberger-Procaccia) via a k-d tree,
* box-counting dimension D0 via occupancy of a regular grid.

Agreement between D0 and D2 is itself a useful sanity check: both should be
close to 1.2 for the classic Hénon attractor (a=1.4, b=0.3).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def henon(n=40000, a=1.4, b=0.3, transient=2000, x0=0.0, y0=0.0):
    """Iterate the Hénon map and return the last ``n`` points, shape (n, 2)."""
    if n < 1:
        raise ValueError("n must be positive")
    x, y = float(x0), float(y0)
    for _ in range(transient):
        x, y = 1.0 - a * x * x + y, b * x
    out = np.empty((n, 2), dtype=float)
    for i in range(n):
        x, y = 1.0 - a * x * x + y, b * x
        out[i, 0] = x
        out[i, 1] = y
    return out


def correlation_integral(points, radii):
    """C(r) = fraction of ordered pairs with distance <= r, for each r.

    ``cKDTree.count_neighbors(tree, tree, r)`` counts every ordered pair
    (i, j), including i == j, so the self-pairs are subtracted explicitly.
    """
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n < 2:
        raise ValueError("need at least two points")
    tree = cKDTree(points)
    counts = np.array([tree.count_neighbors(tree, float(r)) for r in radii])
    return (counts - n) / (n * (n - 1))


def correlation_dimension(points, n_radii=40, c_low=1e-3, c_high=0.1):
    """Estimate D2 from the slope of log C(r) vs log r.

    The fit uses only the scaling window c_low <= C(r) <= c_high, where the
    power law holds; at very small r the estimate is dominated by the finite
    sample size, at very large r by the attractor's outer scale.

    Returns
    -------
    d2 : float
    radii, c_r : ndarray
        The full curve, for plotting and inspection.
    fit_mask : ndarray of bool
        Which radii entered the fit.
    """
    points = np.asarray(points, dtype=float)
    tree = cKDTree(points)
    nn, _ = tree.query(points, k=2)
    r_min = 0.5 * np.percentile(nn[:, 1], 1.0)
    r_max = 0.5 * np.max(np.ptp(points, axis=0))
    if not (0 < r_min < r_max):
        raise ValueError("degenerate point cloud")
    radii = np.logspace(np.log10(r_min), np.log10(r_max), n_radii)
    c_r = correlation_integral(points, radii)

    mask = (c_r >= c_low) & (c_r <= c_high)
    if mask.sum() < 3:
        raise RuntimeError("too few points in the scaling window; adjust c_low/c_high")
    slope, _ = np.polyfit(np.log(radii[mask]), np.log(c_r[mask]), 1)
    return float(slope), radii, c_r, mask


def box_counting_dimension(points, n_scales=14):
    """Box-counting dimension D0 of a finite point set.

    For each box size eps, N(eps) is the number of occupied cells. D0 is the
    slope of log N(eps) vs log(1/eps) over the scales between the sample
    spacing and the attractor size. Smallest scales are clipped where every
    point sits alone in its own box (N saturates at the number of points).
    """
    points = np.asarray(points, dtype=float)
    lo = points.min(axis=0)
    span = float(np.max(np.ptp(points, axis=0)))
    shifted = points - lo

    scales = span * np.logspace(np.log10(0.5), np.log10(1.0 / 512.0), n_scales)
    counts = []
    for eps in scales:
        cells = np.floor(shifted / eps).astype(np.int64)
        # Unique rows of cell indices = occupied boxes.
        counts.append(len(np.unique(cells, axis=0)))
    counts = np.array(counts, dtype=float)

    keep = counts < 0.5 * len(points)  # drop the saturating small scales
    if keep.sum() < 3:
        raise RuntimeError("not enough scaling range for box counting")
    slope, _ = np.polyfit(np.log(1.0 / scales[keep]), np.log(counts[keep]), 1)
    return float(slope), scales, counts, keep


def mandelbrot(
    x_min=-2.1,
    x_max=0.7,
    y_min=-1.25,
    y_max=1.25,
    width=1200,
    height=1200,
    max_iter=250,
    escape_radius=2.0,
):
    """Escape-time iteration count for the Mandelbrot set.

    Returns
    -------
    extent : tuple
        (x_min, x_max, y_min, y_max) for ``imshow``.
    counts : ndarray, shape (height, width)
        Iterations survived; ``max_iter`` marks points that never escaped.
    """
    xs = np.linspace(x_min, x_max, width)
    ys = np.linspace(y_min, y_max, height)
    c = xs[np.newaxis, :] + 1j * ys[:, np.newaxis]
    z = np.zeros_like(c)
    counts = np.zeros(c.shape, dtype=np.int32)
    alive = np.ones(c.shape, dtype=bool)

    for i in range(max_iter):
        z[alive] = z[alive] ** 2 + c[alive]
        escaped = alive & (np.abs(z) > escape_radius)
        counts[escaped] = i
        alive &= ~escaped
        if not alive.any():
            break
    counts[alive] = max_iter
    return (x_min, x_max, y_min, y_max), counts
