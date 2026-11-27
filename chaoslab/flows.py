"""Continuous-time chaotic flows and their Lyapunov spectra.

Lyapunov exponents are computed with Benettin's algorithm: the tangent map is
propagated alongside the trajectory, QR-orthonormalised every ``dt``, and the
logarithms of the diagonal of R are accumulated. Without the periodic
renormalisation the contracting directions underflow to zero and the expanding
ones overflow, so renormalisation is not an optimisation here but a
correctness requirement.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

# Classic Lorenz parameters.
LORENZ_SIGMA = 10.0
LORENZ_RHO = 28.0
LORENZ_BETA = 8.0 / 3.0


def lorenz_rhs(t, s, sigma=LORENZ_SIGMA, rho=LORENZ_RHO, beta=LORENZ_BETA):
    x, y, z = s
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]


def lorenz_jac(t, s, sigma=LORENZ_SIGMA, rho=LORENZ_RHO, beta=LORENZ_BETA):
    x, y, z = s
    return np.array(
        [
            [-sigma, sigma, 0.0],
            [rho - z, -1.0, -x],
            [y, x, -beta],
        ]
    )


def integrate(rhs, y0, t_end, n_points=5000, params=(), rtol=1e-9, atol=1e-11):
    """Integrate an autonomous ODE and return (t, y) on an even grid."""
    if t_end <= 0:
        raise ValueError("t_end must be positive")
    t_eval = np.linspace(0.0, t_end, n_points)
    sol = solve_ivp(
        rhs,
        (0.0, t_end),
        np.asarray(y0, dtype=float),
        t_eval=t_eval,
        args=params,
        method="DOP853",
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"integration failed: {sol.message}")
    return sol.t, sol.y.T


def lyapunov_spectrum(
    rhs,
    jac,
    y0,
    t_end=60.0,
    dt=0.1,
    params=(),
    rtol=1e-9,
    atol=1e-11,
    return_history=False,
):
    """Full Lyapunov spectrum of an autonomous ODE via Benettin + QR.

    Parameters
    ----------
    rhs, jac : callables ``(t, y, *params) -> array``
        Right-hand side and its Jacobian.
    y0 : array_like
        Initial state, shape (n,).
    t_end, dt : float
        Total integration time and renormalisation interval.
    params : tuple
        Extra arguments passed to ``rhs``/``jac``.
    return_history : bool
        If True, also return the running estimates at every renormalisation
        step, shape (n_steps, n); useful to show convergence and to detect an
        integration that has not yet settled.

    Returns
    -------
    ndarray, shape (n,)
        Exponents in descending order, in units of 1/time.
    ndarray, shape (n_steps, n), optional
        Running estimates, only if ``return_history`` is True.
    """
    y = np.asarray(y0, dtype=float).copy()
    n = y.size
    if dt <= 0 or t_end <= 0:
        raise ValueError("dt and t_end must be positive")
    n_steps = int(round(t_end / dt))
    if n_steps < 1:
        raise ValueError("t_end must be at least dt")

    q = np.eye(n)
    acc = np.zeros(n)
    history = np.empty((n_steps, n), dtype=float) if return_history else None

    def augmented(t, s):
        state = s[:n]
        mat = s[n:].reshape(n, n)
        dstate = np.asarray(rhs(t, state, *params), dtype=float)
        dmat = np.asarray(jac(t, state, *params), dtype=float) @ mat
        return np.concatenate([dstate, dmat.ravel()])

    for step in range(n_steps):
        s0 = np.concatenate([y, q.ravel()])
        sol = solve_ivp(
            augmented,
            (0.0, dt),
            s0,
            method="DOP853",
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"tangent integration failed: {sol.message}")
        y = sol.y[:n, -1]
        m = sol.y[n:, -1].reshape(n, n)
        q, r = np.linalg.qr(m)
        # Fix the sign so Q evolves continuously; exponents use |diag R|.
        signs = np.sign(np.diag(r))
        signs[signs == 0.0] = 1.0
        q = q * signs
        acc += np.log(np.abs(np.diag(r)))
        if history is not None:
            history[step] = acc / ((step + 1) * dt)

    if return_history:
        return acc / (n_steps * dt), history
    return acc / (n_steps * dt)


def divergence_rate(
    rhs,
    y0,
    epsilon=1e-9,
    t_end=40.0,
    n_points=4001,
    fit_low=1e-6,
    fit_high=1.0,
    rtol=1e-12,
    atol=1e-14,
):
    """Estimate the maximal Lyapunov exponent from two nearby trajectories.

    This is deliberately independent of ``lyapunov_spectrum``: it integrates
    no tangent equations, only two solutions separated by ``epsilon`` along the
    first coordinate. In the exponential regime |δy(t)| ≈ ε e^{λ₁ t}, so a
    straight line on a log plot gives λ₁. The fit window excludes the initial
    transient (separation still smaller than ``fit_low``) and the saturated
    regime (separation comparable to the attractor, ``fit_high``).

    Returns
    -------
    slope, intercept : float
        Fit of ln|δy| = slope * t + intercept.
    t, distance : ndarray
    mask : ndarray of bool
        Points inside the fit window.
    """
    y0 = np.asarray(y0, dtype=float)
    direction = np.zeros_like(y0)
    direction[0] = 1.0
    t_eval = np.linspace(0.0, t_end, n_points)
    a = solve_ivp(
        rhs, (0.0, t_end), y0, t_eval=t_eval, method="DOP853",
        rtol=rtol, atol=atol,
    )
    b = solve_ivp(
        rhs, (0.0, t_end), y0 + epsilon * direction, t_eval=t_eval,
        method="DOP853", rtol=rtol, atol=atol,
    )
    if not (a.success and b.success):
        raise RuntimeError("divergence integration failed")
    distance = np.linalg.norm(a.y - b.y, axis=0)
    mask = (distance > fit_low) & (distance < fit_high)
    if mask.sum() < 10:
        raise RuntimeError("too few points in the exponential regime")
    slope, intercept = np.polyfit(t_eval[mask], np.log(distance[mask]), 1)
    return float(slope), float(intercept), t_eval, distance, mask


def kaplan_yorke_dimension(exponents):
    """Kaplan-Yorke (Lyapunov) dimension of an attractor.

    D_KY = j + sum_{i<=j} lambda_i / |lambda_{j+1}|, where j is the largest
    index with a non-negative cumulative sum. Returns 0.0 for a stable fixed
    point and n for a fully expanding system.
    """
    lam = np.sort(np.asarray(exponents, dtype=float))[::-1]
    cumulative = np.cumsum(lam)
    if cumulative[0] < 0:
        return 0.0
    j = int(np.max(np.nonzero(cumulative >= 0)[0]))  # 0-based last non-negative
    if j + 1 == lam.size:
        return float(lam.size)
    return float(j + 1 + cumulative[j] / abs(lam[j + 1]))
