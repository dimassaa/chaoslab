"""Figure generation. All functions take data and a path, and touch no globals."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: the CLI must work over SSH / in CI

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

DARK = "#0b0b12"


def bifurcation_histogram(r, points, x_bins=800):
    """2-D density of (r, x) samples, with an explicit extent.

    Kept separate from the plotting code so the r/x pairing can be unit-tested:
    ``points.ravel()`` is row-major (all r for sample 0, then sample 1, ...),
    so ``r`` must be **tiled**, not repeated. Using ``np.repeat`` silently
    pairs each parameter with its neighbour's orbit and destroys the diagram.
    """
    r = np.asarray(r, dtype=float)
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != r.size:
        raise ValueError("points must have shape (samples, len(r))")
    hist, _, yedges = np.histogram2d(
        np.tile(r, points.shape[0]),
        points.ravel(),
        bins=(r.size, x_bins),
        range=[[r[0], r[-1]], [0.0, 1.0]],
    )
    return hist, (r[0], r[-1], yedges[0], yedges[-1])


def plot_bifurcation(r, points, path, title="Logistic map bifurcation diagram"):
    """Density view: a 2-D histogram of (r, x) avoids drawing 10^6 markers.

    The number of r-bins equals the number of sampled parameters on purpose:
    with more bins than samples, every other column would be empty and the
    figure would show spurious vertical stripes.
    """
    hist, extent = bifurcation_histogram(r, points)
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.imshow(
        np.log1p(hist.T),
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="inferno",
    )
    ax.set_xlabel("r")
    ax.set_ylabel("x")
    ax.set_title(title)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_lyapunov(r, lam, path, reference_r=4.0, reference_value=np.log(2.0)):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(r, lam, lw=0.5, color="#1f77b4")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.scatter(
        [reference_r],
        [reference_value],
        color="crimson",
        zorder=5,
        s=35,
        label=f"$\\lambda(4)=\\ln 2={reference_value:.6f}$",
    )
    ax.set_xlabel("r")
    ax.set_ylabel(r"$\lambda(r)$")
    ax.set_title("Lyapunov exponent of the logistic map")
    ax.set_ylim(-1.2, 0.9)
    ax.legend(loc="lower left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_feigenbaum(rs, deltas, delta_ref, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.plot(np.arange(len(deltas)) + 2, deltas, "o-", label=r"$\delta_n$ estimate")
    ax1.axhline(delta_ref, color="crimson", ls="--", label=rf"$\delta={delta_ref:.9f}$")
    ax1.set_xlabel("cascade level n")
    ax1.set_ylabel(r"$\delta_n$")
    ax1.set_title("Convergence to the Feigenbaum constant")
    ax1.legend()

    periods = 2 ** np.arange(len(rs))
    ax2.semilogy(periods, rs[-1] - rs, "s-")
    ax2.set_xlabel("period $2^n$")
    ax2.set_ylabel(r"$r_\infty - r_n$")
    ax2.set_title("Parameter gaps shrink geometrically")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_lorenz(t, xyz, spectrum, history, hist_t_end, path):
    fig = plt.figure(figsize=(12, 5.2))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], lw=0.4, color="#2a9d8f")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("z")
    ax1.set_title("Lorenz attractor ($\\sigma=10, \\rho=28, \\beta=8/3$)")

    ax2 = fig.add_subplot(1, 2, 2)
    t_hist = np.linspace(0.0, hist_t_end, history.shape[0])
    for i in range(history.shape[1]):
        ax2.plot(t_hist, history[:, i], lw=1.0, label=rf"$\lambda_{i + 1}$")
    for i, val in enumerate(spectrum):
        ax2.axhline(val, ls=":", lw=0.8)
        ax2.annotate(
            f"{val:.3f}",
            xy=(t_hist[-1], val),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8,
            va="center",
        )
    ax2.set_xlabel("time")
    ax2.set_ylabel("running exponent estimate")
    ax2.set_title("Benettin QR estimates converge")
    # The first few steps carry a huge transient (the initial tangent frame is
    # arbitrary); clip it so the actual convergence remains readable.
    ax2.set_ylim(-15.5, 1.5)
    ax2.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_henon(points, radii, c_r, mask, d2, d0, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ax1.scatter(points[:, 0], points[:, 1], s=0.8, alpha=0.45, color="#6a4c93", lw=0)
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_title(f"Hénon attractor (D$_0$ ≈ {d0:.2f}, D$_2$ ≈ {d2:.2f})")

    ax2.loglog(radii, c_r, "o", ms=3, label="C(r)")
    slope, intercept = np.polyfit(np.log(radii[mask]), np.log(c_r[mask]), 1)
    fit_r = radii[mask]
    ax2.loglog(fit_r, np.exp(intercept) * fit_r**slope, "r-", lw=1.5,
               label=f"fit slope = {slope:.3f}")
    ax2.set_xlabel("r")
    ax2.set_ylabel("C(r)")
    ax2.set_title("Correlation integral")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_divergence(t, distance, mask, slope, intercept, epsilon, path):
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.semilogy(t, distance, lw=1.0, color="#264653", label=f"|δy(t)|, ε = {epsilon:g}")
    ax.semilogy(
        t[mask],
        np.exp(intercept + slope * t[mask]),
        "r--",
        lw=1.5,
        label=f"fit slope = {slope:.3f}",
    )
    ax.axhline(epsilon, color="gray", ls=":", lw=0.8)
    ax.axhline(1.0, color="gray", ls=":", lw=0.8)
    ax.text(1.0, 1.5, "attractor scale", fontsize=8, color="#555555")
    ax.set_ylim(0.8 * epsilon, 50.0)
    ax.set_xlabel("time")
    ax.set_ylabel("separation")
    ax.set_title("Sensitivity to initial conditions: |δy| grows like $e^{\\lambda_1 t}$")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_mandelbrot(counts, extent, path):
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.imshow(
        counts,
        extent=extent,
        origin="lower",
        cmap="twilight_shifted",
        interpolation="nearest",
    )
    ax.set_xlabel("Re(c)")
    ax.set_ylabel("Im(c)")
    ax.set_title("Mandelbrot set (escape-time, 250 iterations)")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
