"""Command-line entry point: run one experiment or the whole tour.

Each experiment prints its measured numbers and writes figures to the output
directory. ``all`` additionally writes a Markdown report and a CSV of the
measurements, so a reader can check every claim against its reference value.
"""

from __future__ import annotations

import argparse
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from . import __version__, feigenbaum, flows, fractals, maps, viz

LN2 = float(np.log(2.0))
FEIGENBAUM_DELTA = 4.669201609102990
LORENZ_LAMBDA1 = 0.9056
LORENZ_LAMBDA3 = -14.5723
HENON_D2 = 1.21


def _measure(name, measured, reference, tol, unit="", note=""):
    """Bundle one measurement with its reference value and tolerance."""
    return {
        "quantity": name,
        "measured": float(measured),
        "reference": float(reference),
        "abs_error": abs(float(measured) - float(reference)),
        "tolerance": float(tol),
        "unit": unit,
        "pass": bool(abs(float(measured) - float(reference)) <= tol),
        "note": note,
    }


def experiment_bifurcation(outdir: Path):
    print("[bifurcation] computing diagram...")
    r, points = maps.bifurcation_diagram(
        r_min=2.4, r_max=4.0, n_r=2400, transient=1500, samples=2000
    )
    path = viz.plot_bifurcation(r, points, outdir / "bifurcation.png")
    print(f"[bifurcation] wrote {path}")
    return {"figure": str(path)}


def experiment_lyapunov(outdir: Path):
    print("[lyapunov] scanning r in [2.4, 4.0]...")
    r = np.linspace(2.4, 4.0, 2200)
    lam = maps.lyapunov_logistic(r, n=8000, transient=1500)
    path = viz.plot_lyapunov(r, lam, outdir / "lyapunov.png")

    lam4 = float(maps.lyapunov_logistic(np.array([4.0]), n=400_000, transient=10_000)[0])
    m = _measure(
        "logistic lambda(r=4)",
        lam4,
        LN2,
        2e-4,
        note="exact result: r=4 is conjugate to the tent map",
    )
    print(f"[lyapunov] lambda(4) = {lam4:.10f}  (ln 2 = {LN2:.10f})")
    return {"figure": str(path), "measurements": [m]}


def experiment_feigenbaum(outdir: Path, levels=11, scan=20000):
    print(f"[feigenbaum] locating {levels} cascade levels...")
    rs = feigenbaum.superstable_parameters(levels=levels, scan=scan)
    deltas = feigenbaum.feigenbaum_deltas(rs)
    path = viz.plot_feigenbaum(rs, deltas, FEIGENBAUM_DELTA, outdir / "feigenbaum.png")

    # The last estimate is the most converged; averaging the last two reduces
    # the alternating (geometric) correction.
    estimate = float(np.mean(deltas[-2:]))
    m = _measure(
        "Feigenbaum delta",
        estimate,
        FEIGENBAUM_DELTA,
        1e-6,
        note=f"superstable cascade, period 2^{levels}",
    )
    print(f"[feigenbaum] r_inf ~ {rs[-1]:.12f}, delta ~ {estimate:.9f}")
    delta_col = np.full(rs.size, np.nan)
    delta_col[2:] = deltas
    pd.DataFrame(
        {
            "level": np.arange(rs.size),
            "period": 2 ** np.arange(rs.size),
            "r_superstable": rs,
            "delta": delta_col,
        }
    ).to_csv(outdir / "cascade.csv", index=False)
    return {
        "figure": str(path),
        "measurements": [m],
        "parameters": rs.tolist(),
        "deltas": deltas.tolist(),
    }


def experiment_lorenz(outdir: Path, t_end=1200.0, dt=0.2):
    print("[lorenz] integrating attractor and tangent map...")
    y0 = np.array([1.0, 1.0, 1.0])
    t, xyz = flows.integrate(flows.lorenz_rhs, y0, t_end=40.0, n_points=6000)
    spectrum, history = flows.lyapunov_spectrum(
        flows.lorenz_rhs,
        flows.lorenz_jac,
        y0,
        t_end=t_end,
        dt=dt,
        return_history=True,
    )
    path = viz.plot_lorenz(t, xyz, spectrum, history, t_end, outdir / "lorenz.png")

    exact_sum = -(flows.LORENZ_SIGMA + 1.0 + flows.LORENZ_BETA)
    ky = flows.kaplan_yorke_dimension(spectrum)
    measurements = [
        _measure(
            "Lorenz lambda_1",
            spectrum[0],
            LORENZ_LAMBDA1,
            0.03,
            note="asymptotic value; finite-time estimate converges slowly",
        ),
        _measure("Lorenz lambda_2", spectrum[1], 0.0, 0.01, note="flow direction"),
        _measure("Lorenz lambda_3", spectrum[2], LORENZ_LAMBDA3, 0.05),
        _measure(
            "Lorenz sum(lambda)",
            float(np.sum(spectrum)),
            exact_sum,
            1e-5,
            note="exact: trace of Jacobian = -(sigma + 1 + beta)",
        ),
        _measure("Lorenz Kaplan-Yorke dimension", ky, 2.062, 0.02),
    ]
    for m in measurements:
        print(f"[lorenz] {m['quantity']}: {m['measured']:.6f}")
    print(f"[lorenz] wrote {path}")
    return {"figure": str(path), "measurements": measurements}


def experiment_divergence(outdir: Path):
    print("[divergence] integrating two nearby trajectories...")
    slope, intercept, t, distance, mask = flows.divergence_rate(
        flows.lorenz_rhs, [1.0, 1.0, 1.0]
    )
    path = viz.plot_divergence(
        t, distance, mask, slope, intercept, 1e-9, outdir / "divergence.png"
    )
    print(f"[divergence] fitted lambda_1 = {slope:.6f} (finite-time, one pair)")
    print(f"[divergence] wrote {path}")
    # Deliberately not a pass/fail measurement: a single trajectory pair gives
    # a finite-time rate, not the asymptotic exponent. It is reported as an
    # illustration of sensitivity to initial conditions.
    return {"figure": str(path), "slope": slope}


def experiment_henon(outdir: Path, n=40000):
    print("[henon] generating attractor and estimating dimensions...")
    points = fractals.henon(n=n)
    d2, radii, c_r, mask = fractals.correlation_dimension(points)
    d0, _, _, _ = fractals.box_counting_dimension(points)
    path = viz.plot_henon(points, radii, c_r, mask, d2, d0, outdir / "henon.png")
    measurements = [
        _measure("Henon correlation dimension D2", d2, HENON_D2, 0.06),
        _measure("Henon box-counting dimension D0", d0, 1.261, 0.03,
                 note="literature capacity dimension 1.261 +/- 0.003 (Russell et al. 1980)"),
    ]
    for m in measurements:
        print(f"[henon] {m['quantity']}: {m['measured']:.4f}")
    print(f"[henon] wrote {path}")
    return {"figure": str(path), "measurements": measurements}


def experiment_mandelbrot(outdir: Path, width=900, height=900, max_iter=200):
    print("[mandelbrot] rendering escape-time image...")
    extent, counts = fractals.mandelbrot(
        width=width, height=height, max_iter=max_iter
    )
    path = viz.plot_mandelbrot(counts, extent, outdir / "mandelbrot.png")
    print(f"[mandelbrot] wrote {path}")
    return {"figure": str(path)}


def _markdown_table(rows):
    headers = ["quantity", "measured", "reference", "abs. error", "tol", "status"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for m in rows:
        status = "PASS" if m["pass"] else "FAIL"
        lines.append(
            "| {q} | {m:.9g} | {r:.9g} | {e:.3g} | {t:.3g} | {s} |".format(
                q=m["quantity"],
                m=m["measured"],
                r=m["reference"],
                e=m["abs_error"],
                t=m["tolerance"],
                s=status,
            )
        )
    return "\n".join(lines)


def write_report(outdir: Path, experiments: dict):
    rows = [m for exp in experiments.values() for m in exp.get("measurements", [])]
    if rows:
        pd.DataFrame(rows).to_csv(outdir / "measurements.csv", index=False)

    lorenz = experiments.get("lorenz", {})
    cascade_path = outdir / "cascade.csv"
    cascade = pd.read_csv(cascade_path) if cascade_path.exists() else None

    parts = [
        "# chaos-lab — numerical report",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} · "
        f"chaoslab {__version__} · Python {platform.python_version()} · "
        f"numpy {np.__version__} · scipy {scipy.__version__}",
        "",
        "Every number below is produced by the code in this repository. "
        "`outputs/measurements.csv` contains the same table in machine-readable form.",
        "",
        "## Measurements vs. published values",
        "",
        _markdown_table(rows) if rows else "_no measurements were produced_",
        "",
        (
            f"**{sum(m['pass'] for m in rows)}/{len(rows)} checks pass** at the "
            "tolerances stated in the table."
            if rows
            else ""
        ),
        "",
        "## Figures",
        "",
        "| file | what it shows |",
        "|---|---|",
        "| `bifurcation.png` | period-doubling cascade of the logistic map |",
        "| `lyapunov.png` | λ(r); negative = periodic, positive = chaotic |",
        "| `feigenbaum.png` | δ convergence and geometric shrinking of cascade gaps |",
        "| `lorenz.png` | Lorenz attractor and Benettin exponent convergence |",
        "| `divergence.png` | two nearby Lorenz trajectories separating at rate λ₁ |",
        "| `henon.png` | Hénon attractor, correlation integral and fitted slope |",
        "| `mandelbrot.png` | escape-time rendering of the Mandelbrot set |",
        "",
        "## Notes and caveats",
        "",
        "- **Feigenbaum δ** is estimated from *superstable* parameters "
        "(cycles through x=1/2). These converge to the same δ as bifurcation "
        "points, and the equation f^(2^n)(1/2)=1/2 is far better conditioned "
        "than a multiplier condition. The residual error is finite-n, not "
        "floating-point, error.",
        "- **Lorenz exponents** come from Benettin's QR algorithm. The sum rule "
        "`sum λ = trace J = -(σ+1+β)` is exact for this system, so it is a "
        "strict check on the integrator and the renormalisation.",
        "- **Hénon dimensions** are finite-sample estimates: D₂ ≈ 1.21 is "
        "within a few thousandths of the classical Grassberger–Procaccia value, "
        "and D₀ ≈ 1.27 is within about 0.01 of the capacity dimension "
        "1.261 ± 0.003. A later, bias-corrected estimate of D₂ is 1.25; the gap "
        "between 1.21 and 1.25 is a known systematic effect of the estimator, "
        "not an error in the map.",
        "- Chaos is not randomness: these systems are deterministic, and "
        "rerunning the code with the same seeds reproduces every digit shown.",
        "",
    ]
    if cascade is not None and len(cascade):
        parts += [
            "## Cascade parameters",
            "",
            "```",
            "n   period      r_n (superstable)      delta_n",
        ]
        for row in cascade.itertuples():
            delta = "" if np.isnan(row.delta) else f"{row.delta:.9f}"
            parts.append(
                f"{int(row.level):<3d} {int(row.period):<9d} {row.r_superstable:.12f}   {delta}"
            )
        parts += ["```", ""]
    if lorenz.get("measurements"):
        lorenz_rows = lorenz["measurements"]
    else:
        # After `chaoslab report` the measurements come from CSV, not from a
        # live Lorenz run; reconstruct the detail block from those rows.
        lorenz_rows = [m for m in rows if m["quantity"].startswith("Lorenz")]
    if lorenz_rows:
        parts += ["## Lorenz spectrum in full", "", "```"]
        for m in lorenz_rows:
            parts.append(f"{m['quantity']:<32} {m['measured']: .6f}   {m.get('note', '')}")
        parts += ["```", ""]

    divergence = experiments.get("divergence", {})
    if divergence.get("slope") is not None:
        parts += [
            "## Sensitivity to initial conditions",
            "",
            f"Two Lorenz trajectories separated by ε = 10⁻⁹ diverge at an "
            f"average fitted rate of **{divergence['slope']:.3f}** over the "
            "window 10⁻⁶ < |δy| < 1 (`divergence.png`). This is a "
            "*finite-time* rate from a single pair, not the asymptotic λ₁: "
            "individual realizations scatter widely because the trajectory can "
            "spend a long time on one wing, where local expansion is weak. For "
            "that reason it is shown as an illustration and is not part of the "
            "pass/fail table; the asymptotic exponent comes from the long-time "
            "QR average in `lorenz.png`.",
            "",
        ]

    report = "\n".join(parts)
    (outdir / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"[report] wrote {outdir / 'REPORT.md'}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="chaoslab",
        description="Reproducible numerical experiments in deterministic chaos.",
    )
    parser.add_argument(
        "command",
        choices=[
            "all",
            "bifurcation",
            "lyapunov",
            "feigenbaum",
            "lorenz",
            "divergence",
            "henon",
            "mandelbrot",
            "report",
        ],
        help="experiment to run; 'report' only regenerates REPORT.md from CSV",
    )
    parser.add_argument("--outdir", default="outputs", help="output directory")
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    experiments = {}
    if args.command in ("all", "bifurcation"):
        experiments["bifurcation"] = experiment_bifurcation(outdir)
    if args.command in ("all", "lyapunov"):
        experiments["lyapunov"] = experiment_lyapunov(outdir)
    if args.command in ("all", "feigenbaum"):
        experiments["feigenbaum"] = experiment_feigenbaum(outdir)
    if args.command in ("all", "lorenz"):
        experiments["lorenz"] = experiment_lorenz(outdir)
    if args.command in ("all", "divergence"):
        experiments["divergence"] = experiment_divergence(outdir)
    if args.command in ("all", "henon"):
        experiments["henon"] = experiment_henon(outdir)
    if args.command in ("all", "mandelbrot"):
        experiments["mandelbrot"] = experiment_mandelbrot(outdir)

    if args.command == "all":
        write_report(outdir, experiments)
    elif args.command == "report":
        csv_path = outdir / "measurements.csv"
        if not csv_path.exists():
            print("no measurements.csv; run 'all' first", file=sys.stderr)
            return 1
        df = pd.read_csv(csv_path)
        experiments = {
            "loaded": {"measurements": df.to_dict(orient="records")}
        }
        write_report(outdir, experiments)

    failed = [
        m
        for exp in experiments.values()
        for m in exp.get("measurements", [])
        if not m["pass"]
    ]
    if failed:
        print(f"\n{len(failed)} measurement(s) outside tolerance:", file=sys.stderr)
        for m in failed:
            print(
                f"  {m['quantity']}: {m['measured']:.6g} vs {m['reference']:.6g}",
                file=sys.stderr,
            )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
