# chaoslab

A small, reproducible numerical tour of **deterministic chaos** in Python.
Every experiment measures a number that has a published counterpart, so the
code does not just draw pretty pictures — it either reproduces the constants or
fails loudly.

- [Results](#results)
- [What it computes](#what-it-computes)
- [Quick start](#quick-start)
- [Methods, briefly](#methods-briefly)
- [Tests](#tests)
- [Reference values and sources](#reference-values-and-sources)
- [Licenses](#licenses)
- [Limitations](#limitations)
- [Files](#files)

Five libraries are used: **NumPy** (arrays), **SciPy** (root finding,
integration, k-d trees), **Matplotlib** (figures), **pandas** (result tables and
CSV), **pytest** (tests).

![Logistic map bifurcation diagram](outputs/bifurcation.png)

## Results

Measured by `python -m chaoslab all` (full table in
[`outputs/REPORT.md`](outputs/REPORT.md), machine-readable in
`outputs/measurements.csv`):

| quantity | measured | reference | abs. error |
|---|---|---|---|
| logistic map λ(r=4) | 0.693146564 | ln 2 = 0.693147181 | 6.2e-07 |
| Feigenbaum δ (period 2¹¹) | 4.669201378 | 4.669201609 | 2.3e-07 |
| Lorenz λ₁ | 0.896376 | 0.9056 | 9.2e-03 |
| Lorenz λ₂ | −5.0e-05 | 0.0 | 5.0e-05 |
| Lorenz λ₃ | −14.562993 | −14.5723 | 9.3e-03 |
| Lorenz Σλ | −13.666667 | −(σ+1+β) = −13.666667 | 1.2e-09 |
| Lorenz Kaplan–Yorke D | 2.061548 | 2.062 | 4.5e-04 |
| Hénon D₂ (correlation) | 1.206891 | 1.21 | 3.1e-03 |
| Hénon D₀ (box counting) | 1.272152 | 1.261 | 1.1e-02 |

All nine checks pass. The Lorenz spectrum is the slowest to converge: the
positive exponent at T=1200 is still ~1% below its asymptotic value, which is
visible in `outputs/lorenz.png` and is a genuine finite-time property, not a
bug. The exact identity `Σλ = trace J = −(σ+1+β)` holds to 10⁻⁹ and is the
strongest internal check in the project.

A separate, equation-free illustration in `outputs/divergence.png` tracks two
Lorenz trajectories initially 10⁻⁹ apart; their average separation rate over
one e-folding range is ≈ 0.87. That is deliberately **not** used as a pass/fail
check: a single pair measures a finite-time rate, and across an ensemble of
initial conditions it scatters by ±0.15, biased low on short windows. The
asymptotic exponent needs the long-time QR average.

## What it computes

| module | experiment |
|---|---|
| `chaoslab/maps.py` | logistic map iteration, bifurcation data, Lyapunov exponent λ(r), period detection, Newton-refined periodic orbits |
| `chaoslab/feigenbaum.py` | period-doubling cascade via superstable parameters, Feigenbaum δ |
| `chaoslab/flows.py` | Lorenz attractor, Benettin QR Lyapunov spectrum, Kaplan–Yorke dimension, trajectory-divergence rate |
| `chaoslab/fractals.py` | Hénon map, correlation dimension (k-d tree), box-counting dimension, Mandelbrot escape-time |
| `chaoslab/viz.py` | all figures (headless Agg backend) |
| `chaoslab/cli.py` | command line, report and CSV generation |

### Figures

| file | content |
|---|---|
| `outputs/bifurcation.png` | density view of the period-doubling cascade, r ∈ [2.4, 4] |
| `outputs/lyapunov.png` | λ(r); negative plateaus are periodic windows, positive is chaos |
| `outputs/feigenbaum.png` | δₙ → 4.669… and geometric shrinking of cascade gaps |
| `outputs/lorenz.png` | 3-D attractor and convergence of the three exponents |
| `outputs/divergence.png` | two nearby trajectories separating exponentially |
| `outputs/henon.png` | attractor, correlation integral and fitted slope |
| `outputs/mandelbrot.png` | escape-time rendering, 900 × 900, 200 iterations |

## Quick start

Requires Python ≥ 3.11 and a C-free install path (all dependencies have wheels).

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt

./.venv/bin/python -m pytest          # 24 tests
./.venv/bin/python -m chaoslab all    # figures + REPORT.md + CSV
```

or via `make`:

```bash
make test
make run
```

Individual experiments:

```bash
./.venv/bin/python -m chaoslab bifurcation
./.venv/bin/python -m chaoslab lyapunov
./.venv/bin/python -m chaoslab feigenbaum
./.venv/bin/python -m chaoslab lorenz
./.venv/bin/python -m chaoslab divergence
./.venv/bin/python -m chaoslab henon
./.venv/bin/python -m chaoslab mandelbrot
./.venv/bin/python -m chaoslab report   # rebuild REPORT.md from measurements.csv
```

`--outdir` changes the output directory (default `outputs/`).

## Methods, briefly

- **λ(r=4).** λ = ⟨log|f′(x)|⟩ over the orbit, with f′(x) = r(1−2x). At r=4 the
  map is conjugate to the tent map, so λ = ln 2 exactly. The seed must not be
  x₀ = 1/2: that orbit is 1/2 → 1 → 0 → 0, a repelling cycle reproduced exactly
  in floating point, which yields log 4 instead of log 2. This is why the code
  defaults to a generic seed (and why there is a regression test for it).
- **Feigenbaum δ.** Instead of solving for bifurcation points (multiplier = −1),
  the code finds *superstable* parameters, where the cycle passes through
  x = 1/2: roots of f_r^(2ⁿ)(1/2) − 1/2. These converge to the same δ and are
  numerically far better conditioned. The first sign change above rₙ₋₁ is
  bracketed on a dense grid and polished with Brent's method.
- **Lorenz spectrum.** The 3×3 tangent map is integrated with the trajectory;
  the frame is QR-orthonormalised every 0.2 time units and log|diag R| is
  accumulated (Benettin). Renormalisation is mandatory: without it the
  contracting direction underflows and the expanding one overflows.
- **Hénon dimensions.** D₂ from the slope of log C(r) vs log r, with C(r)
  computed by `scipy.spatial.cKDTree.count_neighbors` (ordered pairs minus the
  N self-pairs). D₀ from the number of occupied cells across 14 box sizes,
  discarding scales where the finite sample saturates.

## Tests

`pytest` covers the numerics that can silently drift:

- λ(4) = ln 2 and the critical-point seed trap;
- r₁ = 1 + √5 exactly for the superstable 2-cycle;
- δ convergence and monotone ordering of cascade gaps;
- Lorenz sum rule, sign structure, running-vs-final estimates;
- Hénon dimensions in range, monotonicity of C(r) and box counts;
- Mandelbrot interior/exterior behaviour;
- a regression test for the r/x pairing in the bifurcation histogram (a
  `np.repeat`/`np.tile` mix-up once produced vertical stripes while all other
  tests passed).

## Reference values and sources

- Feigenbaum, M. J. (1978). *Quantitative universality for a class of nonlinear
  transformations.* J. Stat. Phys. **19**, 25–52.
  δ = 4.669201609102990…
- Lorenz, E. N. (1963). *Deterministic nonperiodic flow.* J. Atmos. Sci. **20**,
  130–141.
- Sprott, J. C. (2003). *Chaos and Time-Series Analysis.* Oxford University
  Press. Canonical Lorenz spectrum (0.9056, 0, −14.5723); also
  <https://sprott.physics.wisc.edu/chaos/lorenzle.htm>.
- Hénon, M. (1976). *A two-dimensional mapping with a strange attractor.*
  Commun. Math. Phys. **50**, 69–77.
- Grassberger, P. & Procaccia, I. (1983). *Measuring the strangeness of strange
  attractors.* Physica D **9**, 189–208. Hénon D₂ ≈ 1.21.
- Russell, D. A., Hanson, J. D. & Ott, E. (1980). *Dimension of strange
  attractors.* Phys. Rev. Lett. **45**, 1175. Hénon capacity dimension
  1.261 ± 0.003.
- Li, T.-Y. & Yorke, J. A. (1975). *Period three implies chaos.* Amer. Math.
  Monthly **82**, 985–992.

The Feigenbaum and Lorenz constants were cross-checked against the sources
above; no external data sets are downloaded, all trajectories are generated
locally.

## Licenses

The project code is released under the **MIT License** (see [`LICENSE`](LICENSE)).
Its dependencies:

| library | license |
|---|---|
| NumPy | BSD-3-Clause |
| SciPy | BSD-3-Clause |
| Matplotlib | Matplotlib License (PSF-based, BSD-compatible) |
| pandas | BSD-3-Clause |
| pytest | MIT |

## Limitations

- Lyapunov exponents are asymptotic quantities; the Lorenz numbers are
  finite-time estimates (T = 1200) and are reported as such.
- Dimension estimates from a finite point cloud carry a known systematic bias;
  the Hénon D₂ value 1.21 is the classical estimate, while a later
  bias-corrected estimate is 1.25. Both are consistent with the measured 1.207
  within that estimator's spread.
- `make run` takes about 40–80 s depending on disk speed; most of it is
  figure rendering, not numerics.
- See [`IMPROVEMENTS.md`](IMPROVEMENTS.md) for deliberate omissions.

## Files

```
chaoslab/        package (maps, feigenbaum, flows, fractals, viz, cli)
tests/           pytest suite
outputs/         generated figures, REPORT.md, measurements.csv, cascade.csv
IMPROVEMENTS.md  known non-critical gaps
LICENSE          MIT license for this project's code
requirements.txt exact versions used
Makefile         venv / test / run / clean
```
