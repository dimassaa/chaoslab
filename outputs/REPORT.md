# chaos-lab — numerical report

Generated 2026-11-27T06:04:14+00:00 · chaoslab 0.1.0 · Python 3.14.9 · numpy 2.5.5 · scipy 1.18.1

Every number below is produced by the code in this repository. `outputs/measurements.csv` contains the same table in machine-readable form.

## Measurements vs. published values

| quantity | measured | reference | abs. error | tol | status |
|---|---|---|---|---|---|
| logistic lambda(r=4) | 0.693146564 | 0.693147181 | 6.17e-07 | 0.0002 | PASS |
| Feigenbaum delta | 4.66920138 | 4.66920161 | 2.32e-07 | 1e-06 | PASS |
| Lorenz lambda_1 | 0.896376177 | 0.9056 | 0.00922 | 0.03 | PASS |
| Lorenz lambda_2 | -5.02905708e-05 | 0 | 5.03e-05 | 0.01 | PASS |
| Lorenz lambda_3 | -14.5629926 | -14.5723 | 0.00931 | 0.05 | PASS |
| Lorenz sum(lambda) | -13.6666667 | -13.6666667 | 1.21e-09 | 1e-05 | PASS |
| Lorenz Kaplan-Yorke dimension | 2.06154819 | 2.062 | 0.000452 | 0.02 | PASS |
| Henon correlation dimension D2 | 1.20689149 | 1.21 | 0.00311 | 0.06 | PASS |
| Henon box-counting dimension D0 | 1.27215245 | 1.261 | 0.0112 | 0.03 | PASS |

**9/9 checks pass** at the tolerances stated in the table.

## Figures

| file | what it shows |
|---|---|
| `bifurcation.png` | period-doubling cascade of the logistic map |
| `lyapunov.png` | λ(r); negative = periodic, positive = chaotic |
| `feigenbaum.png` | δ convergence and geometric shrinking of cascade gaps |
| `lorenz.png` | Lorenz attractor and Benettin exponent convergence |
| `divergence.png` | two nearby Lorenz trajectories separating at rate λ₁ |
| `henon.png` | Hénon attractor, correlation integral and fitted slope |
| `mandelbrot.png` | escape-time rendering of the Mandelbrot set |

## Notes and caveats

- **Feigenbaum δ** is estimated from *superstable* parameters (cycles through x=1/2). These converge to the same δ as bifurcation points, and the equation f^(2^n)(1/2)=1/2 is far better conditioned than a multiplier condition. The residual error is finite-n, not floating-point, error.
- **Lorenz exponents** come from Benettin's QR algorithm. The sum rule `sum λ = trace J = -(σ+1+β)` is exact for this system, so it is a strict check on the integrator and the renormalisation.
- **Hénon dimensions** are finite-sample estimates: D₂ ≈ 1.21 is within a few thousandths of the classical Grassberger–Procaccia value, and D₀ ≈ 1.27 is within about 0.01 of the capacity dimension 1.261 ± 0.003. A later, bias-corrected estimate of D₂ is 1.25; the gap between 1.21 and 1.25 is a known systematic effect of the estimator, not an error in the map.
- Chaos is not randomness: these systems are deterministic, and rerunning the code with the same seeds reproduces every digit shown.

## Cascade parameters

```
n   period      r_n (superstable)      delta_n
0   1         2.000000000000   
1   2         3.236067977500   
2   4         3.498561699328   4.708943014
3   8         3.554640862769   4.680770998
4   16        3.566667379856   4.662959611
5   32        3.569243531637   4.668403926
6   64        3.569795293750   4.668953741
7   128       3.569913465422   4.669157181
8   256       3.569938774233   4.669191002
9   512       3.569944194608   4.669199470
10  1024      3.569945355486   4.669201125
11  2048      3.569945604111   4.669201630
```

## Lorenz spectrum in full

```
Lorenz lambda_1                   0.896376   asymptotic value; finite-time estimate converges slowly
Lorenz lambda_2                  -0.000050   flow direction
Lorenz lambda_3                  -14.562993   
Lorenz sum(lambda)               -13.666667   exact: trace of Jacobian = -(sigma + 1 + beta)
Lorenz Kaplan-Yorke dimension     2.061548   
```

## Sensitivity to initial conditions

Two Lorenz trajectories separated by ε = 10⁻⁹ diverge at an average fitted rate of **0.866** over the window 10⁻⁶ < |δy| < 1 (`divergence.png`). This is a *finite-time* rate from a single pair, not the asymptotic λ₁: individual realizations scatter widely because the trajectory can spend a long time on one wing, where local expansion is weak. For that reason it is shown as an illustration and is not part of the pass/fail table; the asymptotic exponent comes from the long-time QR average in `lorenz.png`.
