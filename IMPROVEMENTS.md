# Improvements deliberately not implemented in the one-hour build

Ordered roughly by value per unit of work. None of these are bugs; the shipped
code is correct and tested for the claims it makes.

## Numerics

1. **Lorenz λ₁ converges slowly.** At T=1200 the estimate is 0.8964 vs the
   asymptotic 0.9056 (~1% low). The running estimate is still visibly drifting
   in `outputs/lorenz.png`. Options: longer runs (T≥10⁴), a shadowing/ensemble
   average over many initial conditions, or Continuous Gram–Schmidt instead of
   interval QR. Cost: minutes of compute, so it was left out of an
   interactive-time pipeline.
2. **Box-counting saturation.** `box_counting_dimension` drops scales where
   more than half the points occupy their own box. With 40k points this leaves
   only ~12 scales. An adaptive estimator (e.g. fit only the local-slope
   plateau) would reduce bias; the current D₀=1.272 still agrees with the
   published 1.261 ± 0.003 within 0.011.
3. **Correlation-dimension window is hard-coded.** The fit uses
   10⁻³ ≤ C(r) ≤ 10⁻¹. An automatic plateau detector on the local slope would
   be more defensible for attractors of unknown dimension.
4. **No uncertainty estimates for the Lorenz spectrum.** Every number is a
   point estimate. A pilot ensemble of 8 trajectory pairs (T=35, random
   offsets σ=0.5) gave λ₁ = 0.74 ± 0.15, biased low because short windows
   sample the slow wing and a random initial direction includes contracting
   components. A proper study needs many long pairs and an error bar derived
   from block averaging; `divergence.png` is an illustration, not that study.

## Engineering

5. **No caching.** `python -m chaoslab all` recomputes everything (~40 s).
   Hashing inputs and caching arrays under `outputs/cache/` would make
   iteration on the report cheap.
6. **`report` loses cascade detail.** Re-running `python -m chaoslab report`
   rebuilds the table from CSV but cannot recreate the per-level δ table,
   because that detail is not in the CSV. Storing it as a second CSV would fix
   this.
7. **Figure styling is duplicated** between functions (titles, grid). A small
   style helper would cut repetition, but the current duplication is shallow
   and explicit.
8. **Single-point Mandelbrot rendering.** The escape-time loop uses boolean
   masking; a fully vectorised `np.where` formulation can be faster for large
   images, and smooth (continuous) colouring would remove banding.
9. **No type checking / linting.** The code is annotated but `mypy`/`ruff` are
   not part of the loop. Adding them is cheap and would catch signature drift.
