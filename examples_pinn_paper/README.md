# The 2019 PINN paper's examples, with physics-based methods that use no network

Raissi, Perdikaris & Karniadakis, *Physics-informed neural networks*, J. Comput. Phys. 378 (2019) 686–707. The reference
data (`data/*.mat`) and the 100-stage Runge–Kutta weights come from the authors' repository (github.com/maziarraissi/PINNs).

Every number below was measured on one 2-core CPU with no GPU, in float64, with one method running at a time. The
PINN baselines are JAX reimplementations that use the paper's networks, sampling and losses. The same optax L-BFGS
runs for both methods wherever both use L-BFGS.

| example | data | methods compared |
|---|---|---|
| Burgers inverse (Sec. 4.1) | 2000 scattered points, 0 % / 1 % noise, no IC/BC | collocation + Gauss–Newton vs PINN |
| Schrödinger (Sec. 3.1.1) | IC + periodic BC | method of lines, collocation vs PINN |
| Allen–Cahn (Sec. 3.2.1) | 200 points at t = 0.1, predict t = 0.9 | spline + method of lines, collocation vs PINN |

```
pip install -e "..[forward,fast,examples]"     # simul_solve, diffrax, pypardiso, matplotlib/scipy
./run_all.sh                                    # every run, serially (about 2.5 h on 2 cores)
python make_report.py                           # results/summary.md and the two figures
```

## Results

### Burgers inverse, 3 seeds (the data sample, noise and PINN initialization all change with the seed)

| noise | method | λ₁ error % | λ₂ error % | field rel. L2 | wall time s |
|---|---|---|---|---|---|
| 0 % | collocation | 0.004 / 0.007 / 0.005 | 0.155 / 0.149 / 0.141 | 1.6e-5 / 1.5e-5 / 2.1e-5 | 184 / 178 / 187 |
| 0 % | collocation, Richardson on λ₂ | | 0.0001 / 0.0000 / 0.0001 | | same runs |
| 0 % | PINN | 0.002 / 0.004 / 0.013 | 0.211 / 0.068 / 0.062 | 6.6e-4 / 3.7e-4 / 3.8e-4 | 672 / 651 / 710 |
| 1 % | collocation | 0.129 / 0.045 / 0.020 | 0.607 / 0.356 / 0.493 | 6.3e-3 / 1.0e-2 / 4.3e-3 | 214 / 307 / 216 |
| 1 % | PINN | 0.072 / 0.019 / 0.033 | 0.457 / 0.022 / 0.603 | 2.0e-3 / 1.0e-3 / 1.2e-3 | 639 / 668 / 651 |

The paper reports 0.096 % / 0.469 % (λ₁ / λ₂, clean) and 0.039 % / 0.008 % (1 % noise) for one run at N = 2000.

- **Clean data.** Collocation converges in about a quarter of the PINN's time, and its field is 20–40× more
  accurate. Its λ₂ error is pure spatial discretization error, second order in h: 2.5 % → 0.62 % → 0.15 % on the
  three grids. One Richardson extrapolation from the last two grids removes it (<0.0001 %), which a PINN has no
  analogue of. Without Richardson, the PINN's final λ₂ is better on two of the three seeds.
- **1 % noise.** λ errors are about the same for both methods, and both are dominated by the noise realization. The
  PINN's field is 3–8× more accurate. The physics in collocation is a finite penalty, so the states partly follow
  the noise. A final stage with p_weight 1e8 lowered seed 0's field error from 6.3e-3 to 2.4e-3 without changing λ.
  Treating the physics as a hard constraint would be the real fix.
- **Early accuracy.** Both reach λ₂ < 1 % within about 1–2 minutes. The PINN's λ₂ wanders on its way, passing
  through small errors early on, so "time to X %" is not a stable measure for it (see the figure).

### Forward problems

| problem | method | wall time s | error | paper PINN |
|---|---|---|---|---|
| Schrödinger | method of lines, 256 / 512 / 1024 nodes | 1.1 / 1.2 / 2.5 | 1.8e-3 / 4.5e-4 / 1.3e-4 | 1.97e-3 |
| Schrödinger | collocation, 8 time windows, 256 nodes | 222 | 1.8e-3 | |
| Schrödinger | PINN, 30 min budget | 1844 | 7.2e-2 | |
| Allen–Cahn | spline IC + method of lines, 512 / 1024 / 2048 | 0.9 / 1.0 / 1.1 | 1.1e-4 / 2.7e-5 / 7.1e-6 | 6.99e-3 |
| Allen–Cahn | collocation, 1024 nodes | 79 | 2.7e-5 | |
| Allen–Cahn | PINN, 20 min budget | 1207 | 1.7e-3 | |

For forward problems the lean physics method is just a standard solver. A one-second method-of-lines solve beats the
paper's PINN accuracy by 1–3 orders of magnitude. On this CPU the Schrödinger PINN (20 000 residual points, 4 × 100
network) ran only 3 000 iterations in 30 minutes. The paper's result needed far more compute, so the PINN numbers
here reflect the budget as much as the method. The Allen–Cahn PINN beat the paper's figure within its 20 minutes.

![Burgers](results/burgers_time_to_accuracy.png)
![Forward](results/forward_time_to_accuracy.png)

The collocation curves for Burgers jump at each move to a finer grid: the interpolated starting state is briefly
inconsistent there.

## What made collocation competitive

The first version used L-BFGS, the library's solver at the time, and never converged on Burgers. A Gauss–Newton
version that colored only in time took 16 minutes. The changes that took it to about 3 minutes, all in
`src/simul_solve`:

- `gauss_newton.py`: Levenberg–Marquardt on the residual vector. The Jacobian is exact and sparse, built from a
  coloring in time and space that needs about 20 JVPs per iteration whatever the grid size (periodic grids too).
  The normal equations are solved with PARDISO.
- Grid continuation (coarse grid first) in the example scripts.
- `scaling='integral'`: physics, boundary and initial terms approximate grid-independent integrals, so weights keep
  their meaning when the grid is refined. `set_data_sigma` and per-point σ make the data term a likelihood.
- `add_scattered_data`: data at arbitrary (t, x) points, interpolated with the cubic Hermite polynomial in time and
  4-point Lagrange interpolation in space.
- `set_initial_roughness`: a smoothness prior on an unobserved initial state. Under diffusion, later data cannot
  determine the initial state's fine scales; a network gets this smoothness implicitly.

## Caveats

- One machine with two CPU cores. A GPU would speed up the PINN far more than the collocation solver, whose sparse
  factorization runs on the CPU. float32 would also speed up the PINN.
- The PINN hyperparameters are the paper's, untuned. The collocation settings (grids, p_weight 1e6, prior σ) were
  chosen by hand during development on seed 0.
- The roughness prior σ was chosen so that the true initial state costs about 1. In practice it is a hyperparameter,
  just as a network's architecture is.

## Uncertainty from a known noise level (`calibrate_burgers.py`)

With every data σ set to the true noise level, `simul_solve.gauss_newton.diagnostics(net, x)` turns the last
Gauss–Newton Jacobian into parameter standard deviations, with the uncertainty of every state accounted for, plus a
misfit check: χ² / (N − dof), where dof is the effective number of data-fitted unknowns. It takes 2–7 s.
Burgers, 1 % noise:

| grid, physics weight | seeds | λ₁ spread / predicted std | λ₂ spread / predicted std | χ² / (N − dof) | true values within |
|---|---|---|---|---|---|
| ×4, 1e6 | 10 | 0.88 | 0.69 | 0.96 | λ₂ biased by ~40 std (grid) |
| ×4, 1e8 | 10 | 3.3 | 10.4 | 1.24 (up to 2.0) | flagged by χ² |
| ×4 → ×16, 1e6 | 3 | 0.60 | 1.02 | 0.95 | 1.03 std (λ₂), 0.86 std (λ₁) |

- The error bars cover noise only, not discretization error. On the coarse grid λ₂ is biased by about 40 standard
  deviations, and only grid refinement removes that bias. On the ×16 grid it is about 0.3 std, and the true values
  fall within about one predicted std on every seed.
- Forcing the physics harder than the grid can represent (weight 1e8 on ×4) makes the fit overconfident and
  biased, and the misfit check flags it with χ² / (N − dof) > 1. The physics weight plays the role of
  1 / (model-error variance), and the misfit check shows whether it is set consistently.
