"""Allen-Cahn example of Raissi, Perdikaris & Karniadakis (2019), Section 3.2.1 (discrete-time inference).

    u_t - 0.0001 u_xx + 5 u^3 - 5 u = 0,  x in [-1, 1],  periodic (u and u_x)

Given u at 200 random points at t = 0.1 (no noise), predict u at t = 0.9. Error: relative L2 error at t = 0.9 on the
512-point reference grid (AC.mat). The paper reports 6.99e-3.

Methods
  colloc  U on a grid over [0.1, 0.9], Hermite-Simpson in time, periodic central differences, the 200 values as
          scattered data at t = 0.1, solved by Gauss-Newton. The 200 points leave the initial state between them
          undetermined (diffusion is weak: it couples only a few nodes over the whole interval), so a small
          roughness penalty on the initial state stands in for the smoothness a network has built in.
  mol     the plain alternative: a periodic cubic spline through the 200 values as the initial state, then the
          method of lines (explicit) to t = 0.9
  pinn    the paper's discrete-time PINN: one implicit Runge-Kutta step with q = 100 stages from t = 0.1 to 0.9,
          network [1, 200, 200, 200, 200, 101]; Adam then L-BFGS, within a time budget

    python allen_cahn.py --method colloc --nx-factor 2
    python allen_cahn.py --method pinn --time-limit 1800
"""

import argparse
import json
import os

import jax

jax.config.update("jax_enable_x64", os.environ.get("X64", "1") == "1")  # X64=0: float32 (fast on most GPUs)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

from common import adam_history, flatten, init_mlp, join, lbfgs_history, mlp  # noqa: E402
from simul_solve import Network, Periodic  # noqa: E402
from simul_solve.gauss_newton import levenberg_marquardt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_ERROR = 6.99e-3
I0, I1 = 20, 180  # reference time indices of t = 0.1 and t = 0.9


def load(seed):
    d = scipy.io.loadmat(os.path.join(HERE, "data", "AC.mat"))
    x, t, U = d["x"].ravel(), d["tt"].ravel(), np.real(d["uu"]).T  # U: (201, 512)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(x.size, 200, replace=False))
    return x, t, U, x[idx], U[I0, idx]


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def run_colloc(seed, nx_factor, dt, weight, rough_sigma, max_iter):
    x, t, U, x0, u0 = load(seed)
    t0, t1 = t[I0], t[I1]
    nt = int(round((t1 - t0) / dt)) + 1
    nx = 512 * nx_factor + 1  # [-1, 1] with both ends: every reference x is a node
    net = Network()
    net.create_states(["U"], [["t", "x"]], [[[t0, t1], [-1.0, 1.0]]], [{"Num PLP": nt, "Num DLP": 0}],
                      [[{"Num PLP": nt}, {"Num PLP": nx}]])
    net.set_grid()
    net.set_physics_equation("U", lambda t, X, th, u, ops: 1e-4 * ops.d(X["U"], "xx", like="U")
                             + 5 * X["U"] - 5 * X["U"] ** 3)
    net.set_boundary_condition("U", "x", Periodic())
    net.add_scattered_data("U", {"t": np.full(x0.size, t0), "x": x0}, u0, sigma=1e-4)
    net.set_initial_roughness("U", rough_sigma)
    net.p_weight = weight
    net.discretize("Hermite-Simpson", scaling="integral")

    # starting state: a periodic spline through the 200 values, held constant in time
    x_init = net._vec_to_flat({"U": np.tile(spline_ic(x0, u0, np.asarray(net.coords["x"])), (nt, 1))}, {})

    def report(p):
        X, _ = net._flat_to_vec(jnp.asarray(p))
        return {"err": rel_err(np.asarray(X["U"])[-1, :-1:nx_factor], U[I1])}

    _, hist = levenberg_marquardt(net, x_init, max_iter=max_iter, tol=1e-14, report=report, verbose=True, batch=32)
    return hist


def spline_ic(x0, u0, xg):
    """Periodic cubic spline through the 200 values at t = 0.1."""
    spline = CubicSpline(np.r_[x0, x0[0] + 2.0], np.r_[u0, u0[0]], bc_type="periodic")
    return spline((xg - x0[0]) % 2.0 + x0[0])


def run_mol(seed, nx_factor):
    """The plain alternative: a periodic spline through the 200 points as the initial state, then the method of
    lines (explicit Tsit5) to t = 0.9."""
    import time
    import diffrax
    from simul_solve.forward import ForwardSolver
    x, t, U, x0, u0 = load(seed)
    t_start = time.time()
    nx = 512 * nx_factor + 1
    net = Network()
    net.create_states(["U"], [["t", "x"]], [[[t[I0], t[I1]], [-1.0, 1.0]]], [{"Num PLP": 2, "Num DLP": 0}],
                      [[{"Num PLP": 2}, {"Num PLP": nx}]])
    net.set_grid()
    net.set_physics_equation("U", lambda t, X, th, u, ops: 1e-4 * ops.d(X["U"], "xx", like="U")
                             + 5 * X["U"] - 5 * X["U"] ** 3)
    net.set_boundary_condition("U", "x", Periodic())
    net.set_initial_condition("U", spline_ic(x0, u0, np.asarray(net.coords["x"])))
    X = ForwardSolver(net, solver=diffrax.Tsit5(), rtol=1e-9, atol=1e-11).solve({})
    jax.block_until_ready(X)
    return [dict(iter=0, time=time.time() - t_start, err=rel_err(np.asarray(X["U"])[-1, :-1:nx_factor], U[I1]))]


def run_pinn(seed, time_limit, q=100, adam_iters=10000, adam_share=0.3):
    x, t, U, x0, u0 = load(seed)
    dt = t[I1] - t[I0]
    tmp = np.loadtxt(os.path.join(HERE, "data", f"Butcher_IRK{q}.txt"), ndmin=2).ravel()
    A = jnp.asarray(tmp[:q ** 2 + q].reshape(q + 1, q))
    lb, ub = jnp.array([-1.0]), jnp.array([1.0])
    p0, unravel = flatten(init_mlp(jax.random.PRNGKey(seed), [1, 200, 200, 200, 200, q + 1]))
    X0, u0j = jnp.asarray(x0), jnp.asarray(u0)

    def net(prm, x):
        return mlp(prm, jnp.atleast_1d(x), lb, ub)

    def U0_of(prm, x):
        U1 = net(prm, x)
        Uxx = jax.jacfwd(jax.jacfwd(net, 1), 1)(prm, x)[:-1]
        u = U1[:-1]
        F = 5.0 * u - 5.0 * u ** 3 + 1e-4 * Uxx
        return U1 - dt * A @ F

    @jax.jit
    def loss(p):
        prm = unravel(p)
        U0 = jax.vmap(U0_of, (None, 0))(prm, X0)
        L = jnp.sum((U0 - u0j[:, None]) ** 2)
        lo, hi = net(prm, -1.0), net(prm, 1.0)
        lo_x, hi_x = jax.jacfwd(net, 1)(prm, -1.0), jax.jacfwd(net, 1)(prm, 1.0)
        return L + jnp.sum((lo - hi) ** 2) + jnp.sum((lo_x - hi_x) ** 2)

    xs = jnp.asarray(x)
    pred = jax.jit(lambda p: jax.vmap(net, (None, 0))(unravel(p), xs)[:, -1])
    report = lambda p: {"err": rel_err(np.asarray(pred(p)), U[I1])}
    p, h1 = adam_history(loss, p0, adam_iters, 500, report, time_limit=adam_share * time_limit)
    print(f"  Adam: {h1[-1]['iter']} it, {h1[-1]['time']:.0f} s, error {h1[-1]['err']:.3e}", flush=True)
    p, h2 = lbfgs_history(loss, p, 50000, 500, report, time_limit=time_limit - h1[-1]["time"])
    print(f"  L-BFGS: {h2[-1]['iter']} it, {h2[-1]['time']:.0f} s, error {h2[-1]['err']:.3e}", flush=True)
    return join(h1, h2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["colloc", "mol", "pinn"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nx-factor", type=int, default=2)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--weight", type=float, default=1e6)
    ap.add_argument("--rough-sigma", type=float, default=15.0,
                    help="collocation: typical curvature of the initial state (integral of u_xx^2 at t = 0.1: ~240)")
    ap.add_argument("--gn-iter", type=int, default=40)
    ap.add_argument("--time-limit", type=float, default=1800)
    a = ap.parse_args()
    print(f"Allen-Cahn, {a.method}, seed {a.seed}", flush=True)
    if a.method == "colloc":
        hist = run_colloc(a.seed, a.nx_factor, a.dt, a.weight, a.rough_sigma, a.gn_iter)
    elif a.method == "mol":
        hist = run_mol(a.seed, a.nx_factor)
    else:
        hist = run_pinn(a.seed, a.time_limit)
    print(f"  final: {hist[-1]['time']:.1f} s, relative L2 error at t = 0.9 {hist[-1]['err']:.3e} "
          f"(paper PINN {PAPER_ERROR:.2e})")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    tag = f"{a.method}_f{a.nx_factor}_seed{a.seed}" if a.method != "pinn" else f"pinn_seed{a.seed}"
    with open(os.path.join(HERE, "results", f"allen_cahn_{tag}.json"), "w") as f:
        json.dump(dict(problem="allen_cahn", method=a.method, args=vars(a), history=hist), f, indent=1)


if __name__ == "__main__":
    main()
