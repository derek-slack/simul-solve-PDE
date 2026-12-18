"""Schrödinger example of Raissi, Perdikaris & Karniadakis (2019), Section 3.1.1 (continuous-time inference).

    i h_t + 0.5 h_xx + |h|^2 h = 0,  x in [-5, 5], t in [0, pi/2],  h(0, x) = 2 sech(x),  periodic in x

A forward problem: no data beyond the initial and boundary conditions. Error: relative L2 error of |h| on the
256 x 201 reference grid (NLS.mat). The paper reports 1.97e-3.

Methods
  colloc  h = u + i v on a grid, Hermite-Simpson in time, periodic central differences, solved by Gauss-Newton from
          the initial condition repeated in time (no forward solve), as a PINN starts from scratch
  mol     method of lines on the same grid (diffrax Kvaerno5): the plain forward solve, for reference
  pinn    5 x 100 tanh network as in the paper: 50 initial points, 50 boundary times, 20000 residual points;
          Adam then L-BFGS, within a time budget

    python schrodinger.py --method colloc
    python schrodinger.py --method pinn --time-limit 1800
"""

import argparse
import json
import os
import time

import jax

jax.config.update("jax_enable_x64", os.environ.get("X64", "1") == "1")  # X64=0: float32 (fast on most GPUs)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io  # noqa: E402

from common import adam_history, flatten, init_mlp, join, lbfgs_history, mlp  # noqa: E402
from simul_solve import Network, Periodic  # noqa: E402
from simul_solve.gauss_newton import levenberg_marquardt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_ERROR = 1.97e-3


def load():
    d = scipy.io.loadmat(os.path.join(HERE, "data", "NLS.mat"))
    x, t, H = d["x"].ravel(), d["tt"].ravel(), d["uu"].T  # H: (201, 256) complex
    return x, t, np.abs(H)


def rel_err(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def build(nx_factor, nt_stride):
    x, t, Habs = load()
    tn = t[::nt_stride]
    nx = 256 * nx_factor + 1  # [-5, 5] with both ends: every reference x is a node
    net = Network()
    net.create_states(["U", "V"], [["t", "x"], ["t", "x"]], [[[tn[0], tn[-1]], [-5.0, 5.0]]] * 2,
                      [{"Num PLP": tn.size, "Num DLP": 0}] * 2, [[{"Num PLP": tn.size}, {"Num PLP": nx}]] * 2)
    net.set_grid()

    def rhs_u(t, X, th, u, ops):
        m = X["U"] ** 2 + X["V"] ** 2
        return -0.5 * ops.d(X["V"], "xx", like="V") - m * X["V"]

    def rhs_v(t, X, th, u, ops):
        m = X["U"] ** 2 + X["V"] ** 2
        return 0.5 * ops.d(X["U"], "xx", like="U") + m * X["U"]

    net.set_physics_equation("U", rhs_u)
    net.set_physics_equation("V", rhs_v)
    for s in ("U", "V"):
        net.set_boundary_condition(s, "x", Periodic())
    xg = np.asarray(net.coords["x"])
    net.set_initial_condition("U", 2.0 / np.cosh(xg))
    net.set_initial_condition("V", np.zeros_like(xg))
    return net, (x, t, Habs, tn, nx_factor, nt_stride)


def grid_error(net, X, ref):
    x, t, Habs, tn, f, stride = ref
    H = np.sqrt(np.asarray(X["U"]) ** 2 + np.asarray(X["V"]) ** 2)[:, :-1:f]  # drop the duplicate end node
    return rel_err(H, Habs[::stride])


def run_colloc(nx_factor, nt_stride, weight, max_iter, windows=1):
    """Gauss-Newton from the initial condition held constant in time. With windows > 1, continuation in time: solve
    on the first 1/windows of the time grid, then on 2/windows starting from that solution with its last row held
    constant, and so on (each solve still covers everything from t = 0)."""
    net_full, ref = build(nx_factor, nt_stride)
    nt_full = ref[3].size
    xg = np.asarray(net_full.coords["x"])
    X = {"U": np.tile(2.0 / np.cosh(xg), (1, 1)), "V": np.zeros((1, xg.size))}
    hist, t_off, it_off = [], 0.0, 0
    ends = [int(round(1 + (nt_full - 1) * (w + 1) / windows)) for w in range(windows)]
    for n_end in ends:
        t_start = time.time()
        stride_t = ref[3][:n_end]
        net = Network()
        net.create_states(["U", "V"], [["t", "x"], ["t", "x"]], [[[stride_t[0], stride_t[-1]], [-5.0, 5.0]]] * 2,
                          [{"Num PLP": n_end, "Num DLP": 0}] * 2, [[{"Num PLP": n_end}, {"Num PLP": xg.size}]] * 2)
        net.set_grid()
        for s in ("U", "V"):
            net.states[s].physics_equation = net_full.states[s].physics_equation
            net.set_boundary_condition(s, "x", Periodic())
            net.set_initial_condition(s, net_full.initial_conditions[s])
        net.p_weight = net.ic_weight = weight
        net.discretize("Hermite-Simpson", scaling="integral")
        pad = n_end - X["U"].shape[0]
        X0 = {s: np.vstack([X[s], np.tile(X[s][-1:], (pad, 1))]) for s in ("U", "V")}

        def report(p, net=net, n_end=n_end):
            Xp = net._flat_to_vec(jnp.asarray(p))[0]
            H = np.sqrt(np.asarray(Xp["U"]) ** 2 + np.asarray(Xp["V"]) ** 2)[:, :-1:nx_factor]
            return {"err": rel_err(H, ref[2][::nt_stride][:n_end]), "t_end": float(ref[3][n_end - 1])}

        x, h = levenberg_marquardt(net, net._vec_to_flat(X0, {}), max_iter=max_iter, tol=1e-10, report=report,
                                   verbose=False, batch=32)
        t_off += time.time() - t_start - h[-1]["time"]
        for r in h[(1 if hist else 0):]:
            hist.append(dict(r, time=r["time"] + t_off, iter=r["iter"] + it_off))
        t_off, it_off = hist[-1]["time"], hist[-1]["iter"]
        Xj, _ = net._flat_to_vec(jnp.asarray(x))
        X = {s: np.asarray(Xj[s]) for s in ("U", "V")}
        print(f"  window to t = {ref[3][n_end - 1]:.3f}: {h[-1]['iter']} it, total {hist[-1]['time']:.1f} s, "
              f"error so far {hist[-1]['err']:.3e}", flush=True)
    return hist


def run_mol(nx_factor, nt_stride):
    import diffrax
    from simul_solve.forward import ForwardSolver
    net, ref = build(nx_factor, nt_stride)
    t0 = time.time()
    X = ForwardSolver(net, solver=diffrax.Tsit5(), rtol=1e-9, atol=1e-11).solve({})
    jax.block_until_ready(X)
    return [dict(iter=0, time=time.time() - t0, err=grid_error(net, X, ref))]


def run_pinn(seed, time_limit, adam_iters=50000, adam_share=0.5):
    x, t, Habs = load()
    rng = np.random.default_rng(seed)
    lb, ub = jnp.array([-5.0, 0.0]), jnp.array([5.0, np.pi / 2])
    i0 = rng.choice(x.size, 50, replace=False)
    x0, u0 = jnp.asarray(x[i0]), jnp.asarray(2.0 / np.cosh(x[i0]))
    tb = jnp.asarray(t[rng.choice(t.size, 50, replace=False)])
    xf = jnp.asarray(-5 + 10 * rng.random(20000))
    tf = jnp.asarray(np.pi / 2 * rng.random(20000))
    params0 = init_mlp(jax.random.PRNGKey(seed), [2, 100, 100, 100, 100, 2])
    p0, unravel = flatten(params0)

    def uv(prm, x, t):
        return mlp(prm, jnp.stack([x, t]), lb, ub)

    def res(prm, x, t):
        f = lambda x, t: uv(prm, x, t)
        u, v = f(x, t)
        ut, vt = jax.jacfwd(f, 1)(x, t)
        uxx, vxx = jax.jacfwd(jax.jacfwd(f, 0), 0)(x, t)
        m = u ** 2 + v ** 2
        return jnp.stack([ut + 0.5 * vxx + m * v, vt - 0.5 * uxx - m * u])

    def loss(p):
        prm = unravel(p)
        h0 = jax.vmap(uv, (None, 0, 0))(prm, x0, jnp.zeros_like(x0))
        L = jnp.sum(jnp.mean((h0 - jnp.stack([u0, jnp.zeros_like(u0)], 1)) ** 2, 0))
        lo = jax.vmap(uv, (None, 0, 0))(prm, jnp.full_like(tb, -5.0), tb)
        hi = jax.vmap(uv, (None, 0, 0))(prm, jnp.full_like(tb, 5.0), tb)
        dx = lambda xx, tt: jax.jacfwd(uv, 1)(prm, xx, tt)
        lo_x = jax.vmap(dx)(jnp.full_like(tb, -5.0), tb)
        hi_x = jax.vmap(dx)(jnp.full_like(tb, 5.0), tb)
        L = L + jnp.sum(jnp.mean((lo - hi) ** 2, 0)) + jnp.sum(jnp.mean((lo_x - hi_x) ** 2, 0))
        F = jax.vmap(res, (None, 0, 0))(prm, xf, tf)
        return L + jnp.sum(jnp.mean(F ** 2, 0))

    loss = jax.jit(loss)
    Xg, Tg = np.meshgrid(x, t)
    Xs, Ts = jnp.asarray(Xg.ravel()), jnp.asarray(Tg.ravel())
    pred = jax.jit(lambda p: jax.vmap(uv, (None, 0, 0))(unravel(p), Xs, Ts))

    def report(p):
        h = np.asarray(pred(p))
        return {"err": rel_err(np.hypot(h[:, 0], h[:, 1]).reshape(Habs.shape), Habs)}

    p, h1 = adam_history(loss, p0, adam_iters, 500, report, time_limit=adam_share * time_limit)
    print(f"  Adam: {h1[-1]['iter']} it, {h1[-1]['time']:.0f} s, error {h1[-1]['err']:.3e}", flush=True)
    p, h2 = lbfgs_history(loss, p, 50000, 500, report, time_limit=time_limit - h1[-1]["time"])
    print(f"  L-BFGS: {h2[-1]['iter']} it, {h2[-1]['time']:.0f} s, error {h2[-1]['err']:.3e}", flush=True)
    return join(h1, h2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["colloc", "mol", "pinn"], required=True)
    ap.add_argument("--nx-factor", type=int, default=1)
    ap.add_argument("--nt-stride", type=int, default=1, help="use every n-th reference time as a node")
    ap.add_argument("--weight", type=float, default=1e6)
    ap.add_argument("--gn-iter", type=int, default=40)
    ap.add_argument("--windows", type=int, default=1, help="collocation: continuation in time over this many windows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=1800)
    a = ap.parse_args()
    print(f"Schrödinger, {a.method}", flush=True)
    if a.method == "colloc":
        hist = run_colloc(a.nx_factor, a.nt_stride, a.weight, a.gn_iter, a.windows)
    elif a.method == "mol":
        hist = run_mol(a.nx_factor, a.nt_stride)
    else:
        hist = run_pinn(a.seed, a.time_limit)
    print(f"  final: {hist[-1]['time']:.1f} s, relative L2 error of |h| {hist[-1]['err']:.3e} "
          f"(paper PINN {PAPER_ERROR:.2e})")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    tag = f"{a.method}" + (f"_f{a.nx_factor}_s{a.nt_stride}" if a.method != "pinn" else f"_seed{a.seed}")
    with open(os.path.join(HERE, "results", f"schrodinger_{tag}.json"), "w") as f:
        json.dump(dict(problem="schrodinger", method=a.method, args=vars(a), history=hist), f, indent=1)


if __name__ == "__main__":
    main()
