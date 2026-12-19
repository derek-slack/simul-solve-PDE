"""Two-dimensional viscous Burgers inverse problem: collocation + Gauss-Newton versus a PINN.

    u_t + lambda1 (u u_x + v u_y) = lambda2 (u_xx + u_yy)
    v_t + lambda1 (u v_x + v v_y) = lambda2 (v_xx + v_yy),     (x, y) in [0, 1]^2,  t in [0, 1]

Exact solution (the standard travelling-front solution, Re = 1 / lambda2 = 100):

    u = 3/4 - 1 / (4 (1 + exp(z))),  v = 3/4 + 1 / (4 (1 + exp(z))),  z = (-4x + 4y - t) / (32 lambda2)

so there is no reference solver to trust and the front moves diagonally (by 0.25 in y over the run).

Data: n_data points drawn uniformly in (t, x, y), u and v at each, with 0 % or 1 % noise (noise * std * randn, as in
the 1-D example). Both methods get the exact boundary values on the four edges, no initial condition, and start from
lambda1 = 0, lambda2 = exp(-6).

Collocation: U, V on uniform grids, refined coarse to fine (--grids 17,33,65): the first from a forward solve of an
initial state estimated from the earliest data, each next from the previous solution interpolated. Hermite-Simpson in
time, central differences, scattered data, a smoothness prior on the unobserved initial state (its strength by the
evidence with --tune-prior), Gauss-Newton with the colored sparse Jacobian. The grid is not adapted: the front is
diagonal, and the stretched grids here are tensor products (one map per axis), which cannot follow it.

PINN: (t, x, y) -> (u, v), 8 x 20 tanh as in the 1-D example; loss = mean data misfit + mean PDE residual at the data
points + mean boundary misfit at n_bc boundary points; L-BFGS.

    python burgers2d_inverse.py --method colloc --noise 0.01 --grids 17,33,65 --tune-prior
    python burgers2d_inverse.py --method pinn --noise 0.01 --time-limit 900
"""

import argparse
import json
import os
import time

import jax

jax.config.update("jax_enable_x64", os.environ.get("X64", "1") == "1")  # X64=0: float32 (fast on most GPUs)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import RegularGridInterpolator, griddata  # noqa: E402

from common import flatten, init_mlp, lbfgs_history, mlp  # noqa: E402
from simul_solve import Dirichlet, Network  # noqa: E402
from simul_solve.gauss_newton import Session, levenberg_marquardt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
L1, L2 = 1.0, 0.01


def exact(t, x, y, nu=L2, xp=np):
    z = (-4 * x + 4 * y - t) / (32 * nu)
    s = 0.5 * (1 - xp.tanh(z / 2))  # = 1 / (1 + exp(z)), without overflow
    return 0.75 - 0.25 * s, 0.75 + 0.25 * s


def load_data(noise, seed, n=10000):
    rng = np.random.default_rng(seed)
    t, x, y = rng.random(n), rng.random(n), rng.random(n)
    u, v = exact(t, x, y)
    su, sv = np.std(u), np.std(v)
    u = u + noise * su * rng.standard_normal(n)
    v = v + noise * sv * rng.standard_normal(n)
    return dict(t=t, x=x, y=y, u=u, v=v, noise=noise, seed=seed, sigma_u=max(noise * su, 1e-3),
                sigma_v=max(noise * sv, 1e-3))


def reference_grid(nt=21, nx=101):
    t = np.linspace(0, 1, nt)
    g = np.linspace(0, 1, nx)
    T, X, Y = np.meshgrid(t, g, g, indexing="ij")
    U, V = exact(T, X, Y)
    return t, g, U, V


def field_error(t_nodes, g_nodes, U, V):
    """Relative L2 error of (u, v) on the 21 x 101 x 101 reference grid (trilinear interpolation from the model's
    nodes)."""
    tr, gr, Ur, Vr = reference_grid()
    T, X, Y = np.meshgrid(tr, gr, gr, indexing="ij")
    pts = np.stack([T.ravel(), X.ravel(), Y.ravel()], 1)
    Ui = RegularGridInterpolator((t_nodes, g_nodes, g_nodes), U)(pts).reshape(Ur.shape)
    Vi = RegularGridInterpolator((t_nodes, g_nodes, g_nodes), V)(pts).reshape(Vr.shape)
    return float(np.sqrt((np.sum((Ui - Ur) ** 2) + np.sum((Vi - Vr) ** 2)) / (np.sum(Ur ** 2) + np.sum(Vr ** 2))))


def errors(l1, l2):
    return dict(lambda1=float(l1), lambda2=float(l2), e1=100 * abs(float(l1) - L1) / L1,
                e2=100 * abs(float(l2) - L2) / L2)


# ----------------------------------------------------------------------------------------------- collocation
def build(D, n, nt, rough_sigma):
    net = Network()
    net.create_states(["U", "V"], [["t", "x", "y"]] * 2, [[[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]] * 2,
                      [{"Num PLP": nt, "Num DLP": 0}] * 2, [[{"Num PLP": nt}, {"Num PLP": n}, {"Num PLP": n}]] * 2)
    net.create_parameters(["l1", "l2"], transforms={"l2": "log"})
    net.set_grid()
    g = np.asarray(net.coords["x"])

    def rhs(s):
        def f(t, X, th, u, ops):
            a = X[s]
            adv = X["U"] * ops.d(a, "x", like=s) + X["V"] * ops.d(a, "y", like=s)
            return -th["l1"] * adv + th["l2"] * (ops.d(a, "xx", like=s) + ops.d(a, "yy", like=s))
        return f

    for k, s in enumerate(("U", "V")):
        net.set_physics_equation(s, rhs(s))
        # exact boundary values along each edge, at every time (shape (len(t), n))
        net.set_boundary_condition(s, "x", (Dirichlet(lambda t, th, u, k=k: exact(t[:, None], 0.0, g[None, :], xp=jnp)[k]),
                                            Dirichlet(lambda t, th, u, k=k: exact(t[:, None], 1.0, g[None, :], xp=jnp)[k])))
        net.set_boundary_condition(s, "y", (Dirichlet(lambda t, th, u, k=k: exact(t[:, None], g[None, :], 0.0, xp=jnp)[k]),
                                            Dirichlet(lambda t, th, u, k=k: exact(t[:, None], g[None, :], 1.0, xp=jnp)[k])))
        net.add_scattered_data(s, {"t": D["t"], "x": D["x"], "y": D["y"]}, D["u" if s == "U" else "v"],
                               sigma=D["sigma_u" if s == "U" else "sigma_v"])
        if rough_sigma:
            net.set_initial_roughness(s, rough_sigma)
    net.discretize("Hermite-Simpson", scaling="integral")
    net.p_weight, net.bc_weight = 1e6, 1e6
    return net


def estimate_ic(D, g, t_max=0.05):
    """The initial state from the earliest data: linear interpolation of the points with t <= t_max (nearest
    outside their hull)."""
    m = D["t"] <= t_max
    X, Y = np.meshgrid(g, g, indexing="ij")
    out = []
    for key in ("u", "v"):
        lin = griddata((D["x"][m], D["y"][m]), D[key][m], (X, Y), method="linear")
        near = griddata((D["x"][m], D["y"][m]), D[key][m], (X, Y), method="nearest")
        out.append(np.where(np.isnan(lin), near, lin))
    return out, int(m.sum())


def run_colloc(D, grids, nt, rough_sigma=10.0, max_iter=50, tune_prior=False, profile=False, linear="direct",
               time_block=4, coarsen=4):
    from simul_solve.forward import ForwardSolver
    hist, t_off, it_off, prev = [], 0.0, 0, None
    t_start = time.time()
    for k_stage, n in enumerate(grids):
        t_build = time.time()
        net = build(D, n, nt, rough_sigma)
        g = np.asarray(net.coords["x"])
        if prev is None:
            th0 = {"l1": 0.0, "l2": np.exp(-6.0)}
            (u0, v0), n_ic = estimate_ic(D, g)
            x = ForwardSolver(net).initial_guess(th0, X0={"U": u0, "V": v0})
            jax.block_until_ready(x)
            print(f"  forward-solve start: initial state from {n_ic} points (t <= 0.05), "
                  f"{time.time() - t_build:.1f} s", flush=True)
        else:
            gp, Up, Vp, th0 = prev
            T, X, Y = np.meshgrid(np.asarray(net.t_nodes), g, g, indexing="ij")
            pts = np.stack([T.ravel(), X.ravel(), Y.ravel()], 1)
            tn = np.asarray(net.t_nodes)
            Ui = RegularGridInterpolator((tn, gp, gp), Up)(pts).reshape(T.shape)
            Vi = RegularGridInterpolator((tn, gp, gp), Vp)(pts).reshape(T.shape)
            x = net._vec_to_flat({"U": Ui, "V": Vi}, th0)
        report = lambda p, net=net: errors(*[net._flat_to_vec(p)[1][kk] for kk in ("l1", "l2")])
        if profile:
            print(f"    [profile] grid {n} x {n}:", flush=True)
        x, h = levenberg_marquardt(net, x, max_iter=max_iter, tol=1e-10, report=report, batch=32, profile=profile,
                                   linear=linear, time_block=time_block, coarsen=coarsen)
        t_off += time.time() - t_build - h[-1]["time"]
        for r in h[(1 if hist else 0):]:
            hist.append(dict(r, time=r["time"] + t_off, iter=r["iter"] + it_off, grid=n))
        t_off, it_off = hist[-1]["time"], hist[-1]["iter"]
        Xs, th = net._flat_to_vec(jnp.asarray(x))
        prev = (g, np.asarray(Xs["U"]), np.asarray(Xs["V"]), {kk: float(v) for kk, v in th.items()})
        print(f"  grid {n} x {n} x {nt} ({2 * nt * n * n} unknowns): {h[-1]['iter']} it, total "
              f"{time.time() - t_start:.1f} s, lambda1 {hist[-1]['lambda1']:.6f} ({hist[-1]['e1']:.3f}%), "
              f"lambda2 {hist[-1]['lambda2']:.7f} ({hist[-1]['e2']:.3f}%), field error "
              f"{field_error(np.asarray(net.t_nodes), g, prev[1], prev[2]):.3e}", flush=True)
    if tune_prior:
        t_tune = time.time()
        ses = Session(net)
        x, th_hist = ses.tune(np.asarray(x), report=report, verbose=True)
        ses.close()
        Xs, th = net._flat_to_vec(jnp.asarray(x))
        prev = (g, np.asarray(Xs["U"]), np.asarray(Xs["V"]), {kk: float(v) for kk, v in th.items()})
        last = th_hist[-1]
        hist.append(dict({kk: v for kk, v in last.items() if kk in ("lambda1", "lambda2", "e1", "e2", "loss")},
                         time=time.time() - t_start, iter=hist[-1]["iter"], grid="evidence"))
        print(f"  evidence: {len(th_hist)} steps, {time.time() - t_tune:.1f} s, lambda1 {last['lambda1']:.6f} "
              f"({last['e1']:.3f}%), lambda2 {last['lambda2']:.7f} ({last['e2']:.3f}%)", flush=True)
    err = field_error(np.asarray(net.t_nodes), prev[0], prev[1], prev[2])
    return hist, err


# ------------------------------------------------------------------------------------------------------ PINN
def run_pinn(D, seed, max_iter=50000, time_limit=None, n_bc=2000):
    layers = [3] + [20] * 8 + [2]
    lb, ub = jnp.zeros(3), jnp.ones(3)
    p0, unravel = flatten({"net": init_mlp(jax.random.PRNGKey(seed), layers), "l1": jnp.array(0.0),
                           "l2": jnp.array(-6.0)})
    tq, xq, yq = (jnp.asarray(D[k]) for k in ("t", "x", "y"))
    uq, vq = jnp.asarray(D["u"]), jnp.asarray(D["v"])
    rng = np.random.default_rng(seed + 1000)
    side = rng.integers(0, 4, n_bc)
    s_ = rng.random(n_bc)
    tb = rng.random(n_bc)
    xb = np.where(side == 0, 0.0, np.where(side == 1, 1.0, s_))
    yb = np.where(side == 2, 0.0, np.where(side == 3, 1.0, s_))
    ub_, vb_ = exact(tb, xb, yb)
    tb, xb, yb, ub_, vb_ = (jnp.asarray(a) for a in (tb, xb, yb, ub_, vb_))

    def uv(prm, t, x, y):
        return mlp(prm, jnp.stack([t, x, y]), lb, ub)

    def residual(th, t, x, y):
        f = lambda t, x, y: uv(th["net"], t, x, y)
        (u, v) = f(t, x, y)
        ut = jax.jacfwd(f, 0)(t, x, y)
        ux = jax.jacfwd(f, 1)(t, x, y)
        uy = jax.jacfwd(f, 2)(t, x, y)
        uxx = jax.jacfwd(jax.jacfwd(f, 1), 1)(t, x, y)
        uyy = jax.jacfwd(jax.jacfwd(f, 2), 2)(t, x, y)
        return ut + th["l1"] * (u * ux + v * uy) - jnp.exp(th["l2"]) * (uxx + uyy)

    @jax.jit
    def loss(p):
        th = unravel(p)
        pred = jax.vmap(uv, (None, 0, 0, 0))(th["net"], tq, xq, yq)
        res = jax.vmap(residual, (None, 0, 0, 0))(th, tq, xq, yq)
        bnd = jax.vmap(uv, (None, 0, 0, 0))(th["net"], tb, xb, yb)
        return (jnp.mean((pred[:, 0] - uq) ** 2) + jnp.mean((pred[:, 1] - vq) ** 2) + jnp.sum(jnp.mean(res ** 2, 0))
                + jnp.mean((bnd[:, 0] - ub_) ** 2) + jnp.mean((bnd[:, 1] - vb_) ** 2))

    report = lambda p: errors(unravel(p)["l1"], jnp.exp(unravel(p)["l2"]))
    p, hist = lbfgs_history(loss, p0, max_iter, 1000, report, tol=1e-12, time_limit=time_limit)
    th = unravel(p)
    tr, gr, Ur, Vr = reference_grid()
    T, X, Y = np.meshgrid(tr, gr, gr, indexing="ij")
    pred = np.asarray(jax.jit(jax.vmap(uv, (None, 0, 0, 0)))(th["net"], jnp.asarray(T.ravel()), jnp.asarray(X.ravel()),
                                                             jnp.asarray(Y.ravel())))
    err = float(np.sqrt((np.sum((pred[:, 0].reshape(Ur.shape) - Ur) ** 2) + np.sum((pred[:, 1].reshape(Vr.shape) - Vr) ** 2))
                        / (np.sum(Ur ** 2) + np.sum(Vr ** 2))))
    print(f"  PINN: {hist[-1]['iter']} it, {hist[-1]['time']:.1f} s, lambda1 {hist[-1]['lambda1']:.6f} "
          f"({hist[-1]['e1']:.3f}%), lambda2 {hist[-1]['lambda2']:.7f} ({hist[-1]['e2']:.3f}%)", flush=True)
    return hist, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["colloc", "pinn"], required=True)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-data", type=int, default=10000)
    ap.add_argument("--grids", default="17,33,65", help="collocation: n x n grids, coarse to fine")
    ap.add_argument("--nt", type=int, default=41, help="collocation: time nodes")
    ap.add_argument("--tune-prior", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--gn-iter", type=int, default=50)
    ap.add_argument("--linear", choices=["direct", "cg"], default="direct",
                    help="collocation: linear solver of each Gauss-Newton step")
    ap.add_argument("--time-block", type=int, default=4, help="collocation, --linear cg: time rows per block")
    ap.add_argument("--coarsen", type=int, default=4,
                    help="collocation, --linear cg: spatial coarsening of the coarse-grid correction (1: none)")
    ap.add_argument("--max-iter", type=int, default=50000)
    ap.add_argument("--time-limit", type=float)
    a = ap.parse_args()
    D = load_data(a.noise, a.seed, a.n_data)
    print(f"2-D Burgers inverse, {a.method}, noise {a.noise:.0%}, seed {a.seed}, {a.n_data} points", flush=True)
    t0 = time.time()
    if a.method == "colloc":
        hist, err = run_colloc(D, [int(n) for n in a.grids.split(",")], a.nt, tune_prior=a.tune_prior,
                               profile=a.profile, max_iter=a.gn_iter, linear=a.linear, time_block=a.time_block,
                               coarsen=a.coarsen)
    else:
        hist, err = run_pinn(D, a.seed, a.max_iter, a.time_limit)
    print(f"  total {time.time() - t0:.1f} s, relative L2 error of (u, v) on the 21 x 101 x 101 grid {err:.3e}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    tag = f"_g{a.grids.replace(',', '-')}" + ("_evidence" if a.tune_prior else "") if a.method == "colloc" else ""
    with open(os.path.join(HERE, "results", f"burgers2d_{a.method}_noise{a.noise:g}_seed{a.seed}{tag}.json"), "w") as f:
        json.dump(dict(problem="burgers2d_inverse", method=a.method, args=vars(a), field_error=err, history=hist), f,
                  indent=1)


if __name__ == "__main__":
    main()
