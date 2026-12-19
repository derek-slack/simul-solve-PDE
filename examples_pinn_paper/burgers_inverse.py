"""Burgers inverse problem of Raissi, Perdikaris & Karniadakis (2019), Section 4.1 (continuous-time identification).

    u_t + lambda1 u u_x - lambda2 u_xx = 0,  x in [-1, 1], t in [0, 0.99];  true lambda1 = 1, lambda2 = 0.01/pi

Data: N = 2000 points drawn at random from the 256 x 100 reference solution (burgers_shock.mat), with 0% or 1% noise
(noise = 0.01 * std(u) * randn, as in the original code). No initial or boundary conditions are given to either
method. Both start from lambda1 = 0, lambda2 = exp(-6), as in the original code.

Collocation: U on a 100 x (255 * nx_factor + 1) grid (every data point is a grid node), Hermite-Simpson in time,
central differences in space, scattered-data term, 'integral' scaling, Gauss-Newton. A weak roughness prior on the
unobserved initial state stands in for a network's built-in smoothness (diffusion leaves its fine scales
undetermined by later data).

PINN: 9 layers x 20 tanh neurons; loss = mean (u - data)^2 + mean f^2 at the data points, as in the original code.

Both use the same L-BFGS (optax, float64) on the same machine. Errors are recorded against wall time.

    python burgers_inverse.py --method colloc --noise 0.0
    python burgers_inverse.py --method pinn --noise 0.01 --seed 1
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
from scipy.interpolate import CubicSpline, griddata  # noqa: E402

from common import flatten, init_mlp, lbfgs_history, mlp  # noqa: E402
from simul_solve import Network, Unknown, equidistribute, place_time_nodes  # noqa: E402
from simul_solve.gauss_newton import levenberg_marquardt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
L1, L2 = 1.0, 0.01 / np.pi


def load_data(noise, seed, n_u=2000):
    d = scipy.io.loadmat(os.path.join(HERE, "data", "burgers_shock.mat"))
    x, t, U = d["x"].ravel(), d["t"].ravel(), np.real(d["usol"]).T  # U: (100, 256)
    T, X = np.meshgrid(t, x, indexing="ij")
    rng = np.random.default_rng(seed)
    idx = rng.choice(U.size, n_u, replace=False)
    tq, xq, uq = T.ravel()[idx], X.ravel()[idx], U.ravel()[idx]
    uq = uq + noise * np.std(uq) * rng.standard_normal(uq.shape)
    return dict(x=x, t=t, U=U, tq=tq, xq=xq, uq=uq, noise=noise, seed=seed)


def errors(l1, l2):
    return dict(lambda1=float(l1), lambda2=float(l2), e1=100 * abs(float(l1) - L1) / L1,
                e2=100 * abs(float(l2) - L2) / L2)


# ----------------------------------------------------------------------------------------------- collocation
def build_colloc(D, noise, nx_factor, rough_sigma, x_nodes=None, free_ends=False, t_nodes=None):
    """x_nodes: physics node coordinates (a stretched grid); otherwise a uniform grid set by nx_factor.
    t_nodes: time nodes (placed by the collocation error); otherwise the data's 100 times."""
    nt = len(t_nodes) if t_nodes is not None else D["t"].size
    nx = len(x_nodes) if x_nodes is not None else int(round((D["x"].size - 1) * nx_factor)) + 1
    net = Network()
    net.create_states(["U"], [["t", "x"]], [[[D["t"][0], D["t"][-1]], [-1.0, 1.0]]],
                      [{"Num PLP": nt, "Num DLP": 0}], [[{"Num PLP": nt}, {"Num PLP": nx}]])
    net.create_parameters(["l1", "l2"], transforms={"l2": "log"})
    coords = {}
    if x_nodes is not None:
        coords["x"] = np.asarray(x_nodes)
    if t_nodes is not None:
        coords["t"] = np.asarray(t_nodes)
    net.set_grid(coords or None)
    U, P = net.states["U"], net.parameters
    net.set_physics_equation("U", lambda: -P["l1"] * U * U.derivative["x"] + P["l2"] * U.derivative["xx"])
    sigma = max(noise * np.std(D["uq"]), 1e-3)  # clean data: a nominal 1e-3
    net.add_scattered_data("U", {"t": D["tq"], "x": D["xq"]}, D["uq"], sigma=sigma)
    if rough_sigma:
        net.set_initial_roughness("U", rough_sigma)
    if free_ends:  # no boundary condition is given: the end values are unknown inputs with a smoothness prior
        net.set_boundary_condition("U", "x", Unknown())
        net.set_boundary_roughness("U", 1.0)
    net.discretize("Hermite-Simpson", scaling="integral")
    return net


def estimate_ic(D, x_nodes, t_max=0.02):
    """The initial state from the data alone: a smoothing spline (smoothing chosen by generalized cross-validation)
    through the points with t <= t_max (about 60 of the 2000), averaged where an x appears more than once."""
    from scipy.interpolate import make_smoothing_spline
    m = D["tq"] <= t_max
    xs, inv = np.unique(D["xq"][m], return_inverse=True)
    us = np.bincount(inv, weights=D["uq"][m]) / np.bincount(inv)
    spline = make_smoothing_spline(xs, us)
    return spline(x_nodes), int(m.sum())


def states_on(net, x, t_new, x_new):
    """The fitted U at times t_new and positions x_new: in time by the interval's Hermite cubic (the collocation's own
    polynomial, slopes from the collocated equations), in space by a cubic spline through the nodes."""
    X, th = net._flat_to_vec(jnp.asarray(x))
    F = net.colloc_rhs(net.t_nodes, X, net._theta_full(th))
    Ut = np.asarray(net.states_at(jnp.asarray(t_new), X, F)["U"])
    xr = np.asarray(net.coords["x"])
    return np.stack([CubicSpline(xr, row)(x_new) for row in Ut])


def run_colloc(D, noise, factors=(4,), weights=(1e6,), max_iter=50, rough_sigma=10.0, solver="gauss-newton",
               precond=None, lbfgs_iter=20000, stage_time=None, init="forward", al_rounds=0, stage_tol=1e-6,
               adapt=(), adapt_share=0.5, profile=False, tune_prior=False, free_ends=False, tune_iter=25,
               time_nodes=None):
    """Continuation: solve on the first grid from the data interpolated onto it, then each later stage (a finer grid
    and/or a larger physics weight) from the previous solution interpolated onto its grid.

    solver 'gauss-newton' (sparse Levenberg-Marquardt) or 'lbfgs' (everything is loss and gradient evaluations: the
    GPU-friendly path). init 'forward' (default) starts the first grid from a forward solve: the initial state
    estimated from the earliest data (estimate_ic), integrated with the starting parameters, so the states start smooth
    and consistent with the discretized equations; 'data' starts from the scattered data interpolated onto the grid.
    adapt: node counts of stretched grids solved after the uniform ones, each placed by equidistribute() from the
    previous solution (adapt_share: the fraction of nodes that follow the gradient).
    time_nodes: with adapt, each adapted stage also gets this many time nodes, placed where the previous solution
    leaves the largest physics residual between its collocation points (Network.collocation_error,
    place_time_nodes); otherwise the time nodes stay at the data's times.
    tune_prior: after the last grid, choose the roughness prior strength by maximizing the Laplace evidence
    (gauss_newton.Session.tune_roughness), refitting with warm starts on the same mesh.
    al_rounds > 0: after the last grid has converged, that many augmented-Lagrangian rounds on it
    (Network.update_multipliers, then minimize again), which enforce the discretized physics exactly so the states
    cannot follow the noise. precond 'diag' rescales the unknowns for L-BFGS by the square roots of the diagonal of J^T J at
    the start of each stage (column norms of the Jacobian: computable with the same colored JVPs on a GPU)."""
    hist, t_off, it_off, prev = [], 0.0, 0, None
    stages = [(f, w, None) for f, w in zip(factors, weights)] + [(None, weights[-1], n) for n in adapt]
    prev_net = prev_x = None
    for k_stage, (f, weight, n_adapt) in enumerate(stages):
        t_build = time.time()
        x_nodes = t_new = None
        if n_adapt and time_nodes:
            r = prev_net.collocation_error(prev_x)
            t_new, tratio = place_time_nodes(np.asarray(prev_net.t_nodes), r, time_nodes)
            dts = np.diff(t_new)
            print(f"  adapted time grid: {time_nodes} nodes (was {len(prev_net.t_nodes)}), largest interval residual "
                  f"{r.max():.2e}, steps {dts.min():.4f}..{dts.max():.4f}, neighbour ratio <= {tratio:.2f}",
                  flush=True)
        if n_adapt:
            x_nodes, ratio = equidistribute(prev[0], prev[1], n_adapt, share=adapt_share)
            f = f"a{n_adapt}"
            hmin = np.diff(x_nodes).min()
            print(f"  adapted grid: {n_adapt} nodes, smallest cell {hmin:.2e} (uniform {2 / (n_adapt - 1):.2e}), "
                  f"neighbour ratio <= {ratio:.2f}", flush=True)
        net = build_colloc(D, noise, f if not n_adapt else None, rough_sigma, x_nodes, free_ends, t_new)
        net.p_weight = weight
        tg, xg = np.meshgrid(np.asarray(net.t_nodes), net.coords["x"], indexing="ij")
        if prev is None:
            th0 = {"l1": 0.0, "l2": np.exp(-6.0)}  # the PINN's starting guess
            if init == "forward":
                from simul_solve.forward import ForwardSolver
                ic, n_ic = estimate_ic(D, np.asarray(net.coords["x"]))
                x = ForwardSolver(net).initial_guess(th0, X0={"U": ic})
                jax.block_until_ready(x)
                print(f"  forward-solve start: initial state from {n_ic} points (t <= 0.02), "
                      f"{time.time() - t_build:.1f} s", flush=True)
            else:  # the scattered data interpolated onto the grid (nearest-neighbour outside their hull)
                pts = np.c_[D["tq"], D["xq"]]
                U0 = griddata(pts, D["uq"], (tg, xg), method="linear")
                U0 = np.where(np.isnan(U0), griddata(pts, D["uq"], (tg, xg), method="nearest"), U0)
                x = net._vec_to_flat({"U": U0}, th0)
        else:
            xp, Up, th0 = prev
            U0 = states_on(prev_net, prev_x, np.asarray(net.t_nodes), np.asarray(net.coords["x"]))
            x = net._vec_to_flat({"U": U0}, th0)
        report = lambda p: errors(*[net._flat_to_vec(p)[1][k] for k in ("l1", "l2")])
        def minimize(x):
            if solver == "gauss-newton":
                if profile:
                    print(f"    [profile] stage {f}:", flush=True)
                return levenberg_marquardt(net, x, max_iter=max_iter, tol=1e-10, report=report, verbose=False,
                                           batch=32, profile=profile)
            scale = np.ones(np.size(x))
            if precond == "diag":
                from simul_solve.gauss_newton import SparseJacobian
                J = SparseJacobian(net, batch=32)(np.asarray(x))
                col = np.sqrt(np.asarray(J.multiply(J).sum(axis=0)).ravel())
                scale = 1.0 / np.maximum(col, 1e-8 * col.max())
            sc = jnp.asarray(scale)
            fun = jax.jit(lambda z: net.obj_func(z * sc))
            z, h = lbfgs_history(fun, jnp.asarray(x) / sc, lbfgs_iter, 500, lambda z: report(z * sc), tol=1e-10,
                                 time_limit=stage_time, memory=20, rel_tol=stage_tol)
            print(f"    x{f}: {h[-1]['iter']} L-BFGS it in {h[-1]['time']:.0f} s "
                  f"({1e3 * h[-1]['time'] / max(h[-1]['iter'], 1):.1f} ms/it), "
                  f"lambda2 err {h[-1]['e2']:.3f}%", flush=True)
            return z * sc, h

        def field_error(x):
            return float(np.linalg.norm(states_on(net, x, D["t"], D["x"]) - D["U"]) / np.linalg.norm(D["U"]))

        x, h = minimize(x)
        if al_rounds and k_stage == len(stages) - 1:  # exact physics on the final grid
            print(f"    penalty solution: field error {field_error(x):.3e}", flush=True)
            for k in range(al_rounds):
                c = net.update_multipliers(jnp.asarray(x))
                x, h2 = minimize(x)
                h = h + [dict(r, time=r["time"] + h[-1]["time"], iter=r["iter"] + h[-1]["iter"]) for r in h2[1:]] \
                    if len(h2) > 1 else h
                c_new = float(jnp.sqrt(sum(jnp.sum(v ** 2) for v in net.scaled_defects(jnp.asarray(x)).values())))
                print(f"    AL round {k + 1}: physics residual {c:.2e} -> {c_new:.2e}, lambda1 {h[-1]['lambda1']:.6f}, "
                      f"lambda2 {h[-1]['lambda2']:.7f} ({h[-1]['e2']:.3f}%), field error {field_error(x):.3e}",
                      flush=True)
        t_off += time.time() - t_build - h[-1]["time"]  # count the setup too
        for r in h[(1 if hist else 0):]:
            hist.append(dict(r, time=r["time"] + t_off, iter=r["iter"] + it_off, nx_factor=f, p_weight=weight))
        t_off, it_off = hist[-1]["time"], hist[-1]["iter"]
        X, th = net._flat_to_vec(jnp.asarray(x))
        prev = (np.asarray(net.coords["x"]), np.asarray(X["U"]), {k: float(v) for k, v in th.items()})
        prev_net, prev_x = net, np.asarray(x)
        print(f"  grid x{f} ({X['U'].shape[1]} nodes x {X['U'].shape[0]} times), p_weight {weight:.0e}: {h[-1]['iter']} it, total {hist[-1]['time']:.1f} s, "
              f"lambda1 {hist[-1]['lambda1']:.6f} ({hist[-1]['e1']:.3f}%), lambda2 {hist[-1]['lambda2']:.7f} "
              f"({hist[-1]['e2']:.3f}%)", flush=True)
    if tune_prior:
        from simul_solve.gauss_newton import Session
        t_tune = time.time()
        print(f"  prior strength by evidence (start sigma {rough_sigma:g}): field error {field_error(x):.3e}",
              flush=True)
        ses = Session(net)
        x, th_hist = ses.tune(np.asarray(x), report=report, verbose=True, iterations=tune_iter)
        ses.close()
        last = th_hist[-1]
        t_off = hist[-1]["time"] + time.time() - t_tune
        hist.append(dict(last, time=t_off, iter=hist[-1]["iter"] + sum(r["refit_iterations"] for r in th_hist),
                         nx_factor="evidence", p_weight=weights[-1]))
        X, th = net._flat_to_vec(jnp.asarray(x))
        prev = (np.asarray(net.coords["x"]), np.asarray(X["U"]), {k: float(v) for k, v in th.items()})
        prev_net, prev_x = net, np.asarray(x)
        sig = {k: round(v["sigma_new"], 4) for k, v in last["states"].items()}
        sig.update({f"{k} ends": round(v["sigma_new"], 4) for k, v in (last.get("boundaries") or {}).items()})
        print(f"  evidence: sigma {sig} after {len(th_hist)} steps, {time.time() - t_tune:.1f} s, "
              f"lambda1 {last['lambda1']:.6f} ({last['e1']:.3f}%), lambda2 {last['lambda2']:.7f} ({last['e2']:.3f}%), "
              f"field error {field_error(x):.3e}", flush=True)
    np.save(os.path.join(HERE, "results", f"burgers_colloc_U_noise{noise:g}.npy"), prev[1])
    U_grid = states_on(prev_net, prev_x, D["t"], D["x"])
    np.save(os.path.join(HERE, "results", f"field_colloc_noise{noise:g}_seed{D['seed']}.npy"), U_grid)
    u_err = np.linalg.norm(U_grid - D["U"]) / np.linalg.norm(D["U"])
    return hist, float(u_err), {k: float(v) for k, v in net.loss_terms(jnp.asarray(x)).items()}


# ------------------------------------------------------------------------------------------------------ PINN
def run_pinn(D, seed, max_iter=50000, chunk=1000, time_limit=None):
    layers = [2] + [20] * 8 + [1]
    lb = jnp.array([D["t"].min(), D["x"].min()])
    ub = jnp.array([D["t"].max(), D["x"].max()])
    net0 = init_mlp(jax.random.PRNGKey(seed), layers)
    theta0 = {"net": net0, "l1": jnp.array(0.0), "l2": jnp.array(-6.0)}
    p0, unravel = flatten(theta0)
    tq, xq, uq = jnp.asarray(D["tq"]), jnp.asarray(D["xq"]), jnp.asarray(D["uq"])

    def u_fn(params, t, x):
        return mlp(params, jnp.stack([t, x]), lb, ub)[0]

    def residual(th, t, x):
        u = u_fn(th["net"], t, x)
        u_t = jax.grad(u_fn, 1)(th["net"], t, x)
        u_x = jax.grad(u_fn, 2)(th["net"], t, x)
        u_xx = jax.grad(jax.grad(u_fn, 2), 2)(th["net"], t, x)
        return u_t + th["l1"] * u * u_x - jnp.exp(th["l2"]) * u_xx

    @jax.jit
    def loss(p):
        th = unravel(p)
        u = jax.vmap(u_fn, (None, 0, 0))(th["net"], tq, xq)
        f = jax.vmap(residual, (None, 0, 0))(th, tq, xq)
        return jnp.mean((u - uq) ** 2) + jnp.mean(f ** 2)

    report = lambda p: errors(unravel(p)["l1"], jnp.exp(unravel(p)["l2"]))
    p, hist = lbfgs_history(loss, p0, max_iter, chunk, report, tol=1e-12, time_limit=time_limit)
    th = unravel(p)
    T, X = np.meshgrid(D["t"], D["x"], indexing="ij")
    u_pred = np.asarray(jax.vmap(u_fn, (None, 0, 0))(th["net"], jnp.asarray(T.ravel()), jnp.asarray(X.ravel())))
    u_err = np.linalg.norm(u_pred.reshape(T.shape) - D["U"]) / np.linalg.norm(D["U"])
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    np.save(os.path.join(HERE, "results", f"field_pinn_noise{D['noise']:g}_seed{D['seed']}.npy"), u_pred.reshape(T.shape))
    print(f"  PINN: {hist[-1]['iter']} it, {hist[-1]['time']:.1f} s, lambda1 {hist[-1]['lambda1']:.6f} "
          f"({hist[-1]['e1']:.3f}%), lambda2 {hist[-1]['lambda2']:.7f} ({hist[-1]['e2']:.3f}%)", flush=True)
    return hist, float(u_err), {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["colloc", "pinn"], required=True)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=50000)
    ap.add_argument("--time-limit", type=float)
    ap.add_argument("--factors", default="4", help="collocation: grids (physics nodes per data spacing in x), "
                    "coarse to fine, e.g. 4,8,16; fractions give grids coarser than the data, e.g. 0.25,1,4")
    ap.add_argument("--weights", default=None, help="collocation: physics weight per stage (default 1e6 each)")
    ap.add_argument("--rough-sigma", type=float, default=10.0, help="collocation: initial-roughness prior, typical curvature (0: none)")
    ap.add_argument("--gn-iter", type=int, default=50, help="collocation: Gauss-Newton iterations per stage")
    ap.add_argument("--solver", choices=["gauss-newton", "lbfgs"], default="gauss-newton")
    ap.add_argument("--precond", choices=["none", "diag"], default="none", help="collocation L-BFGS: rescaling")
    ap.add_argument("--lbfgs-iter", type=int, default=20000, help="collocation L-BFGS: iterations per stage")
    ap.add_argument("--stage-time", type=float, default=None, help="collocation L-BFGS: seconds per stage")
    ap.add_argument("--adapt", default="", help="collocation: node counts of adapted (stretched) grids solved after "
                    "the uniform --factors grids, e.g. 257 or 257,513")
    ap.add_argument("--time-nodes", type=int, default=None,
                    help="collocation: time nodes of the adapted stages, placed by the collocation error")
    ap.add_argument("--adapt-share", type=float, default=0.5,
                    help="collocation: fraction of adapted-grid nodes that follow the gradient")
    ap.add_argument("--tune-prior", action="store_true",
                    help="collocation: choose the initial-state prior strength by maximizing the evidence")
    ap.add_argument("--tune-iter", type=int, default=25, help="collocation: most evidence steps")
    ap.add_argument("--free-ends", action="store_true",
                    help="collocation: treat the boundary values as unknown inputs (no hidden boundary condition) "
                    "with a smoothness prior in time; --tune-prior then also tunes that prior")
    ap.add_argument("--profile", action="store_true",
                    help="collocation, Gauss-Newton: print where each stage's time goes")
    ap.add_argument("--al-rounds", type=int, default=0,
                    help="collocation: augmented-Lagrangian rounds on the last grid (exact physics; use with noise)")
    ap.add_argument("--stage-tol", type=float, default=1e-6,
                    help="collocation L-BFGS: stop a stage when 500 iterations lower the loss by less than this")
    ap.add_argument("--init", choices=["forward", "data"], default="forward",
                    help="collocation: start from a forward solve (default) or from the data interpolated")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    D = load_data(a.noise, a.seed)
    print(f"Burgers inverse, {a.method}, noise {a.noise:.0%}, seed {a.seed}", flush=True)
    t0 = time.time()
    if a.method == "colloc":
        os.makedirs(a.out, exist_ok=True)
        factors = [float(f) for f in a.factors.split(",")]
        factors = [int(f) if f == int(f) else f for f in factors]
        weights = [float(w) for w in a.weights.split(",")] if a.weights else [1e6] * len(factors)
        hist, u_err, terms = run_colloc(D, a.noise, factors, weights, a.gn_iter, rough_sigma=a.rough_sigma,
                                        solver=a.solver, precond=None if a.precond == "none" else a.precond,
                                        lbfgs_iter=a.lbfgs_iter, stage_time=a.stage_time, init=a.init,
                                        al_rounds=a.al_rounds, stage_tol=a.stage_tol,
                                        adapt=[int(n) for n in a.adapt.split(",") if n], adapt_share=a.adapt_share,
                                        time_nodes=a.time_nodes,
                                        profile=a.profile, tune_prior=a.tune_prior, free_ends=a.free_ends,
                                        tune_iter=a.tune_iter)
    else:
        hist, u_err, terms = run_pinn(D, a.seed, a.max_iter, time_limit=a.time_limit)
    print(f"  total {time.time() - t0:.1f} s, relative L2 error of u on the 256 x 100 grid {u_err:.3e}")
    os.makedirs(a.out, exist_ok=True)
    tag = f"_f{a.factors.replace(',', '-')}" + (f"_w{a.weights.replace(',', '-')}" if a.weights else "") \
        + (f"_lbfgs-{a.precond}" if a.solver == "lbfgs" else "") + ("_init-data" if a.init == "data" else "") + (f"_al{a.al_rounds}" if a.al_rounds else "") \
        + (f"_adapt{a.adapt.replace(',', '-')}" if a.adapt else "") + ("_evidence" if a.tune_prior else "") + ("_free" if a.free_ends else "") + (f"_t{a.time_nodes}" if a.time_nodes else "") \
        if a.method == "colloc" else ""
    with open(os.path.join(a.out, f"burgers_{a.method}_noise{a.noise:g}_seed{a.seed}{tag}.json"), "w") as f:
        json.dump(dict(problem="burgers_inverse", method=a.method, noise=a.noise, seed=a.seed, u_rel_l2=u_err, args=vars(a),
                       loss_terms=terms, history=hist), f, indent=1)


if __name__ == "__main__":
    main()
