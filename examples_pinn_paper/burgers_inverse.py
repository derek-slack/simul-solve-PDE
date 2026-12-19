"""Burgers inverse problem of Raissi, Perdikaris & Karniadakis (2019), Section 4.1 (continuous-time identification).

    u_t + lambda1 u u_x - lambda2 u_xx = 0,  x in [-1, 1], t in [0, 0.99];  true lambda1 = 1, lambda2 = 0.01/pi

Data: N = 2000 points drawn at random from the 256 x 100 reference solution (burgers_shock.mat), with 0% or 1% noise
(noise = 0.01 * std(u) * randn, as in the original code). No initial or boundary conditions are given to either
method. Both start from lambda1 = 0, lambda2 = exp(-6), as in the original code.

Collocation: U on a space-time grid, Hermite-Simpson in time, central differences in space, scattered-data term
(cubic Hermite in time, cubic Lagrange in space: the data need not lie on nodes), 'integral' scaling, Gauss-Newton
(Levenberg-Marquardt). The default run starts from a forward solve on a uniform grid coarser than the data, then
refines on grids placed from each solution (--adapt in x, --time-nodes in t), so the final nodes do not coincide with
the reference grid. A weak roughness prior on the unobserved initial state stands in for a network's built-in
smoothness (diffusion leaves its fine scales undetermined by later data); --tune-prior sets it by the evidence.

PINN: 9 layers x 20 tanh neurons; loss = mean (u - data)^2 + mean f^2 at the data points, as in the original code,
trained with L-BFGS (optax, float64). Both run on the same machine; errors are recorded against wall time. The field
error is measured on the 256 x 100 reference grid for both (the collocation solution evaluated there by its own
Hermite cubic in time and a cubic spline in space).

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
from scipy.interpolate import griddata  # noqa: E402

from common import flatten, init_mlp, lbfgs_history, mlp  # noqa: E402
from simul_solve import Network, Unknown  # noqa: E402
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
def build_colloc(D, noise, rough_sigma, coords, free_ends=False, p_weight=1e6):
    """The model on node coordinates coords = {'t': ..., 'x': ...} (uniform or adapted)."""
    nt, nx = len(coords["t"]), len(coords["x"])
    net = Network()
    net.create_states(["U"], [["t", "x"]], [[[D["t"][0], D["t"][-1]], [-1.0, 1.0]]],
                      [{"Num PLP": nt, "Num DLP": 0}], [[{"Num PLP": nt}, {"Num PLP": nx}]])
    net.create_parameters(["l1", "l2"], transforms={"l2": "log"})
    net.set_grid(coords)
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
    net.p_weight = p_weight
    return net


def uniform_x(D, nx_factor):
    """A uniform grid with nx_factor physics nodes per data spacing (fractions: coarser than the data)."""
    return np.linspace(-1.0, 1.0, int(round((D["x"].size - 1) * nx_factor)) + 1)


def estimate_ic(D, x_nodes, t_max=0.02):
    """The initial state from the data alone: a smoothing spline (smoothing chosen by generalized cross-validation)
    through the points with t <= t_max (about 60 of the 2000), averaged where an x appears more than once."""
    from scipy.interpolate import make_smoothing_spline
    m = D["tq"] <= t_max
    xs, inv = np.unique(D["xq"][m], return_inverse=True)
    us = np.bincount(inv, weights=D["uq"][m]) / np.bincount(inv)
    spline = make_smoothing_spline(xs, us)
    return spline(x_nodes), int(m.sum())


def field_error(D, net, x):
    """Relative L2 error of the fitted u on the reference 256 x 100 grid (the solution's own Hermite cubic in time,
    a cubic spline in space: Network.evaluate)."""
    U = net.evaluate(x, D["t"], {"x": D["x"]})["U"]
    return float(np.linalg.norm(U - D["U"]) / np.linalg.norm(D["U"]))


def run_colloc(D, noise, factors=(4,), weights=(1e6,), max_iter=50, rough_sigma=10.0, solver="gauss-newton",
               precond=None, lbfgs_iter=20000, stage_time=None, init="forward", al_rounds=0, stage_tol=1e-6,
               adapt=(), adapt_share=0.5, profile=False, tune_prior=False, free_ends=False, tune_iter=25,
               time_nodes=None):
    """Continuation: solve on the first grid, then on each later grid from the previous solution carried over
    (simul_solve.refine).

    The first grid is uniform in x (factors[0]) at the data's 100 times. init 'forward' (default) starts it from a
    forward solve: the initial state estimated from the earliest data (estimate_ic), integrated with the starting
    parameters, so the states start smooth and consistent with the discretized equations; 'data' starts from the
    scattered data interpolated onto the grid. The later uniform grids (factors[1:]) are followed by adapted ones:
    adapt lists their node counts in x, placed where the previous solution is steep (adapt_share: the fraction of
    nodes that follow the gradient); time_nodes, if given, is their number of time nodes, placed where the previous
    solution leaves the largest physics residual between its collocation points.
    weights: the physics weight of each uniform stage (the adapted ones keep the last).
    solver 'gauss-newton' (sparse Levenberg-Marquardt) or 'lbfgs' (loss and gradient evaluations only). precond
    'diag' rescales the unknowns for L-BFGS by the column norms of the Jacobian.
    al_rounds > 0: after the last grid, that many augmented-Lagrangian rounds on it (Network.update_multipliers, then
    minimize again), which enforce the discretized physics exactly.
    tune_prior: after the last grid, choose the prior strengths by maximizing the Laplace evidence
    (gauss_newton.Session.tune), refitting with warm starts on the same mesh.
    Returns (history, field error, loss terms, (final network, solution))."""
    from simul_solve import refine

    t_start = time.time()
    hist = []

    def report_for(net):
        return lambda p: errors(*[net._flat_to_vec(p)[1][k] for k in ("l1", "l2")])

    def minimize(net, x, label):
        report = report_for(net)
        if solver == "gauss-newton":
            if profile:
                print(f"    [profile] stage {label}:", flush=True)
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
        print(f"    {label}: {h[-1]['iter']} L-BFGS it in {h[-1]['time']:.0f} s "
              f"({1e3 * h[-1]['time'] / max(h[-1]['iter'], 1):.1f} ms/it), lambda2 err {h[-1]['e2']:.3f}%", flush=True)
        return np.asarray(z * sc), h

    def solve_stage(net, x, label):
        """Minimize, and record the history against wall time since the start (setup included)."""
        if label.startswith("a"):
            dx, dt = np.diff(np.asarray(net.coords["x"])), np.diff(np.asarray(net.t_nodes))
            print(f"  grid {label}: {dx.size + 1} x nodes, smallest cell {dx.min():.2e} (uniform {2 / dx.size:.2e}), "
                  f"neighbour ratio <= {net.mesh.grid['x'].get('max_ratio', 1.0):.2f}; {dt.size + 1} times, steps "
                  f"{dt.min():.4f}..{dt.max():.4f}", flush=True)
        t_off = time.time() - t_start
        it_off = hist[-1]["iter"] if hist else 0
        x, h = minimize(net, x, label)
        for r in h[(1 if hist else 0):]:
            hist.append(dict(r, time=r["time"] + t_off, iter=r["iter"] + it_off, nx_factor=label,
                             p_weight=net.p_weight))
        U = net.states["U"].grid_shape
        print(f"  grid {label} ({U[1]} nodes x {U[0]} times), p_weight {net.p_weight:.0e}: {h[-1]['iter']} it, "
              f"total {hist[-1]['time']:.1f} s, lambda1 {hist[-1]['lambda1']:.6f} ({hist[-1]['e1']:.3f}%), "
              f"lambda2 {hist[-1]['lambda2']:.7f} ({hist[-1]['e2']:.3f}%)", flush=True)
        return x, h

    # first grid
    build = lambda coords, p_weight=weights[-1]: build_colloc(D, noise, rough_sigma, coords, free_ends, p_weight)
    t_data = np.linspace(D["t"][0], D["t"][-1], D["t"].size)
    net = build({"t": t_data, "x": uniform_x(D, factors[0])}, weights[0])
    th0 = {"l1": 0.0, "l2": np.exp(-6.0)}  # the PINN's starting guess
    if init == "forward":
        from simul_solve.forward import ForwardSolver
        ic, n_ic = estimate_ic(D, np.asarray(net.coords["x"]))
        x = ForwardSolver(net).initial_guess(th0, X0={"U": ic})
        jax.block_until_ready(x)
        print(f"  forward-solve start: initial state from {n_ic} points (t <= 0.02), {time.time() - t_start:.1f} s",
              flush=True)
    else:  # the scattered data interpolated onto the grid (nearest-neighbour outside their hull)
        tg, xg = np.meshgrid(np.asarray(net.t_nodes), net.coords["x"], indexing="ij")
        pts = np.c_[D["tq"], D["xq"]]
        U0 = griddata(pts, D["uq"], (tg, xg), method="linear")
        U0 = np.where(np.isnan(U0), griddata(pts, D["uq"], (tg, xg), method="nearest"), U0)
        x = net._vec_to_flat({"U": U0}, th0)
    x, _ = solve_stage(net, np.asarray(x), f"x{factors[0]}")

    # later grids: uniform ones, then adapted ones
    stages = [{"coords": {"x": uniform_x(D, f)}, "build": {"p_weight": w}} for f, w in zip(factors[1:], weights[1:])]
    stages += [{"space": n, "time_nodes": time_nodes} for n in adapt]
    labels = iter([f"x{f}" for f in factors[1:]] + [f"a{n}" for n in adapt])
    net, x, _ = refine(build, net, x, stages, solve=lambda n, x0: solve_stage(n, x0, next(labels)),
                       verbose=False, share=adapt_share)

    if al_rounds:  # exact physics on the final grid
        print(f"    penalty solution: field error {field_error(D, net, x):.3e}", flush=True)
        for k in range(al_rounds):
            c = net.update_multipliers(jnp.asarray(x))
            x, h = solve_stage(net, x, f"AL{k + 1}")
            c_new = float(jnp.sqrt(sum(jnp.sum(v ** 2) for v in net.scaled_defects(jnp.asarray(x)).values())))
            print(f"    AL round {k + 1}: physics residual {c:.2e} -> {c_new:.2e}, field error "
                  f"{field_error(D, net, x):.3e}", flush=True)
    if tune_prior:
        from simul_solve.gauss_newton import Session
        t_tune = time.time()
        print(f"  prior strength by evidence (start sigma {rough_sigma:g}): field error {field_error(D, net, x):.3e}",
              flush=True)
        ses = Session(net)
        x, th_hist = ses.tune(np.asarray(x), report=report_for(net), verbose=True, iterations=tune_iter)
        ses.close()
        last = th_hist[-1]
        hist.append(dict(last, time=time.time() - t_start,
                         iter=hist[-1]["iter"] + sum(r["refit_iterations"] for r in th_hist),
                         nx_factor="evidence", p_weight=net.p_weight))
        sig = {k: round(v["sigma_new"], 4) for k, v in last["states"].items()}
        sig.update({f"{k} ends": round(v["sigma_new"], 4) for k, v in (last.get("boundaries") or {}).items()})
        print(f"  evidence: sigma {sig} after {len(th_hist)} steps, {time.time() - t_tune:.1f} s, "
              f"lambda1 {last['lambda1']:.6f} ({last['e1']:.3f}%), lambda2 {last['lambda2']:.7f} ({last['e2']:.3f}%), "
              f"field error {field_error(D, net, x):.3e}", flush=True)
    X, _ = net._flat_to_vec(jnp.asarray(x))
    np.save(os.path.join(HERE, "results", f"burgers_colloc_U_noise{noise:g}.npy"), np.asarray(X["U"]))
    U_grid = net.evaluate(x, D["t"], {"x": D["x"]})["U"]
    np.save(os.path.join(HERE, "results", f"field_colloc_noise{noise:g}_seed{D['seed']}.npy"), U_grid)
    u_err = np.linalg.norm(U_grid - D["U"]) / np.linalg.norm(D["U"])
    return hist, float(u_err), {k: float(v) for k, v in net.loss_terms(jnp.asarray(x)).items()}, (net, x)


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
        hist, u_err, terms, _ = run_colloc(D, a.noise, factors, weights, a.gn_iter, rough_sigma=a.rough_sigma,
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
