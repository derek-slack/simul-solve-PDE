"""One-to-one reproduction of arXiv:2506.12922 (Singh, Jiwari, Vikram, Saini, "PINNs Algorithmic Framework for
Simulation of Nonlinear Burgers' Type Models") with the collocation method of this repository.

The paper solves five forward problems with a PINN: physics residual + 10 x initial-condition + 10 x boundary-condition
losses, initial and boundary data taken from the exact solutions. Here the same problems are posed the same way
(physics + initial + boundary losses, no interior data) and solved by Hermite-Simpson collocation on a grid.
Errors against the exact solutions are reported at the paper's times, next to the paper's PINN numbers.

Each run also prints the error of a method-of-lines forward solve (diffrax) on the same spatial grid. That is the
spatial-discretization floor: the collocation error should approach it once the optimizer has converged.

What the paper does not state, and what is chosen here (all can be changed on the command line):
  * time ranges: up to the largest reported time (Ex 1, 2: 10; Ex 3: 1; Ex 4: 1; Ex 5: 8)
  * R for Examples 4 and 5 (not given in the paper): --R4 (default 80), --R5 (default 100)
  * the error norms (not defined in the paper): L-infinity = max |e| over the grid at that time;
    L2 = sqrt(h * sum e^2) (spacing-weighted, the usual choice in the papers Tables 5.2-5.3 compare with);
    RMS = sqrt(mean e^2) is printed too
  * Example 2: the printed exact solution does not satisfy the printed PDE (see --ex2). 'printed' reproduces the
    paper literally (initial and boundary data from the printed solution, errors against it); 'consistent' uses an
    exact solution of the printed PDE with the same amplitude 0.05 and wavenumber 0.00625:
        u = 0.05 + 0.0070876 tanh(0.00625 (x + 0.0881818 t)),  v = 0.0590909 + 0.0083763 tanh(same)

Usage (from the repository root):
  python examples_new_method/paper_2506_12922.py --example 1
  python examples_new_method/paper_2506_12922.py --example all --maxiter 50000
  python examples_new_method/paper_2506_12922.py --example 2 --ex2 consistent --nx 81 --nt 201
"""

import argparse
import os
import sys
import time

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.PhysicalNetwork import Network, Mesh, Solver  # noqa: E402
from src.boundary import Dirichlet  # noqa: E402

# ------------------------------------------------------------------------------------------- paper's numbers
# Table 5.1 (Example 1): t -> (u Linf, u L2, v Linf, v L2)
PAPER_EX1 = {0.5: (7.4050e-03, 3.3142e-03, 8.7591e-03, 3.8617e-03), 1.0: (1.0338e-02, 4.3086e-03, 1.0449e-02, 4.2649e-03),
             5.0: (6.4977e-03, 3.8595e-03, 5.3947e-03, 2.9185e-03), 10.0: (3.4999e-03, 1.8519e-03, 3.5661e-03, 1.8522e-03)}
# Tables 5.2 / 5.3 (Example 2), PINN columns: t -> (Linf, L2); other methods for reference
PAPER_EX2_U = {0.5: (3.2962e-4, 2.5975e-4), 1.0: (3.2357e-4, 2.6682e-4), 5.0: (4.1237e-4, 2.4964e-4), 10.0: (2.5434e-4, 1.5171e-4)}
PAPER_EX2_V = {0.5: (6.4322e-4, 6.0488e-4), 1.0: (6.5330e-4, 6.0512e-4), 5.0: (7.0377e-4, 5.2899e-4), 10.0: (6.3846e-4, 4.9401e-4)}
OTHERS_EX2_U = {"Bak": {0.5: (5.6194e-4, 5.7744e-4), 1.0: (1.2083e-3, 2.3460e-4), 5.0: (6.0644e-3, 6.0584e-3), 10.0: (1.1633e-2, 1.1365e-2)},
                "Ahmad": {0.5: (2.1840e-4, 2.2440e-4), 1.0: (4.3681e-4, 4.4886e-4), 5.0: (2.1844e-3, 2.2464e-3), 10.0: (4.3694e-3, 4.4981e-3)}}
OTHERS_EX2_V = {"Bak": {0.5: (4.8567e-4, 4.3123e-4), 1.0: (1.0169e-3, 9.1399e-4), 5.0: (4.6046e-3, 4.3400e-3), 10.0: (8.2233e-3, 7.9933e-3)},
                "Ahmad": {0.5: (2.5169e-4, 2.5955e-4), 1.0: (5.0343e-4, 5.1920e-4), 5.0: (2.5190e-3, 2.5996e-3), 10.0: (5.0426e-3, 5.2084e-3)}}


# -------------------------------------------------------------------------------------------------- problems
def problem(ex, args):
    """Returns a dict: domain, times, exact(name, t, x[, y]), equations (sympy builders), constants."""
    if ex == 1:
        ex_u = lambda t, x: jnp.exp(-t) * jnp.sin(x)
        return dict(dims=["x"], dom={"x": (-np.pi, np.pi)}, t_end=10.0, times=[0.5, 1.0, 5.0, 10.0],
                    exact={"U": ex_u, "V": ex_u}, const={},
                    eqs=lambda U, V, c: {"U": U.d("xx") + 2*U.s*U.d("x") - (U.d("x")*V.s + U.s*V.d("x")),
                                         "V": V.d("xx") + 2*V.s*V.d("x") - (U.d("x")*V.s + U.s*V.d("x"))})
    if ex == 2:
        if args.ex2 == "printed":
            arg = lambda t, x: -0.00625 * (x + 0.0125 * t)
            eu = lambda t, x: 0.05 * (1 - jnp.tanh(arg(t, x)))
            ev = lambda t, x: 0.05 * (-0.5 - jnp.tanh(arg(t, x)))
        else:
            al, be, a, k = 0.1, 0.3, 0.05, 0.00625
            b, e = k*(1 + al)/(1 - al*be), k*(1 + be)/(1 - al*be)
            d, c = a*(1 + be)/(1 + al), 2*a*al*(1 + be)/(1 + al) - 2*a
            eu = lambda t, x: a + b * jnp.tanh(k * (x - c * t))
            ev = lambda t, x: d + e * jnp.tanh(k * (x - c * t))
        return dict(dims=["x"], dom={"x": (-10.0, 10.0)}, t_end=10.0, times=[0.5, 1.0, 5.0, 10.0],
                    exact={"U": eu, "V": ev}, const={},
                    eqs=lambda U, V, c: {"U": U.d("xx") + 2*U.s*U.d("x") - 0.1*(U.d("x")*V.s + U.s*V.d("x")),
                                         "V": V.d("xx") + 2*V.s*V.d("x") - 0.3*(U.d("x")*V.s + U.s*V.d("x"))})
    if ex == 3:
        eps = 1.0 / args.R3
        ex_u = lambda t, x: jnp.exp(-eps * np.pi**2 * t) * jnp.cos(np.pi * x)
        return dict(dims=["x"], dom={"x": (0.0, 1.0)}, t_end=1.0, times=[0.1, 0.3, 0.5, 0.7, 1.0],
                    exact={"U": ex_u, "V": ex_u}, const={"eps": eps},
                    eqs=lambda U, V, c: {"U": c["eps"]*U.d("xx") - 2*U.s*U.d("x") + (U.d("x")*V.s + U.s*V.d("x")),
                                         "V": c["eps"]*V.d("xx") - 2*V.s*V.d("x") + (U.d("x")*V.s + U.s*V.d("x"))})
    if ex == 4:
        R = args.R4
        ex_u = lambda t, x, y: 1.0 / (1.0 + jnp.exp(R * (x + y - t) / 2.0))
        return dict(dims=["x", "y"], dom={"x": (0.0, 1.0), "y": (0.0, 1.0)}, t_end=1.0, times=[0.0, 1.0],
                    exact={"U": ex_u}, const={"R": R},
                    eqs=lambda U, V, c: {"U": (U.d("xx") + U.d("yy"))/c["R"] - U.s*U.d("x") - U.s*U.d("y")})
    if ex == 5:
        R = args.R5
        s = lambda t, x, y: 1.0 / (1.0 + jnp.exp(R * (4*y - 4*x - t) / 32.0))
        return dict(dims=["x", "y"], dom={"x": (0.0, 1.0), "y": (0.0, 1.0)}, t_end=8.0, times=[2.0, 8.0],
                    exact={"U": lambda t, x, y: 0.75 - 0.25 * s(t, x, y), "V": lambda t, x, y: 0.75 + 0.25 * s(t, x, y)},
                    const={"R": R},
                    eqs=lambda U, V, c: {"U": (U.d("xx") + U.d("yy"))/c["R"] - U.s*U.d("x") - V.s*U.d("y"),
                                         "V": (V.d("xx") + V.d("yy"))/c["R"] - U.s*V.d("x") - V.s*V.d("y")})
    raise ValueError(ex)


class Sym:
    """Short handles for writing the equations: X.s is the state symbol, X.d('xx') a derivative symbol."""

    def __init__(self, state):
        self.s, self._st = state.sym, state

    def d(self, key):
        return self._st.derivative[key]


# ------------------------------------------------------------------------------------------------- build
def build(ex, args):
    P = problem(ex, args)
    dims, names = P["dims"], list(P["exact"])
    n_sp = args.nx if len(dims) == 1 else args.nxy
    n_t = args.nt if args.nt else int(round(P["t_end"] / args.dt)) + 1
    net = Network()
    dom = [{"Physics Min Max": [0.0, P["t_end"]]}] + [{"Physics Min Max": list(P["dom"][d])} for d in dims]
    dopts = [{"Num PLP": n_t, "Num DLP": 0}] + [{"Num PLP": n_sp, "Num DLP": 0} for _ in dims]
    net.create_states(names, [["t"] + dims] * len(names), [dom] * len(names),
                      [{"Num PLP": n_t, "Num DLP": 0}] * len(names), [dopts] * len(names))
    net.set_constants(P["const"])
    Mesh({"spacing": "Regular"}).build_from_network(net)
    coords = {d: jnp.asarray(net.coords[d]) for d in dims}

    # Dirichlet data from the exact solution on every boundary
    for name, f in P["exact"].items():
        for d in dims:
            lo, hi = coords[d][0], coords[d][-1]
            if len(dims) == 1:
                left = Dirichlet(lambda t, th, u, f=f, lo=lo: f(t, lo))
                right = Dirichlet(lambda t, th, u, f=f, hi=hi: f(t, hi))
            else:
                other = coords["y" if d == "x" else "x"]

                def side(val, f=f, d=d, other=other):
                    if d == "x":   # slice over y: shape (m, ny)
                        return Dirichlet(lambda t, th, u: f(t[:, None], val, other[None, :]))
                    return Dirichlet(lambda t, th, u: f(t[:, None], other[None, :], val))   # slice over x
                left, right = side(lo), side(hi)
            net.set_boundary_condition(name, d, (left, right))

    # initial conditions from the exact solution
    mesh_sp = jnp.meshgrid(*[coords[d] for d in dims], indexing="ij")
    for name, f in P["exact"].items():
        net.set_initial_condition(name, f(0.0, *mesh_sp))

    syms = [Sym(net.states[n]) for n in names] + [None] * (2 - len(names))
    csym = {k: net.constant_symbols[k] for k in P["const"]}
    eqs = P["eqs"](syms[0], syms[1], csym)
    for name, expr in eqs.items():
        net.set_physics_equation(name, lambda expr=expr: expr)
    net.p_weight, net.bc_weight, net.ic_weight = args.p_weight, args.bc_weight, args.ic_weight
    net.discretize()
    return net, P, dims, names, coords


def exact_on_grid(P, name, t, dims, coords):
    mesh_sp = jnp.meshgrid(*[coords[d] for d in dims], indexing="ij")
    return np.asarray(P["exact"][name](t, *mesh_sp))


def norms(err, dims, coords):
    h = np.prod([float(coords[d][1] - coords[d][0]) for d in dims])
    return np.max(np.abs(err)), np.sqrt(h * np.sum(err ** 2)), np.sqrt(np.mean(err ** 2))


# ------------------------------------------------------------------------------------------------- run
def run(ex, args):
    net, P, dims, names, coords = build(ex, args)
    t_nodes = np.asarray(net.t_nodes)
    n_unknowns = sum(st.n_points for st in net.states.values())
    print(f"\n=== Example {ex}" + (f" ({args.ex2})" if ex == 2 else "") +
          f": grid {len(t_nodes)} times x {' x '.join(str(len(coords[d])) for d in dims)}, "
          f"{len(names)} state(s), {n_unknowns} unknowns")

    # initial guess: the initial condition repeated in time (no forward solve), as a PINN starts from scratch
    X0 = {n: np.repeat(exact_on_grid(P, n, 0.0, dims, coords)[None], len(t_nodes), axis=0) for n in names}
    if args.init == "forward":
        from src.forward import ForwardSolver
        X0 = ForwardSolver(net).solve({})
    x0 = net._vec_to_flat(X0, {})

    solver = Solver(net, "l-bfgs", {"maxiter": args.maxiter, "atol": args.atol})
    t0 = time.time()
    p = solver.fit(x0)
    jax.block_until_ready(p)
    wall = time.time() - t0
    X, _ = net._flat_to_vec(p)
    L = {k: float(v) for k, v in net.loss_terms(p).items()}
    print(f"collocation: {wall:.1f} s, {solver.result['iterations']} iterations "
          f"(maxiter {args.maxiter}), grad norm {solver.result['grad_norm']:.2e}, loss terms {L}")
    if solver.result["iterations"] >= args.maxiter:
        print("  WARNING: hit maxiter; the errors below include an unconverged optimization")

    Xf = None
    if not args.no_forward:
        from src.forward import ForwardSolver
        t1 = time.time()
        Xf = ForwardSolver(net).solve({})
        print(f"forward method-of-lines reference (same spatial grid): {time.time() - t1:.1f} s")

    rows = []
    for tq in P["times"]:
        k = int(np.argmin(np.abs(t_nodes - tq)))
        if abs(t_nodes[k] - tq) > 1e-9:
            print(f"  t = {tq} is not a time node (nearest {t_nodes[k]:.4g}); choose --dt so it is")
            continue
        for n in names:
            ex_ = exact_on_grid(P, n, tq, dims, coords)
            c = norms(np.asarray(X[n][k]) - ex_, dims, coords)
            f = norms(np.asarray(Xf[n][k]) - ex_, dims, coords) if Xf is not None else (np.nan,) * 3
            rows.append((tq, n, c, f))

    print(f"\n{'t':>5} {'var':>3} | {'colloc Linf':>11} {'colloc L2':>10} {'colloc RMS':>10} | {'MOL Linf':>10} "
          f"{'MOL L2':>10} | {'paper Linf':>10} {'paper L2':>10}")
    for tq, n, c, f in rows:
        pl = paper_value(ex, args, tq, n)
        print(f"{tq:>5g} {('u' if n == 'U' else 'v'):>3} | {c[0]:>11.3e} {c[1]:>10.3e} {c[2]:>10.3e} | "
              f"{f[0]:>10.3e} {f[1]:>10.3e} | " + (f"{pl[0]:>10.3e} {pl[1]:>10.3e}" if pl else f"{'-':>10} {'-':>10}"))
    if ex == 2:
        print("\nOther methods in the paper's Tables 5.2/5.3 (Linf, L2):")
        for n, tab in (("u", OTHERS_EX2_U), ("v", OTHERS_EX2_V)):
            for meth, vals in tab.items():
                print(f"  {n} {meth:6s}: " + "  ".join(f"t={tq:g}: {a:.2e}, {b:.2e}" for tq, (a, b) in vals.items()))
        if args.ex2 == "printed":
            print("  Note: with --ex2 printed the errors include the inconsistency of the printed exact solution.")
    return rows


def paper_value(ex, args, tq, n):
    if ex == 1 and tq in PAPER_EX1:
        a = PAPER_EX1[tq]
        return (a[0], a[1]) if n == "U" else (a[2], a[3])
    if ex == 2 and args.ex2 == "printed":
        tab = PAPER_EX2_U if n == "U" else PAPER_EX2_V
        return tab.get(tq)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--example", default="all", help="1-5 or 'all'")
    ap.add_argument("--nx", type=int, default=81, help="spatial nodes, 1D examples")
    ap.add_argument("--nxy", type=int, default=41, help="spatial nodes per dimension, 2D examples")
    ap.add_argument("--dt", type=float, default=0.05, help="time step (reported times must be nodes)")
    ap.add_argument("--nt", type=int, help="number of time nodes (overrides --dt)")
    ap.add_argument("--ex2", choices=["printed", "consistent"], default="printed")
    ap.add_argument("--R3", type=float, default=1e6, help="Reynolds number, Example 3 (paper: 1e6)")
    ap.add_argument("--R4", type=float, default=80.0, help="R for Example 4 (not stated in the paper)")
    ap.add_argument("--R5", type=float, default=100.0, help="R for Example 5 (not stated in the paper)")
    ap.add_argument("--maxiter", type=int, default=20000)
    ap.add_argument("--atol", type=float, default=1e-10, help="L-BFGS gradient-norm tolerance")
    ap.add_argument("--p-weight", type=float, default=1.0)
    ap.add_argument("--bc-weight", type=float, default=10.0, help="paper uses 10 for its BC loss")
    ap.add_argument("--ic-weight", type=float, default=10.0, help="paper uses 10 for its IC loss")
    ap.add_argument("--init", choices=["ic", "forward"], default="ic",
                    help="'ic': initial condition repeated in time (default); 'forward': a forward solve")
    ap.add_argument("--no-forward", action="store_true", help="skip the method-of-lines reference")
    args = ap.parse_args(argv)
    exs = [1, 2, 3, 4, 5] if args.example == "all" else [int(e) for e in args.example.split(",")]
    for ex in exs:
        run(ex, args)


if __name__ == "__main__":
    main()
