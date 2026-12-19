"""Tests for the general PDE collocation method. Run from the repository root:  python -m pytest tests -q"""

import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from simul_solve.PhysicalNetwork import Mesh, Network, Ops, Solver, equidistribute, place_time_nodes  # noqa: E402
from simul_solve.boundary import Dirichlet, Extrapolate, Neumann, Periodic, Unknown  # noqa: E402
from simul_solve import transforms as tr  # noqa: E402


# --------------------------------------------------------------------------------------------- helpers
def one_d_network(n_z, n_t=3, z_range=(0.0, 1.0), t_range=(0.0, 1.0), time_grid=None):
    net = Network()
    net.create_states(["U"], [["t", "z"]], [[list(t_range), list(z_range)]], [{"Num PLP": n_t, "Num DLP": 0}],
                      [[{"Num PLP": n_t}, {"Num PLP": n_z}]])
    if time_grid is None:
        net.set_grid()
    else:
        Mesh({"spacing": "Custom"}).build_from_network(net, custom_spacing_physics={"t": time_grid})
    return net


def derivative_error(bc, f, df, d2f, order, n, where="all"):
    net = one_d_network(n)
    z = jnp.asarray(net.coords["z"])
    U = jnp.tile(f(z), (3, 1))
    ops = Ops(net, net.t_nodes, {}, {})
    d = ops.d(U, "z" * order, like="U", bc={"z": bc(z)})[0]
    err = jnp.abs(d - (df if order == 1 else d2f)(z))
    if where == "interior":
        err = err[1:-1]
    elif where == "boundary":
        err = err[jnp.array([0, -1])]
    return float(jnp.max(err))


f = lambda z: jnp.sin(z) + z ** 2
df = lambda z: jnp.cos(z) + 2 * z
d2f = lambda z: -jnp.sin(z) + 2.0


def rate(bc, order, where="all", n=21):
    return np.log2(derivative_error(bc, f, df, d2f, order, n, where)
                   / derivative_error(bc, f, df, d2f, order, 2 * n - 1, where))


@pytest.mark.parametrize("name,bc", [
    ("extrapolate", lambda z: Extrapolate()),
    ("neumann", lambda z: (Neumann(float(df(z[0]))), Neumann(float(df(z[-1]))))),
    ("dirichlet", lambda z: (Dirichlet(float(f(z[0]))), Dirichlet(float(f(z[-1]))))),
])
def test_first_derivative_second_order_everywhere(name, bc):
    assert rate(bc, 1) > 1.8, name


@pytest.mark.parametrize("name,bc", [
    ("extrapolate", lambda z: Extrapolate()),
    ("neumann", lambda z: (Neumann(float(df(z[0]))), Neumann(float(df(z[-1]))))),
    ("dirichlet", lambda z: (Dirichlet(float(f(z[0]))), Dirichlet(float(f(z[-1]))))),
])
def test_second_derivative_orders(name, bc):
    """Second order in the interior. At the boundary node the ghost-node second derivative is first order
    pointwise (Neumann: error h u'''/3), which still gives a second-order solution: see the forward heat test.
    At a Dirichlet node it is never used, since the node's equation is replaced by u = g."""
    assert rate(bc, 2, "interior") > 1.8, name
    if name == "neumann":
        assert rate(bc, 2, "boundary") > 0.9


def test_periodic_derivatives():
    g, dg, d2g = (lambda z: jnp.sin(2 * jnp.pi * z), lambda z: 2 * jnp.pi * jnp.cos(2 * jnp.pi * z),
                  lambda z: -(2 * jnp.pi) ** 2 * jnp.sin(2 * jnp.pi * z))
    for order in (1, 2):
        e1 = derivative_error(lambda z: Periodic(), g, dg, d2g, order, 41)
        e2 = derivative_error(lambda z: Periodic(), g, dg, d2g, order, 81)
        assert np.log2(e1 / e2) > 1.9


def test_transforms_round_trip():
    for t, v in [(tr.Log(1e-9), 3e-9), (tr.Logit(), 0.3), (tr.Bounded(-2, 5), 1.0), (tr.Identity(10.0), 7.0)]:
        assert abs(float(t.forward(t.inverse(v))) / v - 1) < 1e-12


# ------------------------------------------------------------------------------------ original interface
def test_oscillator_and_solver_options():
    """The original example's setup, with the time range stated consistently."""
    from tests.src_old_oscillator import oscillator_data
    t_data, y_data, t_phys, guess = oscillator_data()
    model = Network({"dt": 1 / 30})
    model.create_states(["X", "V"], [["t"], ["t"]], [[[0, 1]], [[0, 1]]],
                        [{"Num PLP": 31, "Num DLP": 11}, {"Num PLP": 31, "Num DLP": 0}], [{"Num PLP": 31}])
    model.create_parameters(["mu", "k"])
    model.set_grid()
    model.set_physics_equation("X", lambda: 1 * model.states["V"])
    model.set_physics_equation("V", lambda: -model.parameters["mu"] * model.states["V"]
                               - model.parameters["k"] * model.states["X"])
    model.discretize()
    solver = Solver(model, "l-bfgs", {"maxiter": 25000})
    assert solver.max_iter == 25000 and model.options["dt"] == 1 / 30
    x0 = jnp.concatenate([jnp.array([3.5, 390.0]), guess.flatten()])
    p = solver.fit(x0, {"X": y_data, "V": []})
    assert abs(float(p[0]) / 4 - 1) < 0.02 and abs(float(p[1]) / 400 - 1) < 0.01, p[:2]


# ------------------------------------------------------------------------- heat equation, sympy interface
def heat_model(D_init_transform="log", n_z=21, n_t=41, t_end=0.5):
    net = one_d_network(n_z, n_t, t_range=(0.0, t_end))
    net.create_parameters(["D"], transforms={"D": D_init_transform})
    net.set_physics_equation("U", lambda: net.parameters["D"] * net.states["U"].derivative["zz"])
    net.set_boundary_condition("U", "z", (Dirichlet(0.0), Neumann(0.0)))
    z = net.coords["z"]
    net.set_initial_condition("U", jnp.sin(jnp.pi * z / 2))
    net.discretize()
    return net


def heat_exact(D, t, z):
    return np.exp(-D * np.pi ** 2 / 4 * t)[:, None] * np.sin(np.pi * np.asarray(z) / 2)[None, :]


def test_forward_solver_heat_equation_second_order():
    from simul_solve.forward import ForwardSolver
    errs = []
    for n_z in (21, 41):
        net = heat_model(n_z=n_z)
        X = ForwardSolver(net).solve({"D": 0.5})["U"]
        errs.append(np.max(np.abs(np.asarray(X) - heat_exact(0.5, np.asarray(net.t_nodes), net.coords["z"]))))
    assert errs[1] < 1e-4 and np.log2(errs[0] / errs[1]) > 1.8, errs


def test_heat_inverse_from_surface_observation():
    """Recover D from u(1, t) alone, observed between collocation nodes; Dirichlet + Neumann conditions."""
    from simul_solve.forward import ForwardSolver
    D_true = 0.5
    net = heat_model()
    t_obs = np.linspace(0.013, 0.49, 37)  # deliberately off the time nodes
    y_obs = heat_exact(D_true, t_obs, [1.0])[:, 0]
    net.add_observation("surface", lambda t, X, th, u, ops: X["U"][:, -1], t_obs, y_obs)
    x0 = ForwardSolver(net).initial_guess({"D": 0.3})
    p = Solver(net, "l-bfgs", {"maxiter": 5000, "atol": 1e-12}).fit(x0)
    X, th = net._flat_to_vec(p)
    assert abs(float(th["D"]) / D_true - 1) < 0.01, float(th["D"])  # spatial grid error ~h^2 remains


# ----------------------------------------- nonlinear diffusion: callable equation, flux condition, inputs, constants
def nonlinear_model(time_grid):
    """u_t = D d^2 phi(u)/dz^2, phi(u) = u + u^3; u(0) = u_b; D dphi/dz(1) = -q(t) (a time-varying flux input)."""
    n_t = len(time_grid)
    net = one_d_network(21, n_t, t_range=(float(time_grid[0]), float(time_grid[-1])), time_grid=time_grid)
    net.create_parameters(["D"], transforms={"D": tr.Log(1.0)})
    net.set_constants({"u_b": 0.5})
    ts = np.linspace(0.0, 1.0, 401)
    net.set_inputs({"q": (ts, 0.8 * np.exp(-((ts - 0.15) / 0.05) ** 2))})
    phi = lambda u: u + u ** 3
    flux_bc = (Dirichlet(lambda t, th, u: phi(th["u_b"])), Neumann(lambda t, th, u: -u["q"] / th["D"]))

    def rhs(t, X, th, u, ops):
        return th["D"] * ops.d(phi(X["U"]), "zz", like="U", bc={"z": flux_bc})

    net.set_physics_equation("U", rhs)
    net.set_boundary_condition("U", "z", (Dirichlet(lambda t, th, u: th["u_b"]), Extrapolate()))
    net.set_initial_condition("U", lambda th, u: jnp.full(21, th["u_b"]))
    net.discretize()
    return net


def test_nonlinear_flux_problem_recovers_D():
    from simul_solve.forward import ForwardSolver
    D_true = 0.8
    fine = np.linspace(0.0, 0.6, 601)
    truth = nonlinear_model(fine)
    U = ForwardSolver(truth).solve({"D": D_true})["U"]
    t_obs = fine[5::12]
    y_obs = np.log(np.asarray(U)[5::12, -1])  # a nonlinear function of the surface value

    # Non-uniform: dt 0.005 then 0.01. A coarser grid (dt 0.0067 then 0.02) also reaches D = 0.8001, but L-BFGS
    # needs ~40k iterations there, so the test keeps the faster grid.
    grid = np.concatenate([np.linspace(0.0, 0.3, 61), np.linspace(0.3, 0.6, 32)[1:]])
    net = nonlinear_model(grid)
    net.add_observation("log surface", lambda t, X, th, u, ops: jnp.log(X["U"][:, -1]), t_obs, y_obs)
    x0 = ForwardSolver(net).initial_guess({"D": 0.5})
    p = Solver(net, "l-bfgs", {"maxiter": 8000, "atol": 1e-12}).fit(x0)
    X, th = net._flat_to_vec(p)
    assert abs(float(th["D"]) / D_true - 1) < 5e-3, float(th["D"])
    # Dirichlet and initial conditions are penalties (weights bc_weight, ic_weight), so they hold to the level of
    # the rest of the loss rather than exactly.
    terms = {k: float(v) for k, v in net.loss_terms(p).items()}
    assert terms["boundary"] < 1e-2 * terms["physics"] + 1e-10 and terms["initial"] < 1e-10, terms


# ------------------------------------------------------------------------------------------------- mesh and data
def two_d_with_data(t_data, x_data):
    net = Network()
    net.create_states(["U"], [["t", "x"]],
                      [[{"Physics Min Max": [0, 1], "Data Min Max": [t_data[0], t_data[-1]]},
                        {"Physics Min Max": [0, 2], "Data Min Max": [x_data[0], x_data[-1]]}]],
                      [{"Num PLP": 11, "Num DLP": len(t_data)}],
                      [[{"Num PLP": 11, "Num DLP": len(t_data)}, {"Num PLP": 9, "Num DLP": len(x_data)}]])
    Mesh({"spacing": "Custom"}).build_from_network(net, custom_spacing_data={"U": {"t": t_data, "x": x_data}})
    return net


def test_mesh_interpolation_exact_for_bilinear_fields_including_end_points():
    t_data = np.array([0.0, 0.037, 0.5, 0.93, 1.0])
    x_data = np.array([0.0, 0.31, 1.77, 2.0])
    net = two_d_with_data(t_data, x_data)
    T, Xg = np.meshgrid(np.asarray(net.t_nodes), net.coords["x"], indexing="ij")
    field = lambda t, x: 3 + 2 * t - x + 0.5 * t * x  # bilinear: linear interpolation is exact
    got = net.mesh.interpolate("U", jnp.asarray(field(T, Xg)))
    Td, Xd = np.meshgrid(t_data, x_data, indexing="ij")
    assert np.max(np.abs(np.asarray(got) - field(Td, Xd))) < 1e-12
    P = net.mesh.P["U"]["t"]
    assert P.shape == (11, 5) and np.allclose(P.sum(axis=0), 1.0)


def test_mesh_rejects_data_outside_physics_range():
    with pytest.raises(ValueError, match="outside the physics range"):
        two_d_with_data(np.array([0.0, 1.2]), np.array([0.0, 2.0]))


def test_mesh_spacing_is_consistent_with_node_positions():
    net = two_d_with_data(np.array([0.0, 1.0]), np.array([0.0, 2.0]))
    g = net.mesh.grid["x"]
    assert np.isclose(g["spacing"], np.diff(g["coords"])[0]) and np.isclose(g["spacing"], 0.25)


def test_dt_option_disagreeing_with_mesh_warns():
    net = Network({"dt": 1 / 100})
    net.create_states(["X"], [["t"]], [[[0, 1]]], [{"Num PLP": 100, "Num DLP": 0}], [[{"Num PLP": 100}]])
    with pytest.warns(UserWarning, match="disagrees with the mesh time spacing"):
        net.set_grid()


def test_oscillator_with_data_on_its_own_grid():
    """The mesh-wip oscillator setup: 100 physics nodes on [0, 1], 35 data points that are not on the nodes."""
    from tests.src_old_oscillator import oscillator_exact
    t_data = np.linspace(0, 1, 35)
    model = Network()
    dom = {"Physics Min Max": [0, 1], "Data Min Max": [0, 1]}
    model.create_states(["X", "V"], [["t"], ["t"]], [[dom], [dom]],
                        [{"Num PLP": 100, "Num DLP": 35}, {"Num PLP": 100, "Num DLP": 0}],
                        [[{"Num PLP": 100, "Num DLP": 35}], [{"Num PLP": 100, "Num DLP": 0}]])
    model.create_parameters(["mu", "k"])
    Mesh({"spacing": "Regular"}).build_from_network(model)
    model.set_physics_equation("X", lambda: 1 * model.states["V"])
    model.set_physics_equation("V", lambda: -model.parameters["mu"] * model.states["V"]
                               - model.parameters["k"] * model.states["X"])
    model.discretize()
    t = np.asarray(model.t_nodes)
    x_guess = oscillator_exact(t, 3.5, 390.0)
    v_guess = np.gradient(x_guess, t)
    x0 = model._vec_to_flat({"X": x_guess, "V": v_guess}, {"mu": 3.5, "k": 390.0})
    p = Solver(model, "l-bfgs", {"maxiter": 20000, "atol": 1e-10}).fit(x0, {"X": oscillator_exact(t_data)})
    _, th = model._flat_to_vec(p)
    assert abs(float(th["mu"]) / 4 - 1) < 0.01 and abs(float(th["k"]) / 400 - 1) < 0.005, th


def test_heat_inverse_from_sparse_sensors_in_space_and_time():
    """Data at 6 sensor positions and 15 times, none on the physics grid; recover D."""
    D_true = 0.5
    z_s, t_s = np.array([0.08, 0.27, 0.43, 0.61, 0.82, 0.97]), np.linspace(0.02, 0.48, 15)
    net = Network()
    net.create_states(["U"], [["t", "z"]],
                      [[{"Physics Min Max": [0, 0.5], "Data Min Max": [0.02, 0.48]},
                        {"Physics Min Max": [0, 1], "Data Min Max": [0.08, 0.97]}]],
                      [{"Num PLP": 41, "Num DLP": 15}], [[{"Num PLP": 41, "Num DLP": 15}, {"Num PLP": 21, "Num DLP": 6}]])
    net.create_parameters(["D"], transforms={"D": "log"})
    Mesh({"spacing": "Custom"}).build_from_network(net, custom_spacing_data={"U": {"t": t_s, "z": z_s}})
    net.set_physics_equation("U", lambda: net.parameters["D"] * net.states["U"].derivative["zz"])
    net.set_boundary_condition("U", "z", (Dirichlet(0.0), Neumann(0.0)))
    net.set_initial_condition("U", jnp.sin(jnp.pi * net.coords["z"] / 2))
    net.discretize()
    from simul_solve.forward import ForwardSolver
    x0 = ForwardSolver(net).initial_guess({"D": 0.3})
    p = Solver(net, "l-bfgs", {"maxiter": 5000, "atol": 1e-12}).fit(x0, {"U": heat_exact(D_true, t_s, z_s)})
    _, th = net._flat_to_vec(p)
    assert abs(float(th["D"]) / D_true - 1) < 0.01, float(th["D"])


def test_equation_with_default_arguments_counts_as_sympy():
    """lambda expr=expr: expr (the usual way to bind a loop variable) is a no-argument sympy equation."""
    net = one_d_network(11)
    expr = 2 * net.states["U"].sym
    net.set_physics_equation("U", lambda expr=expr: expr)
    out = net.states["U"].physics_equation(net.t_nodes, {"U": jnp.ones((3, 11))}, {}, {}, Ops(net, net.t_nodes, {}, {}))
    assert np.allclose(np.asarray(out), 2.0)


# ------------------------------------------------------------------------- scattered data, sigma, integral scaling
def test_scattered_data_exact_for_cubic_fields():
    """Cubic Hermite in time and cubic Lagrange in space reproduce a field cubic in both, at points off the grid."""
    net = one_d_network(9, n_t=6, z_range=(-1.0, 2.0))
    t, z = np.asarray(net.t_nodes), np.asarray(net.coords["z"])
    g = lambda t: 1 + t - 2 * t ** 2 + 0.5 * t ** 3
    dg = lambda t: 1 - 4 * t + 1.5 * t ** 2
    p = lambda z: z ** 3 - 2 * z + 0.3
    rng = np.random.default_rng(0)
    tq, zq = rng.uniform(0, 1, 50), rng.uniform(-1, 2, 50)
    tq[:2], zq[:2] = [0.0, 1.0], [-1.0, 2.0]  # the corners too
    net.add_scattered_data("U", {"t": tq, "z": zq}, g(tq) * p(zq))
    X = {"U": jnp.asarray(np.outer(g(t), p(z)))}
    Xd = {"U": jnp.asarray(np.outer(dg(t), p(z)))}
    got = np.asarray(net.scattered_values(net.scattered[0], X, Xd))
    assert np.max(np.abs(got - g(tq) * p(zq))) < 1e-12
    assert float(net.scattered_error(X, Xd)) < 1e-20


def test_data_sigma_scales_the_data_term():
    net = two_d_with_data(np.array([0.0, 0.5, 1.0]), np.array([0.0, 2.0]))
    U = jnp.zeros((11, 9))
    base = float(net.data_error({"U": U}, {"U": np.ones((3, 2))}))
    net.set_data_sigma({"U": 0.1})
    assert np.isclose(float(net.data_error({"U": U}, {"U": np.ones((3, 2))})), 100 * base)


@pytest.mark.parametrize("method", ["Hermite-Simpson", "trapezoid"])
def test_integral_scaling_is_grid_independent(method):
    """u = t with du/dt = 0 has residual 1 everywhere: the scaled physics term is the area of the domain on any grid,
    and the raw term is not."""
    out = {}
    for n_t, n_z in ((11, 9), (41, 33)):
        net = one_d_network(n_z, n_t=n_t, z_range=(0.0, 2.0), t_range=(0.0, 0.5))
        net.set_physics_equation("U", lambda t, X, th, u, ops: jnp.zeros_like(X["U"]))
        X = {"U": jnp.tile(net.t_nodes[:, None], (1, n_z))}
        net.discretize(method, scaling="integral")
        out[("integral", n_t)] = float(net.physics_error(X, {}))
        net.discretize(method)
        out[("raw", n_t)] = float(net.physics_error(X, {}))
    assert np.isclose(out[("integral", 11)], 1.0) and np.isclose(out[("integral", 41)], 1.0)
    assert not np.isclose(out[("raw", 11)], out[("raw", 41)])


def test_integral_scaling_still_recovers_D_from_sparse_sensors():
    D_true = 0.5
    z_s, t_s = np.array([0.08, 0.27, 0.43, 0.61, 0.82, 0.97]), np.linspace(0.02, 0.48, 15)
    net = heat_model(n_z=21, n_t=41)
    Z, T = np.meshgrid(z_s, t_s)
    net.add_scattered_data("U", {"t": T.ravel(), "z": Z.ravel()}, heat_exact(D_true, t_s, z_s).ravel(), sigma=1e-3)
    net.discretize(scaling="integral")
    net.p_weight = net.bc_weight = net.ic_weight = 1e6
    from simul_solve.forward import ForwardSolver
    x0 = ForwardSolver(net).initial_guess({"D": 0.3})
    p = Solver(net, "l-bfgs", {"maxiter": 5000, "atol": 1e-8}).fit(x0)
    _, th = net._flat_to_vec(p)
    assert abs(float(th["D"]) / D_true - 1) < 0.01, float(th["D"])


# -------------------------------------------------------------------------------- residual form and Gauss-Newton
def test_residuals_match_objective_and_jacobian_is_exact():
    """sum(r^2) equals obj_func for every term type, and the colored sparse Jacobian equals the dense one."""
    from simul_solve.gauss_newton import SparseJacobian
    D_true = 0.5
    net = heat_model(n_z=7, n_t=6)
    net.set_boundary_condition("U", "z", (Dirichlet(0.1), Neumann(0.0)))
    net.add_observation("s", lambda t, X, th, u, ops: X["U"][:, -1] ** 2, np.array([0.13, 0.31]), np.array([0.2, 0.1]))
    net.add_scattered_data("U", {"t": np.array([0.05, 0.4]), "z": np.array([0.3, 0.77])}, np.array([0.5, 0.4]),
                           sigma=0.1)
    net.d_weight = 3.0
    for scaling in ("raw", "integral"):
        net.discretize(scaling=scaling)
        x = net._vec_to_flat({"U": jnp.asarray(np.random.default_rng(1).uniform(0.1, 1, (6, 7)))}, {"D": D_true})
        r = net.residuals(x)
        assert np.isclose(float(jnp.sum(r ** 2)), float(net.obj_func(x)), rtol=1e-12)
        J = SparseJacobian(net, batch=5)(x).toarray()
        Jd = np.asarray(jax.jacfwd(net.residuals)(x))
        assert np.max(np.abs(J - Jd)) < 1e-10 * np.max(np.abs(Jd))


def test_gauss_newton_recovers_D_in_few_iterations():
    from simul_solve.forward import ForwardSolver
    D_true = 0.5
    z_s, t_s = np.array([0.08, 0.27, 0.43, 0.61, 0.82, 0.97]), np.linspace(0.02, 0.48, 15)
    net = heat_model(n_z=21, n_t=41)
    Z, T = np.meshgrid(z_s, t_s)
    net.add_scattered_data("U", {"t": T.ravel(), "z": Z.ravel()}, heat_exact(D_true, t_s, z_s).ravel(), sigma=1e-3)
    net.discretize(scaling="integral")
    net.p_weight = net.bc_weight = net.ic_weight = 1e6
    x0 = ForwardSolver(net).initial_guess({"D": 0.3})
    s = Solver(net, "gauss-newton", {"maxiter": 50, "atol": 1e-12})
    _, th = net._flat_to_vec(s.fit(x0))
    assert abs(float(th["D"]) / D_true - 1) < 0.01 and s.result["iterations"] < 30, (float(th["D"]), s.result)


@pytest.mark.parametrize("left,right", [(Extrapolate(), Extrapolate()), (Dirichlet(0.1), Neumann(0.2)),
                                        (Periodic(), Periodic()), (Unknown(), Unknown()), (Unknown(), Dirichlet(0.0))])
def test_space_colored_jacobian_is_exact(left, right):
    """Coloring in space as well as time (non-periodic 1-D, nonlinear equation, scattered and gridded data)."""
    from simul_solve.gauss_newton import SparseJacobian
    net = Network()
    net.create_states(["U"], [["t", "x"]], [[{"Physics Min Max": [0, 1], "Data Min Max": [0.1, 0.9]},
                                              {"Physics Min Max": [-1, 1], "Data Min Max": [-0.9, 0.95]}]],
                      [{"Num PLP": 7, "Num DLP": 4}], [[{"Num PLP": 7, "Num DLP": 4}, {"Num PLP": 37, "Num DLP": 5}]])
    net.create_parameters(["a", "b"], transforms={"b": "log"})
    net.set_grid()
    U, P = net.states["U"], net.parameters
    net.set_physics_equation("U", lambda: -P["a"] * U * U.derivative["x"] + P["b"] * U.derivative["xx"])
    net.set_boundary_condition("U", "x", (left, right))
    net.set_initial_condition("U", np.zeros(37))
    rng = np.random.default_rng(3)
    xs = np.r_[-1.0, 1.0, rng.uniform(-1, 1, 30)]
    net.add_scattered_data("U", {"t": rng.uniform(0, 1, 32), "x": xs}, rng.normal(size=32), sigma=0.1)
    net.set_initial_roughness("U", 0.01)
    if isinstance(left, Unknown):
        net.set_boundary_roughness("U", 0.5)
    data = {"U": rng.normal(size=(4, 5))}
    net.discretize(scaling="integral")
    x = net._vec_to_flat({"U": rng.normal(size=(7, 37))}, {"a": 0.7, "b": 0.05})
    jac = SparseJacobian(net, data, batch=7)
    assert jac.anchor is not None and (jac.periods[0] == 36) == isinstance(left, Periodic)
    J = jac(x).toarray()
    Jd = np.asarray(jax.jacfwd(lambda p: net.residuals(p, data))(x))
    assert np.max(np.abs(J - Jd)) < 1e-10 * np.max(np.abs(Jd))
    assert np.isclose(float(jnp.sum(net.residuals(x, data) ** 2)), float(net.obj_func(x, data)), rtol=1e-12)


def test_diagnostics_error_bars_are_calibrated():
    """Over repeated noise draws, the spread of D around its mean matches the predicted standard deviation, and
    chi2 / (n_data - dof) is near 1."""
    from simul_solve.forward import ForwardSolver
    from simul_solve.gauss_newton import diagnostics
    D_true, sigma = 0.5, 0.02
    z_s, t_s = np.array([0.08, 0.27, 0.43, 0.61, 0.82, 0.97]), np.linspace(0.02, 0.48, 15)
    Z, T = np.meshgrid(z_s, t_s)
    clean = heat_exact(D_true, t_s, z_s).ravel()
    est, pred, ratios = [], [], []
    for k in range(12):
        net = heat_model(n_z=21, n_t=41)
        noisy = clean + sigma * np.random.default_rng(100 + k).standard_normal(clean.shape)
        net.add_scattered_data("U", {"t": T.ravel(), "z": Z.ravel()}, noisy, sigma=sigma)
        net.discretize(scaling="integral")
        net.p_weight = net.bc_weight = net.ic_weight = 1e8
        x0 = ForwardSolver(net).initial_guess({"D": 0.3})
        s = Solver(net, "gauss-newton", {"maxiter": 50, "atol": 1e-12})
        d = diagnostics(net, s.fit(x0), probes=40)
        est.append(d["params"]["D"])
        pred.append(d["std"]["D"])
        ratios.append(d["chi2_ratio"])
    spread = np.std(est, ddof=1)
    assert 0.6 < spread / np.mean(pred) < 1.6, (spread, np.mean(pred))
    assert 0.6 < np.mean(ratios) < 1.4, ratios


def test_augmented_lagrangian_enforces_physics_at_moderate_weight():
    """Multiplier rounds drive the defects to zero without raising p_weight; the loss stays sum(r^2)."""
    D_true = 0.5
    z_s, t_s = np.array([0.08, 0.27, 0.43, 0.61, 0.82, 0.97]), np.linspace(0.02, 0.48, 15)
    Z, T = np.meshgrid(z_s, t_s)
    noisy = heat_exact(D_true, t_s, z_s).ravel() + 0.02 * np.random.default_rng(5).standard_normal(90)
    net = heat_model(n_z=21, n_t=41)
    net.add_scattered_data("U", {"t": T.ravel(), "z": Z.ravel()}, noisy, sigma=0.02)
    net.discretize(scaling="integral")
    net.p_weight, net.bc_weight, net.ic_weight = 1e3, 1e8, 1e8
    from simul_solve.forward import ForwardSolver
    s = Solver(net, "gauss-newton", {"maxiter": 50, "atol": 1e-12})
    x = s.fit(ForwardSolver(net).initial_guess({"D": 0.3}))
    norms = []
    for _ in range(4):
        norms.append(net.update_multipliers(x))
        x = s.fit(x)
        assert np.isclose(float(jnp.sum(net.residuals(x) ** 2)), float(net.obj_func(x)), rtol=1e-10)
    final = float(jnp.sqrt(sum(jnp.sum(v ** 2) for v in net.scaled_defects(x).values())))
    seq = norms + [final]  # linear convergence, at a rate set by p_weight
    assert all(b < 0.8 * a for a, b in zip(seq, seq[1:])) and final < 0.1 * norms[0], seq
    assert abs(float(net._flat_to_vec(x)[1]["D"]) / D_true - 1) < 0.1


# ---------------------------------------------------------------------------------------- stretched (adapted) grids
def stretched_net(n, x_nodes=None):
    net = Network()
    net.create_states(["U"], [["t", "x"]], [[[0.0, 1.0], [-1.0, 1.0]]], [{"Num PLP": 5, "Num DLP": 0}],
                      [[{"Num PLP": 5}, {"Num PLP": n}]])
    net.create_parameters(["a"])
    xi = np.linspace(-1, 1, n)
    net.set_grid({"x": np.tanh(1.5 * xi) / np.tanh(1.5) if x_nodes is None else x_nodes})
    return net


def test_stretched_grid_derivatives_exact_for_linear_and_second_order():
    errs = []
    for n in (41, 81):
        net = stretched_net(n)
        x = np.asarray(net.coords["x"])
        assert not net.mesh.grid["x"]["uniform"]
        ops = Ops(net, net.t_nodes, {}, {})
        lin = jnp.tile(jnp.asarray(x), (5, 1))
        assert np.max(np.abs(np.asarray(ops.d(lin, "x", like="U")) - 1)) < 1e-10
        assert np.max(np.abs(np.asarray(ops.d(lin, "xx", like="U")))) < 1e-8
        u = jnp.tile(jnp.sin(3 * jnp.asarray(x)), (5, 1))
        e1 = np.max(np.abs(np.asarray(ops.d(u, "x", like="U"))[0, 1:-1] - 3 * np.cos(3 * x[1:-1])))
        e2 = np.max(np.abs(np.asarray(ops.d(u, "xx", like="U"))[0, 1:-1] + 9 * np.sin(3 * x[1:-1])))
        errs.append((e1, e2))
    assert errs[0][0] / errs[1][0] > 3.3 and errs[0][1] / errs[1][1] > 3.3, errs  # second order


def test_equidistribute_clusters_at_a_front_and_stays_smooth():
    x = np.linspace(-1, 1, 801)
    u = np.vstack([-np.tanh(x / 0.01), -np.tanh((x - 0.3) / 0.05)])
    nodes, ratio = equidistribute(x, u, 129)
    assert nodes[0] == -1 and nodes[-1] == 1 and np.all(np.diff(nodes) > 0)
    h = np.diff(nodes)
    assert h.min() < 0.2 * (2 / 128) and ratio <= 1.2 + 1e-9, (h.min(), ratio)
    near = np.abs(0.5 * (nodes[1:] + nodes[:-1])) < 0.05
    assert near.sum() > 15  # a fifth of the cells within 0.05 of the sharpest front


def test_space_colored_jacobian_exact_on_stretched_grid():
    from simul_solve.gauss_newton import SparseJacobian
    net = stretched_net(37)
    U, P = net.states["U"], net.parameters
    net.set_physics_equation("U", lambda: -P["a"] * U * U.derivative["x"] + 0.05 * U.derivative["xx"])
    net.set_boundary_condition("U", "x", (Dirichlet(0.1), Neumann(0.2)))
    rng = np.random.default_rng(4)
    net.add_scattered_data("U", {"t": rng.uniform(0, 1, 30), "x": rng.uniform(-1, 1, 30)}, rng.normal(size=30))
    net.set_initial_roughness("U", 1.0)
    net.discretize(scaling="integral")
    x = net._vec_to_flat({"U": rng.normal(size=(5, 37))}, {"a": 0.7})
    J = SparseJacobian(net, batch=7)(x).toarray()
    Jd = np.asarray(jax.jacfwd(net.residuals)(x))
    assert np.max(np.abs(J - Jd)) < 1e-10 * np.max(np.abs(Jd))


def test_spd_solver_reuses_analysis_and_matches_direct_solve():
    import scipy.sparse as sps
    import scipy.sparse.linalg as spla
    from simul_solve.gauss_newton import SPDSolver
    rng = np.random.default_rng(0)
    n = 300
    B = sps.random(n, n, density=0.02, random_state=1, format="csr")
    A = (B.T @ B + sps.eye(n)).tocsr()
    lin = SPDSolver()
    for scale in (1.0, 3.0, 0.5):  # same pattern, new values
        M = A + sps.diags(scale * A.diagonal())
        b = rng.normal(size=n)
        assert np.allclose(lin.solve(M, b), spla.spsolve(M.tocsc(), b), rtol=1e-8, atol=1e-10)
    C = (A + sps.diags(np.ones(n - 1), 1) + sps.diags(np.ones(n - 1), -1) + 3 * sps.eye(n)).tocsr()  # new pattern
    b = rng.normal(size=n)
    assert np.allclose(lin.solve(C, b), spla.spsolve(C.tocsc(), b), rtol=1e-8, atol=1e-10)
    if lin.solver is not None:
        assert lin.analyses == 2
    lin.close()


# ------------------------------------------------------------------------------- evidence for the prior strength
def evidence_problem(seed=0, free_ends=False):
    net = Network()
    net.create_states(["U"], [["t", "z"]], [[[0.0, 0.5], [0.0, 1.0]]], [{"Num PLP": 11, "Num DLP": 0}],
                      [[{"Num PLP": 11}, {"Num PLP": 21}]])
    net.create_parameters(["D"], transforms={"D": "log"})
    net.set_grid()
    U, P = net.states["U"], net.parameters
    net.set_physics_equation("U", lambda: P["D"] * U.derivative["zz"])
    net.set_boundary_condition("U", "z", Unknown() if free_ends else Dirichlet(0.0))
    if free_ends:
        net.set_boundary_roughness("U", 1.0)
    rng = np.random.default_rng(seed)
    tq, zq = rng.uniform(0.05, 0.5, 60), rng.uniform(0, 1, 60)
    profile = np.cos if free_ends else np.sin  # with free ends, boundary values that change in time
    uq = np.exp(-0.3 * np.pi ** 2 * tq) * profile(np.pi * zq) + 0.01 * rng.standard_normal(60)
    net.add_scattered_data("U", {"t": tq, "z": zq}, uq, sigma=0.01)
    net.set_initial_roughness("U", 1.0)
    net.discretize(scaling="integral")
    net.p_weight, net.bc_weight = 1e4, 1e6
    x0 = net._vec_to_flat({"U": np.tile((np.cos if free_ends else np.sin)(np.pi * np.asarray(net.coords["z"])),
                                        (11, 1))}, {"D": 0.2})
    return net, x0


def test_evidence_fixed_point_maximizes_laplace_evidence():
    """MacKay's fixed point for the prior strength lands on the maximum of the Laplace evidence, computed here
    directly with dense log-determinants over a grid of sigma."""
    from simul_solve.gauss_newton import Session
    net, x0 = evidence_problem()
    ses = Session(net)
    x, _ = ses.fit(x0)
    x, hist = ses.tune_roughness(x, iterations=30, exact=True, tol=1e-4, verbose=False)
    sigma_fp = hist[-1]["states"]["U"]["sigma_new"]
    rank = ses.prior_rank(x, "U")
    assert 19 <= rank <= 21  # computed numerically: the boundary stencils decide the null space

    def log_evidence(sigma, xs):
        xs, _ = ses.fit(xs, roughness={"U": sigma})
        r = np.asarray(net.residuals(xs, roughness={"U": jnp.asarray(sigma)}))
        J = np.asarray(jax.jacfwd(lambda y: net.residuals(y, roughness={"U": jnp.asarray(sigma)}))(xs))
        return -0.5 * r @ r - 0.5 * np.linalg.slogdet(J.T @ J)[1] - rank * np.log(sigma), xs

    grid = sigma_fp * np.exp(np.linspace(-1.0, 1.0, 21))
    vals, xs = [], x
    for sg in grid:
        v, xs = log_evidence(sg, xs)
        vals.append(v)
    best = grid[int(np.argmax(vals))]
    assert abs(np.log(best / sigma_fp)) < 0.11, (sigma_fp, best, vals)
    ses.close()


def test_session_reuses_compiled_functions():
    from simul_solve.gauss_newton import Session
    net, x0 = evidence_problem()
    ses = Session(net)
    x, _ = ses.fit(x0)
    sizes = []
    for sg in (0.5, 2.0, 7.0):
        x, _ = ses.fit(x, roughness={"U": sg})
        sizes.append(ses.jac._f._cache_size() if hasattr(ses.jac._f, "_cache_size") else 1)
    assert sizes[0] == sizes[-1], sizes  # new prior strengths: no new compilation
    ses.close()


def test_physics_weight_evidence_is_flat_when_defects_are_absorbed():
    """When the states can absorb every collocation defect, the evidence is flat in p_weight above the noise level
    (checked here by a direct scan) and tune(physics=True) keeps p_weight, with a warning."""
    from simul_solve.gauss_newton import Session
    net, x0 = evidence_problem()
    ses = Session(net)
    x, _ = ses.fit(x0)
    vals = []
    for p in (1e6, 1e8, 1e10):
        x, _ = ses.fit(x, p_weight=p)
        f = lambda y: net.residuals(y, p_weight=jnp.asarray(p))
        r, J = np.asarray(f(x)), np.asarray(jax.jacfwd(f)(x))
        n_phys = dict(net.residuals(x, blocks=True)[1])["physics"]  # physics rows come first
        n_c = int(np.sum(np.any(J[:n_phys] != 0, axis=1)))  # Dirichlet-masked defects are identically zero
        vals.append(-0.5 * r @ r - 0.5 * np.linalg.slogdet(J.T @ J)[1] + 0.5 * n_c * np.log(p))
    assert max(vals) - min(vals) < 0.05, vals
    ses.fit(x, p_weight=1e6)
    with pytest.warns(UserWarning, match="undetermined"):
        _, hist = ses.tune(x, roughness=False, physics=True, iterations=2, exact=True, verbose=False)
    assert hist[-1]["physics"]["p_weight_new"] == 1e6
    ses.close()



def test_unknown_boundary_has_no_defect_and_zero_slope():
    net, x0 = evidence_problem(free_ends=True)
    X, th = net._flat_to_vec(x0)
    Xd = net.colloc_rhs(net.t_nodes, X, net._theta_full(th))
    assert np.all(np.asarray(Xd["U"])[:, [0, -1]] == 0) and np.any(np.asarray(Xd["U"])[:, 1:-1] != 0)
    r, blocks = net.residuals(x0, blocks=True)
    n_phys = dict(blocks)["physics"]
    defects = np.asarray(r[:n_phys]).reshape(10, 21)
    assert np.all(defects[:, [0, -1]] == 0)
    assert "bprior" in dict(blocks) and dict(blocks)["bprior"] == 10  # one end's 10 first differences
    assert np.isclose(float(jnp.sum(r ** 2)), float(net.obj_func(x0)), rtol=1e-12)


def test_evidence_fixed_point_for_boundary_prior():
    """Free boundary values with a random-walk prior: the fixed point lands on the exact evidence maximum
    -|r|^2/2 - log det(J^T J)/2 - rank log sigma_b, scanned over sigma_b (initial-state prior fixed)."""
    from simul_solve.gauss_newton import Session
    net, x0 = evidence_problem(free_ends=True)
    ses = Session(net)
    x, _ = ses.fit(x0)
    x, _ = ses.tune(x, iterations=30, exact=True, tol=1e-4, verbose=False)  # both priors to their fixed point
    sb = ses.hyper["broughness"]["U"]
    rank = 2 * 10

    def log_evidence(sig, xs):
        xs, _ = ses.fit(xs, boundary_roughness={"U": sig})
        f = lambda y: net.residuals(y, roughness={"U": jnp.asarray(ses.hyper["roughness"]["U"])},
                                    boundary_roughness={"U": jnp.asarray(sig)})
        r, J = np.asarray(f(xs)), np.asarray(jax.jacfwd(f)(xs))
        return -0.5 * r @ r - 0.5 * np.linalg.slogdet(J.T @ J)[1] - rank * np.log(sig), xs

    grid = sb * np.exp(np.linspace(-1.0, 1.0, 21))
    vals, xs = [], x
    for g in grid:
        v, xs = log_evidence(g, xs)
        vals.append(v)
    best = grid[int(np.argmax(vals))]
    assert abs(np.log(best / sb)) < 0.11, (sb, best)
    ses.close()


# ------------------------------------------------------------------------------------------------- two dimensions
def burgers2d_net(nx=9, ny=7, nt=5, x_nodes=None, periodic_y=False, seed=0):
    net = Network()
    dims = [["t", "x", "y"], ["t", "x", "y"]]
    rng_ = [[[0.0, 0.5], [0.0, 1.0], [0.0, 1.0]]] * 2
    net.create_states(["U", "V"], dims, rng_, [{"Num PLP": nt, "Num DLP": 0}] * 2,
                      [[{"Num PLP": nt}, {"Num PLP": nx}, {"Num PLP": ny}]] * 2)
    net.create_parameters(["nu"], transforms={"nu": "log"})
    net.set_grid({"x": x_nodes} if x_nodes is not None else None)
    U, V, P = net.states["U"], net.states["V"], net.parameters

    def rhs(t, X, th, u, ops, s):
        a = X[s]
        return (-X["U"] * ops.d(a, "x", like=s) - X["V"] * ops.d(a, "y", like=s)
                + th["nu"] * (ops.d(a, "xx", like=s) + ops.d(a, "yy", like=s)))

    net.set_physics_equation("U", lambda t, X, th, u, ops: rhs(t, X, th, u, ops, "U"))
    net.set_physics_equation("V", lambda t, X, th, u, ops: rhs(t, X, th, u, ops, "V"))
    for s in ("U", "V"):
        net.set_boundary_condition(s, "x", Dirichlet(0.3))
        net.set_boundary_condition(s, "y", Periodic() if periodic_y else Dirichlet(0.1))
        net.set_initial_roughness(s, 0.5)
    rng = np.random.default_rng(seed)
    for s in ("U", "V"):
        net.add_scattered_data(s, {"t": rng.uniform(0, 0.5, 40), "x": rng.uniform(0, 1, 40),
                                   "y": rng.uniform(0, 1, 40)}, rng.normal(size=40), sigma=0.1)
    net.discretize(scaling="integral")
    return net


@pytest.mark.parametrize("variant", ["uniform", "stretched_x", "periodic_y"])
def test_two_dimensional_colored_jacobian_is_exact(variant):
    from simul_solve.gauss_newton import SparseJacobian
    nx, ny = (21, 19) if variant == "periodic_y" else (11, 9)
    x_nodes = np.tanh(1.2 * np.linspace(-1, 1, nx)) / np.tanh(1.2) * 0.5 + 0.5 if variant == "stretched_x" else None
    net = burgers2d_net(nx, ny, x_nodes=x_nodes, periodic_y=variant == "periodic_y")
    rng = np.random.default_rng(1)
    x = net._vec_to_flat({"U": rng.normal(size=(5, nx, ny)), "V": rng.normal(size=(5, nx, ny))}, {"nu": 0.05})
    jac = SparseJacobian(net, batch=16)
    assert jac.anchor is not None and jac.anchor.shape[1] == 2
    J = jac(x).toarray()
    Jd = np.asarray(jax.jacfwd(net.residuals)(x))
    assert np.max(np.abs(J - Jd)) < 1e-10 * np.max(np.abs(Jd))
    assert np.isclose(float(jnp.sum(net.residuals(x) ** 2)), float(net.obj_func(x)), rtol=1e-12)


def test_two_dimensional_prior_rank_matches_dense():
    from simul_solve.gauss_newton import Session
    net = burgers2d_net(9, 7)
    x = net._vec_to_flat({"U": np.zeros((5, 9, 7)), "V": np.zeros((5, 9, 7))}, {"nu": 0.05})
    ses = Session(net)
    X, th = net._flat_to_vec(x)

    def rough(u0):
        XX = dict(X)
        XX["U"] = X["U"].at[0].set(u0.reshape(9, 7))
        return jnp.concatenate([jnp.ravel(v) for v in net._roughness_residuals(XX, net._theta_full(th))[:2]])

    dense = int(np.linalg.matrix_rank(np.asarray(jax.jacfwd(rough)(jnp.zeros(63)))))
    assert ses.prior_rank(x, "U") == dense
    ses.close()


@pytest.mark.parametrize("time_block,coarsen", [(1, 1), (3, 1), (1, 5)])
def test_block_cg_matches_direct_solve(time_block, coarsen):
    """The block-preconditioned CG step equals the direct solve of the damped normal equations, at several
    dampings, and Levenberg-Marquardt runs with it."""
    import scipy.sparse as sps
    from simul_solve.gauss_newton import BlockCG, SPDSolver, SparseJacobian, levenberg_marquardt
    net = burgers2d_net(11, 9)  # with coarsen=5 only x is coarsened ((9 - 1) is not divisible by 5)
    rng = np.random.default_rng(2)
    x0 = np.asarray(net._vec_to_flat({"U": 0.3 + 0.01 * rng.normal(size=(5, 11, 9)),
                                      "V": 0.1 + 0.01 * rng.normal(size=(5, 11, 9))}, {"nu": 0.05}))
    jac = SparseJacobian(net)
    J = jac(x0)
    g = J.T @ np.asarray(jac.f(x0))
    A = (J.T @ J).tocsr()
    lin, cg = SPDSolver(), BlockCG(jac, time_block=time_block, rtol=1e-12, coarsen=coarsen)
    d = cg.prepare(J)
    for mu in (1e-3, 1e-1, 10.0):
        direct = lin.solve(A + sps.diags(mu * d), -g)
        iterative = cg.solve(-g, mu)
        assert np.linalg.norm(iterative - direct) < 1e-8 * np.linalg.norm(direct)
    assert cg.failures == 0 and max(cg.iterations) < 2000
    lin.close()
    cg.close()
    x, hist = levenberg_marquardt(net, x0, max_iter=5, linear="cg", time_block=time_block, coarsen=coarsen)
    assert hist[-1]["loss"] < hist[0]["loss"] and "status" in hist[-1]


# ----------------------------------------------------------------------------------------------- time adaptivity
def decay_net(t_nodes):
    net = Network()
    net.create_states(["U"], [["t", "z"]], [[[0.0, 2.0], [0.0, 1.0]]], [{"Num PLP": len(t_nodes), "Num DLP": 0}],
                      [[{"Num PLP": len(t_nodes)}, {"Num PLP": 5}]])
    net.set_grid({"t": np.asarray(t_nodes)})
    net.set_physics_equation("U", lambda t, X, th, u, ops: -(1 + 3 * t[:, None] ** 2) * X["U"])
    net.discretize()
    return net


def test_collocation_error_is_the_physics_residual_and_third_order():
    """For the exact solution of u_t = -(1 + 3 t^2) u the residual left by the Hermite cubic between the collocation
    points shrinks like dt^3 (8x per halving)."""
    errs = []
    for n in (21, 41, 81):
        t = np.linspace(0, 2, n)
        net = decay_net(t)
        u = np.exp(-(t + t ** 3))
        x = net._vec_to_flat({"U": np.tile(u[:, None], (1, 5))}, {})
        errs.append(np.max(net.collocation_error(x)))
    assert 6.5 < errs[0] / errs[1] < 9.5 and 6.5 < errs[1] / errs[2] < 9.5, errs


def test_place_time_nodes_follows_the_residual():
    t = np.linspace(0, 2, 101)
    tm = 0.5 * (t[1:] + t[:-1])
    r = 1e-6 + np.exp(-((tm - 0.5) / 0.05) ** 2)  # error concentrated near t = 0.5
    nodes, ratio = place_time_nodes(t, r, 41)
    assert nodes[0] == 0 and nodes[-1] == 2 and np.all(np.diff(nodes) > 0) and ratio <= 2.0 + 1e-9
    dt = np.diff(nodes)
    near = np.abs(0.5 * (nodes[1:] + nodes[:-1]) - 0.5) < 0.1
    assert dt[near].mean() < 0.5 * dt[~near].mean()


def test_time_adapted_grid_reduces_the_collocation_error():
    """Redistributing the same number of nodes by the residual lowers the largest interval error."""
    t = np.linspace(0, 2, 21)
    net = decay_net(t)
    u = lambda tt: np.exp(-(tt + tt ** 3))
    e0 = net.collocation_error(net._vec_to_flat({"U": np.tile(u(t)[:, None], (1, 5))}, {}))
    nodes, _ = place_time_nodes(t, e0, 21)
    net2 = decay_net(nodes)
    e1 = net2.collocation_error(net2._vec_to_flat({"U": np.tile(u(nodes)[:, None], (1, 5))}, {}))
    assert e1.max() < 0.7 * e0.max(), (e0.max(), e1.max())


# ------------------------------------------------------------------------------- evaluate, transfer, refine
def cubic_net(coords, param=True, periodic=False):
    """u(t, x, y) = (1 + t^3) g(x) h(y) with u_t from the equation, so the slopes at the nodes are exact."""
    from simul_solve.adapt import adapt_grid  # noqa: F401  (import check)
    net = Network()
    n = {d: len(c) for d, c in coords.items()}
    net.create_states(["U"], [["t", "x", "y"]], [[[0.0, 1.0], [-1.0, 1.0], [0.0, 1.0]]],
                      [{"Num PLP": n["t"], "Num DLP": 0}], [[{"Num PLP": n["t"]}, {"Num PLP": n["x"]}, {"Num PLP": n["y"]}]])
    if param:
        net.create_parameters(["k"], transforms={"k": "log"})
    net.set_grid(coords)
    if periodic:
        net.set_boundary_condition("U", "y", Periodic())
    g = lambda x: x ** 3 - 0.5 * x + 0.2
    h = (lambda y: np.sin(2 * np.pi * y)) if periodic else (lambda y: 1 + y ** 2)
    xs, ys = np.asarray(coords["x"]), np.asarray(coords["y"])
    gh = jnp.asarray(g(xs)[:, None] * h(ys)[None, :])
    net.set_physics_equation("U", lambda t, X, th, inputs, ops: 3 * t[:, None, None] ** 2 * gh[None])
    net.discretize()
    exact = lambda t, x, y: (1 + t[:, None, None] ** 3) * g(x)[None, :, None] * h(y)[None, None, :]
    return net, exact


def test_set_grid_coordinates_define_the_node_count():
    net, _ = cubic_net({"t": np.linspace(0, 1, 7), "x": np.linspace(-1, 1, 9), "y": np.linspace(0, 1, 5)})
    assert net.states["U"].grid_shape == (7, 9, 5)


def test_transfer_is_exact_for_cubics_in_time_and_space():
    """Hermite cubic in time (slopes from the equation) and cubic splines in space carry a field cubic in t and x
    and quadratic in y over to another, non-uniform grid exactly, with the parameter in physical units."""
    t1, t2 = np.linspace(0, 1, 6), np.sort(np.r_[0, 1, np.random.default_rng(0).uniform(0, 1, 9)])
    old, exact = cubic_net({"t": t1, "x": np.linspace(-1, 1, 9), "y": np.linspace(0, 1, 6)})
    new, _ = cubic_net({"t": t2, "x": np.sort(np.r_[-1, 1, np.linspace(-0.97, 0.9, 11) ** 3]),
                        "y": np.linspace(0, 1, 8)})
    x_old = old._vec_to_flat({"U": exact(t1, np.asarray(old.coords["x"]), np.asarray(old.coords["y"]))}, {"k": 2.5})
    x_new = old.transfer(x_old, new)
    X, th = new._flat_to_vec(x_new)
    assert abs(float(th["k"]) - 2.5) < 1e-12
    ref = exact(t2, np.asarray(new.coords["x"]), np.asarray(new.coords["y"]))
    assert np.max(np.abs(np.asarray(X["U"]) - ref)) < 1e-12
    with pytest.raises(ValueError):
        old.evaluate(x_old, t=np.array([1.5]))


def test_transfer_periodic_dimension_uses_a_periodic_spline():
    old, exact = cubic_net({"t": np.linspace(0, 1, 4), "x": np.linspace(-1, 1, 5), "y": np.linspace(0, 1, 33)},
                           param=False, periodic=True)
    x_old = old._vec_to_flat({"U": exact(np.linspace(0, 1, 4), np.linspace(-1, 1, 5), np.linspace(0, 1, 33))}, {})
    y = np.linspace(0, 1, 50)
    U = old.evaluate(x_old, coords={"y": y})["U"]
    err = np.max(np.abs(U - exact(np.linspace(0, 1, 4), np.linspace(-1, 1, 5), y)))
    assert err < 2e-5 and np.allclose(U[..., 0], U[..., -1], atol=1e-12)


def test_adapt_grid_space_and_time():
    from simul_solve import adapt_grid
    t = np.linspace(0, 1, 21)
    net = one_d_network(101, n_t=21, z_range=(-1.0, 1.0))
    z = np.asarray(net.coords["z"])
    U = np.tanh((z[None, :] - 0.3 * t[:, None]) / 0.03)
    net.set_physics_equation("U", lambda t, X, th, u, ops: 0.0 * X["U"])
    net.discretize()
    x = net._vec_to_flat({"U": U}, {})
    coords, info = adapt_grid(net, x, space=41)
    assert set(coords) == {"t", "z"} and np.array_equal(coords["t"], t) and len(coords["z"]) == 41
    assert info["z_ratio"] <= 1.2 + 1e-9
    dz = np.diff(coords["z"])
    zm = 0.5 * (coords["z"][1:] + coords["z"][:-1])
    assert dz[(zm > -0.05) & (zm < 0.35)].mean() < 0.5 * dz[np.abs(zm) > 0.6].mean()
    coords, info = adapt_grid(net, x, time_nodes=11)
    assert len(coords["t"]) == 11 and np.array_equal(coords["z"], z) and info["t_ratio"] <= 2.0 + 1e-9
    with pytest.raises(ValueError):
        adapt_grid(net, x, space={"q": 5})


def test_refine_builds_transfers_and_solves_each_stage():
    from simul_solve import refine
    t1 = np.linspace(0, 1, 5)
    net, exact = cubic_net({"t": t1, "x": np.linspace(-1, 1, 7), "y": np.linspace(0, 1, 5)})
    x = net._vec_to_flat({"U": exact(t1, np.linspace(-1, 1, 7), np.linspace(0, 1, 5))}, {"k": 1.5})
    calls = []

    def solve(n, x0):
        calls.append(n)
        return x0, [{"loss": float(n.obj_func(x0))}]

    out, x_out, recs = refine(lambda c: cubic_net(c)[0], net, x,
                              [{"space": {"x": 13}}, {"space": 9, "time_nodes": 8}], solve=solve, verbose=False)
    assert len(calls) == 2 and out is calls[-1]
    assert out.states["U"].grid_shape == (8, 9, 9)
    X, th = out._flat_to_vec(jnp.asarray(x_out))
    ref = exact(np.asarray(out.t_nodes), np.asarray(out.coords["x"]), np.asarray(out.coords["y"]))
    assert abs(float(th["k"]) - 1.5) < 1e-12 and np.max(np.abs(np.asarray(X["U"]) - ref)) < 1e-10
    assert len(recs[0]["coords"]["y"]) == 5 and "x_ratio" in recs[0]["info"]


@pytest.mark.parametrize("kind", ["sixth", "nonlocal", "second"])
def test_jacobian_coloring_follows_the_equations_reach(kind):
    """The coloring reach is measured from the equations, and each Jacobian is checked against a random JVP: a
    sixth derivative (three nested second differences) and a nonlocal term (the spatial mean) give the exact
    Jacobian, not a silently wrong one."""
    from simul_solve.gauss_newton import SparseJacobian
    import warnings as w
    net = Network()
    net.create_states(["U"], [["t", "x"]], [[[0, 1], [0, 1]]], [{"Num PLP": 6, "Num DLP": 0}],
                      [[{"Num PLP": 6}, {"Num PLP": 61}]])
    net.create_parameters(["a"])
    net.set_grid()
    net.set_boundary_condition("U", "x", Periodic())

    def f(t, X, th, inputs, ops):
        u = X["U"]
        if kind == "sixth":
            return th["a"] * ops.d(ops.d(ops.d(u, "xx", like="U"), "xx", like="U"), "xx", like="U")
        if kind == "nonlocal":
            return ops.d(u, "xx", like="U") - th["a"] * jnp.mean(u, axis=1, keepdims=True) * u
        return th["a"] * ops.d(u, "xx", like="U") - u ** 3

    net.set_physics_equation("U", f)
    net.set_initial_roughness("U", 1.0)
    net.discretize(scaling="integral")
    rng = np.random.default_rng(1)
    x = np.asarray(net._vec_to_flat({"U": rng.normal(size=(6, 61))}, {"a": 0.3}))
    jac = SparseJacobian(net, batch=16)
    with w.catch_warnings(record=True) as caught:
        w.simplefilter("always")
        J = jac(x).toarray()
    Jd = np.asarray(jax.jacfwd(lambda p: net.residuals(p))(jnp.asarray(x)))
    assert np.max(np.abs(J - Jd)) < 1e-10 * np.max(np.abs(Jd))
    if kind == "sixth":
        assert jac.anchor is not None and jac.reach[0] >= 3
    if kind == "nonlocal":
        assert jac.anchor is None  # every node is within reach of every residual: colored in time only
    if kind == "second":
        assert jac.anchor is not None and jac.reach[0] <= 2 and not caught


def test_solver_defaults_follow_the_method():
    net, _ = cubic_net({"t": np.linspace(0, 1, 4), "x": np.linspace(-1, 1, 5), "y": np.linspace(0, 1, 4)})
    assert Solver(net, "gauss-newton").max_iter == 100 and Solver(net, "gauss-newton").tol == 1e-10
    assert Solver(net, "l-bfgs").max_iter == 10000 and Solver(net, "l-bfgs").tol == 1e-6
    assert Solver(net, "gauss-newton", {"maxiter": 7}).max_iter == 7


def test_boundary_face_weights_are_trapezoid_quadrature():
    """On a stretched second dimension the face weights integrate 1 over time x that dimension exactly."""
    net = Network()
    y = np.sort(np.r_[0.0, 1.0, np.linspace(0.05, 0.95, 9) ** 2])
    net.create_states(["U"], [["t", "x", "y"]], [[[0, 2], [0, 1], [0, 1]]], [{"Num PLP": 5, "Num DLP": 0}],
                      [[{"Num PLP": 5}, {"Num PLP": 6}, {"Num PLP": 11}]])
    net.set_grid({"y": y})
    w = np.asarray(net._face_weights(net.states["U"], "x"))
    assert w.shape == (5, 11, 1) and np.isclose(w.sum(), 2.0 * 1.0)
    assert np.allclose(w[2, :, 0], 0.5 * 0.5 * np.r_[y[1] - y[0], y[2:] - y[:-2], y[-1] - y[-2]])  # dt = 0.5


def test_physics_tuning_refused_with_multipliers():
    from simul_solve.gauss_newton import Session
    net = burgers2d_net(9, 7)
    x = np.asarray(net._vec_to_flat({"U": np.zeros((5, 9, 7)), "V": np.zeros((5, 9, 7))}, {"nu": 0.05}))
    net.update_multipliers(jnp.asarray(x))
    ses = Session(net)
    with pytest.raises(ValueError):
        ses.tune(x, roughness=False, physics=True)
    ses.close()
