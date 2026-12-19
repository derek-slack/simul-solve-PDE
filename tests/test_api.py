"""Tests for the short-form API: add_state, the lazily built grid, pack/unpack, Network.fit and FitResult."""

import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from simul_solve import FitResult, Network, Solver  # noqa: E402
from simul_solve.boundary import Dirichlet, Neumann  # noqa: E402

D_TRUE = 0.5


def exact(t, z, D=D_TRUE):
    return np.exp(-D * np.pi ** 2 / 4 * t) * np.sin(np.pi * z / 2)


def heat(nt=21, nz=11, short=True, scattered=True):
    """The heat inverse problem of test_network.heat_model, built with add_state (short) or create_states."""
    net = Network()
    if short:
        net.add_state("U", t=(0, 0.5, nt), z=(0, 1, nz))
    else:
        net.create_states(["U"], [["t", "z"]], [[[0, 0.5], [0, 1]]], [{"Num PLP": nt, "Num DLP": 0}],
                          [[{"Num PLP": nt}, {"Num PLP": nz}]])
        net.set_grid()
    net.create_parameters(["D"], transforms={"D": "log"})
    net.set_physics_equation("U", lambda: net.parameters["D"] * net.states["U"].derivative["zz"])
    net.set_boundary_condition("U", "z", (Dirichlet(0.0), Neumann(0.0)))
    net.set_initial_condition("U", np.sin(np.pi * np.linspace(0, 1, nz) / 2))
    if scattered:
        T, Z = np.meshgrid(np.linspace(0.02, 0.48, 12), np.array([0.1, 0.3, 0.5, 0.7, 0.9]), indexing="ij")
        net.add_scattered_data("U", {"t": T.ravel(), "z": Z.ravel()}, exact(T, Z).ravel(), sigma=1e-3)
    net.discretize(scaling="integral")
    net.p_weight = net.bc_weight = net.ic_weight = 1e6
    return net


def start(net):
    return net.pack({"U": np.sin(np.pi * net.coords["z"] / 2)}, {"D": 0.3})


# ------------------------------------------------------------------------------------------ add_state
def test_add_state_matches_create_states():
    a, b = heat(short=True), heat(short=False)
    x = start(a)
    assert np.allclose(start(b), x)
    assert np.isclose(float(a.obj_func(x)), float(b.obj_func(x)), rtol=1e-13)
    assert np.allclose(a.t_nodes, b.t_nodes) and np.allclose(a.coords["z"], b.coords["z"])


def test_add_state_with_node_coordinates_builds_a_stretched_grid():
    x_nodes = np.tanh(1.5 * np.linspace(-1, 1, 21)) / np.tanh(1.5)
    t_nodes = np.r_[0.0, 0.05, 0.15, 0.3, 0.6, 1.0]
    net = Network()
    net.add_state("U", t=t_nodes, x=x_nodes)
    net.add_state("V", t=t_nodes, x=list(x_nodes))
    assert net.mesh is None  # built on first use
    assert np.allclose(net.coords["x"], x_nodes) and np.allclose(net.t_nodes, t_nodes)
    assert not net.mesh.grid["x"]["uniform"] and net.states["V"].grid_shape == (6, 21)
    net.mesh = None
    net.set_grid()  # an explicit set_grid() keeps the nodes given to add_state
    assert np.allclose(net.coords["x"], x_nodes)


def test_add_state_rejects_bad_or_inconsistent_dimensions():
    net = Network()
    net.add_state("U", t=(0, 1, 5), x=(0, 1, 9))
    with pytest.raises(ValueError, match="different nodes"):
        net.add_state("V", t=(0, 1, 5), x=(0, 1, 11))
    with pytest.raises(ValueError, match="lo, hi, n"):
        Network().add_state("U", t=(0, 1))
    with pytest.raises(ValueError, match="increasing"):
        Network().add_state("U", t=[0.0, 0.5, 0.4])
    with pytest.raises(ValueError, match="hi > lo"):
        Network().add_state("U", t=(1, 0, 5))


# --------------------------------------------------------------------------------------- order of calls
def test_states_cannot_be_added_after_the_grid_is_built():
    net = Network()
    net.add_state("U", t=(0, 1, 5), x=(0, 1, 9))
    net.t_nodes  # builds the grid
    with pytest.raises(RuntimeError, match="already built"):
        net.add_state("V", t=(0, 1, 5))


def test_grid_cannot_be_rebuilt_after_scattered_data():
    net = heat()
    with pytest.raises(RuntimeError, match="before add_scattered_data"):
        net.set_grid({"z": np.linspace(0, 1, 21)})


def test_no_states_gives_a_clear_error():
    with pytest.raises(RuntimeError, match="no states"):
        Network().t_nodes


# -------------------------------------------------------------------------------------- pack / unpack
def test_pack_unpack_round_trip_and_broadcasting():
    net = heat(scattered=False)
    U = np.random.default_rng(0).normal(size=(21, 11))
    states, params = net.unpack(net.pack({"U": U}, {"D": 0.7}))
    assert np.allclose(states["U"], U) and np.isclose(params["D"], 0.7) and isinstance(params["D"], float)
    assert np.allclose(net.unpack(net.pack({"U": 2.0}, {"D": 1.0}))[0]["U"], 2.0)
    assert np.allclose(net.unpack(net.pack(None, {"D": 1.0}))[0]["U"], 0.0)
    assert net.pack(None, {"D": 1.0}).shape == (net.n_unknowns,) == (1 + 21 * 11,)
    with pytest.raises(ValueError, match="no starting value"):
        net.pack({"U": U})
    with pytest.raises(ValueError, match="not parameters"):
        net.pack({"U": U}, {"D": 1.0, "E": 2.0})
    with pytest.raises(ValueError, match="does not fit"):
        net.pack({"U": np.zeros((3, 3))}, {"D": 1.0})


# ------------------------------------------------------------------------------------------------- fit
def test_fit_gauss_newton_returns_a_converged_result():
    net = heat()
    res = net.fit(start(net))
    assert isinstance(res, FitResult) and res.method == "gauss-newton"
    assert res.converged and res.stop == "converged" and res.iterations < 30
    assert abs(res.parameters["D"] / D_TRUE - 1) < 0.01
    assert res.states["U"].shape == (21, 11)
    assert np.isclose(res.loss, float(net.obj_func(jnp.asarray(res.x))))
    assert set(res.terms) == {"prior", "physics", "data", "boundary", "initial"}
    U = res.evaluate([0.25], {"z": [0.5]})["U"]
    assert abs(U[0, 0] - exact(0.25, 0.5)) < 1e-2
    assert res.diagnostics()["std"]["D"] > 0
    assert "converged" in repr(res)


def test_fit_l_bfgs_and_bad_arguments():
    net = heat(nt=11, nz=7)
    res = net.fit(start(net), method="l-bfgs", maxiter=20)
    assert res.method == "l-bfgs" and res.iterations == 20 and res.stop == "max_iter" and not res.converged
    with pytest.raises(ValueError, match="method"):
        net.fit(start(net), method="adam")
    with pytest.raises(ValueError, match="unknowns"):
        net.fit(np.zeros(5))


def test_fit_discretizes_if_needed():
    net = Network()
    net.add_state("U", t=(0, 1, 11))
    net.create_parameters(["k"])
    net.set_physics_equation("U", lambda: -net.parameters["k"] * net.states["U"].sym)
    t = np.linspace(0, 1, 11)
    net.add_scattered_data("U", {"t": t}, np.exp(-2.0 * t), sigma=1e-3)
    net.set_initial_condition("U", 1.0)
    res = net.fit(net.pack({"U": 1.0}, {"k": 1.0}))
    assert net.method == "Hermite-Simpson" and abs(res.parameters["k"] - 2.0) < 1e-2


def test_gauss_newton_stop_reasons():
    net = heat()
    assert net.fit(start(net), max_iter=1).stop == "max_iter"
    assert net.fit(start(net), time_limit=1e-9).stop == "time_limit"


def test_solver_gauss_newton_uses_its_own_defaults(monkeypatch):
    import simul_solve.gauss_newton as gn
    seen = {}

    def fake(network, x0, data=None, **kw):
        seen.update(kw)
        return np.asarray(x0), [dict(iter=0, loss=0.0, stop="converged")]

    monkeypatch.setattr(gn, "levenberg_marquardt", fake)
    net = heat(nt=5, nz=5, scattered=False)
    Solver(net, "gauss-newton").fit(start(net))
    assert seen["max_iter"] == 100 and seen["tol"] == 1e-10
    Solver(net, "gauss-newton", {"maxiter": 7, "atol": 1e-4}).fit(start(net))
    assert seen["max_iter"] == 7 and seen["tol"] == 1e-4
