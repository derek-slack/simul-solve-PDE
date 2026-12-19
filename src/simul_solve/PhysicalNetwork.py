"""Simultaneous state and parameter estimation for PDEs by direct collocation.

The states on a space-time grid and the parameters are all decision variables. The objective is

    p_weight * physics  +  d_weight * data  +  bc_weight * boundary  +  ic_weight * initial

* physics: collocation defects in time (Hermite-Simpson or trapezoid) of dX/dt = f(t, X, theta, inputs). Spatial
  derivatives in f are central differences whose end values come from boundary conditions (boundary.py).
* data: measured states on their own data grid, interpolated from the physics grid in every dimension by the Mesh
  (data need not sit on physics nodes); and/or observation functions of the states at arbitrary times
* boundary: the residual u - g at Dirichlet boundary nodes, which replace those nodes' defects
* initial: the residual X(t0) - X0(theta, inputs), if an initial condition is set

Network holds the physics (states, parameters, equations, conditions, data); Mesh holds the discretization (physics
and data grids, interpolation). Equations are sympy expressions or JAX callables f(t, X, theta, inputs, ops).
"""

import inspect
import warnings
from collections import Counter
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import sympy as sp
from sympy.utilities.lambdify import lambdify

from . import transforms as _tr
from .boundary import Extrapolate, Periodic, as_pair, central_difference


# --------------------------------------------------------------------------------------------------------- inputs
class Inputs:
    """External inputs as functions of time: JAX callables u(t), or (t_samples, values) interpolated linearly."""

    def __init__(self, spec=None):
        self._spec = {}
        for name, value in (spec or {}).items():
            self.add(name, value)

    def add(self, name, value):
        if callable(value):
            self._spec[name] = value
        else:
            ts, vs = (jnp.asarray(v, dtype=float) for v in value)
            if ts.ndim != 1 or ts.shape != vs.shape:
                raise ValueError(f"input '{name}': samples must be 1-D arrays of equal length")
            self._spec[name] = (lambda t, ts=ts, vs=vs: jnp.interp(t, ts, vs))

    def at(self, t):
        return {name: fn(t) for name, fn in self._spec.items()}


# ------------------------------------------------------------------------------------------------------ operators
class Ops:
    """Spatial derivatives at a set of times, for callable equations and observations.

    ``ops.d(array, 'zz', like='U')`` differentiates any array laid out like state 'U', with U's boundary conditions
    unless ``bc={'z': (left, right)}`` overrides them. A derivative of a function of the state, e.g.
    d^2 phi(U)/dz^2, needs its own conditions: a condition on U is not a condition on phi(U).
    """

    def __init__(self, network, t, theta, inputs):
        self.net, self.t, self.theta, self.inputs = network, t, theta, inputs

    def d(self, array, dims, like=None, bc=None):
        """On a stretched dimension x = g(xi), xi uniform with spacing h, the same central stencils act on xi and the
        chain rule maps them back: u_x = u_xi / J, u_xx = (u_xixi - (J2 / J) u_xi) / J^2, with J = dx/dxi and
        J2 = d2x/dxi2 taken with the same stencils from the node coordinates (so u = x is differentiated exactly).
        A Neumann value du/dx = g becomes du/dxi = J g at that end. Second-order accurate for a smooth g."""
        state = self.net._state_for(dims, like)
        bc = bc or {}
        out = array
        for dim, order in Counter(dims).items():
            axis = state.axes_map[dim]
            left, right = as_pair(bc[dim]) if dim in bc else state.bc[dim]
            g = self.net._require_mesh().grid[dim]
            a = jnp.moveaxis(out, axis, -1)
            if g["uniform"]:
                h = g["spacing"]
                lg = left.ghost(a, "left", h, self.t, self.theta, self.inputs)
                rg = right.ghost(a, "right", h, self.t, self.theta, self.inputs)
                res = central_difference(a, order, h, lg, rg)
            else:
                if isinstance(left, Periodic) or isinstance(right, Periodic):
                    raise NotImplementedError("periodic conditions on a stretched dimension")
                h, J, J2 = g["xi_spacing"], g["J"], g["J2"]
                lg = left.ghost(a, "left", h * J[0], self.t, self.theta, self.inputs)
                rg = right.ghost(a, "right", h * J[-1], self.t, self.theta, self.inputs)
                d1 = central_difference(a, 1, h, lg, rg)
                res = d1 / J if order == 1 else (central_difference(a, 2, h, lg, rg) - J2 / J * d1) / J ** 2
            out = jnp.moveaxis(res, -1, axis)
        return out


# -------------------------------------------------------------------------------------------------------- network
class Network:
    def __init__(self, options_dict=None):
        self.parameters = {}
        self.transforms = {}
        self.constants = {}
        self.constant_symbols = {}
        self.input_symbols = {}
        self.inputs = Inputs()
        self.observations = []
        self.scattered = []
        self.data_sigma = {}
        self.roughness = {}
        self.boundary_roughness = {}
        self.defect_shift = {}
        self.scaling = "raw"
        self.initial_conditions = {}
        self.operators = {}
        self.states_map = None
        self.mesh = None
        self._grid_coords = {}  # node coordinates given to add_state, used when the grid is built
        self.p_weight, self.d_weight, self.bc_weight, self.ic_weight = 1.0, 1.0, 1.0, 1.0
        self._set_options(options_dict or {})

    def _set_options(self, options_dict):
        options = {"atol": 1e-6, "Num PLP": 100, "Num DLP": 10, "Solver": "l-bfgs"}
        options.update(options_dict)
        self.options = options
        self.dt_physics = options.get("dt")

    # ---------------------------------------------------------------- states, parameters, constants, inputs
    def create_states(self, name, dimensions_list, min_max, state_options=None, dim_options=None):
        """min_max[i][d]: {'Physics Min Max': [lo, hi], 'Data Min Max': [lo, hi]} or a plain [lo, hi] (physics only).

        dim_options: per state, a list of per-dimension dicts ({'Num PLP': ..., 'Num DLP': ...}); a flat list of
        per-dimension dicts shared by every state is also accepted.
        """
        if self.mesh is not None:
            raise RuntimeError("the grid is already built: add every state before setting the grid or adding data "
                               "that depends on it (scattered data, priors)")
        if hasattr(self, "states"):
            warnings.warn("State vectors already created, new states will be appended to the existing vector")
            states, states_map = self.states, self.states_map
        else:
            states, states_map = {}, {}
        start = len(states_map)
        state_options = state_options or [{} for _ in name]
        shared = dim_options is not None and len(dim_options) > 0 and isinstance(dim_options[0], dict)
        for i, st in enumerate(name):
            if dimensions_list[i][0] != "t":
                raise ValueError(f"state '{st}': the first dimension must be time 't'")
            opts = dim_options if shared else (dim_options[i] if dim_options is not None else None)
            states[st] = StateVariable(st, dimensions_list[i], min_max[i], state_options[i], opts)
            states_map[st] = start + i
        self.states, self.states_map = states, states_map

    def add_state(self, name, t, **space):
        """Add one state on a physics grid: the short form of create_states for the usual case.

            net.add_state('U', t=(0, 1, 100), x=(-1, 1, 257))
            net.add_state('V', t=t_nodes, x=np.tanh(np.linspace(-2, 2, 129)) / np.tanh(2))

        Each dimension is a tuple (lo, hi, n) for n evenly spaced nodes, or an array of node coordinates (a list or
        array; time may be spaced freely, a spatial dimension must be a smooth stretching as from equidistribute()).
        Time comes first; the spatial dimensions keep the order given. States that share a dimension must give it
        the same nodes. The grid is built on first use, so data, priors and conditions can be added straight after;
        call set_grid() yourself only to build it early. For data on a regular data grid ('Num DLP', 'Data Min Max')
        use create_states; for measurements at arbitrary points use add_scattered_data."""
        dims, min_max, dim_opts, coords = ["t"], [], [], {}
        for d, spec in [("t", t)] + list(space.items()):
            if d != "t" and d in dims:
                raise ValueError(f"state '{name}': dimension '{d}' given twice")
            c = _node_coords(name, d, spec)
            if d in self._grid_coords and not (c.shape == self._grid_coords[d].shape
                                               and np.allclose(c, self._grid_coords[d])):
                raise ValueError(f"state '{name}': dimension '{d}' has different nodes from an earlier state")
            coords[d] = c
            if d != "t":
                dims.append(d)
            min_max.append([float(c[0]), float(c[-1])])
            dim_opts.append({"Num PLP": int(c.size)})
        with warnings.catch_warnings():  # appending states one at a time is this method's normal use
            warnings.simplefilter("ignore")
            self.create_states([name], [dims], [min_max], [{"Num PLP": coords["t"].size, "Num DLP": 0}], [dim_opts])
        self._grid_coords.update(coords)
        return self.states[name]

    def create_parameters(self, names, transforms=None):
        """Parameters to estimate. ``transforms`` maps a name to a Transform, 'log', 'logit' or ('bounded', lo, hi)."""
        transforms = transforms or {}
        for name in names:
            if name in self.constants:
                raise ValueError(f"'{name}' is already a constant")
            self.parameters[name] = sp.Symbol(name)
            self.transforms[name] = _tr.make(transforms.get(name))

    def set_constants(self, values):
        """Known quantities: available to equations by name (and as sympy symbols) but not optimized."""
        for name, value in values.items():
            if name in self.parameters:
                raise ValueError(f"'{name}' is already a parameter to estimate")
            self.constants[name] = value
            self.constant_symbols[name] = sp.Symbol(name)

    def set_inputs(self, spec):
        """External inputs by name: callables of t or (t_samples, values). In sympy equations use
        ``model.input_symbols[name]``."""
        for name, value in spec.items():
            self.inputs.add(name, value)
            self.input_symbols[name] = sp.Symbol(name)

    def set_boundary_condition(self, state, dim, bc):
        """bc: one BoundaryCondition for both ends, or a (left, right) pair."""
        st = self.states[state]
        if dim not in st.axes_map or dim == "t":
            raise ValueError(f"state '{state}' has no spatial dimension '{dim}'")
        st.bc[dim] = as_pair(bc)

    def set_initial_condition(self, state, value):
        """X(t0): an array of the spatial shape, or a callable ``X0(theta, inputs)``."""
        self.initial_conditions[state] = value

    def add_observation(self, name, fn, t_data, data, weight=1.0, sigma=1.0):
        """Data that are a function of the states: ``fn(t, X, theta, inputs, ops)`` shaped like ``data``.

        X holds each state at ``t_data`` (time axis first), from the cubic Hermite polynomial through the nodes.
        """
        self.observations.append({"name": name, "fn": fn, "t": jnp.asarray(t_data, dtype=float),
                                  "data": jnp.asarray(data, dtype=float), "weight": float(weight), "sigma": sigma})

    def set_initial_roughness(self, state, sigma):
        """A prior that the initial state is smooth: residuals of d^2u/dx^2 at the first time row, for each spatial
        dimension, with the state's boundary conditions. With 'integral' scaling the term is the integral of
        (d^2u/dx^2 / sigma)^2 over space, independent of the grid (sigma: a typical curvature, in units of u per
        length^2 times sqrt(length)); with 'raw' scaling it is the sum of (h^2 d^2u/dx^2 / sigma)^2. When the initial state is not given, data and the
        physics may leave its fine-scale content undetermined (diffusion erases it before any later measurement), and
        the fit is free to put noise there; a neural network avoids this through the smoothness it has built in."""
        self.roughness[state] = float(sigma)

    def set_boundary_roughness(self, state, sigma):
        """A smoothness prior in time on the values at the Unknown boundaries of a state (one spatial dimension):
        residuals (b(t_k+1) - b(t_k)) / sqrt(dt) / sigma, so with 'integral' scaling the term is the integral of
        (db/dt / sigma)^2 over time on each free end (a random-walk prior: sigma is a typical rate of change).
        Unknown boundary values are then treated like the unobserved initial state: smooth unknown inputs whose prior
        strength the evidence can choose (gauss_newton.Session.tune)."""
        st = self.states[state]
        if len(st.axes_map) != 2:
            raise NotImplementedError("boundary priors are implemented for one spatial dimension")
        self.boundary_roughness[state] = float(sigma)

    def _free_sides(self, s):
        st = self.states[s]
        out = []
        for dim, (left, right) in st.bc.items():
            for pos, cond in ((0, left), (-1, right)):
                if cond.is_free:
                    out.append(pos)
        return out

    def _boundary_prior_residuals(self, X, sigmas=None):
        """The boundary priors' residuals, one array per (state, free end), in the order of self.boundary_roughness."""
        out = []
        dt = self.dt_nodes
        for s, sigma in self.boundary_roughness.items():
            sigma = sigmas[s] if sigmas is not None and s in sigmas else sigma
            for pos in self._free_sides(s):
                b = X[s][:, pos]
                db = b[1:] - b[:-1]
                out.append(db / jnp.sqrt(dt) / sigma if self.scaling == "integral" else db / sigma)
        return out

    def _roughness_residuals(self, X, theta, sigmas=None):
        """sigmas: {state: sigma} overriding the stored prior strengths (they may be traced arrays, so changing them
        needs no recompilation)."""
        t0 = self.t_nodes[:1]
        inputs = self.inputs.at(t0)
        ops = Ops(self, t0, theta, inputs)
        out = []
        for s, sigma in self.roughness.items():
            sigma = sigmas[s] if sigmas is not None and s in sigmas else sigma
            for dim in list(self.states[s].axes_map)[1:]:
                d2 = ops.d(X[s][:1], dim + dim, like=s)[0]
                if self.scaling == "integral":
                    out.append(jnp.ravel(jnp.sqrt(self._space_weights(s)) * d2 / sigma))
                else:
                    out.append(jnp.ravel(self._require_mesh().grid[dim]["spacing"] ** 2 * d2 / sigma))
        return out

    # ------------------------------------------------------------ exact physics: augmented Lagrangian
    def scaled_defects(self, x, data=None):
        """The collocation defects c of each state at x, scaled as in the loss (without the multiplier shift)."""
        r, blocks = self.residuals(x, data, blocks=True)
        out, off = {}, 0
        for (lab, n), (s, st) in zip(blocks, self.states.items()):
            assert lab == "physics"
            c = jnp.reshape(r[off:off + n], (st.grid_shape[0] - 1,) + tuple(st.grid_shape[1:])) / jnp.sqrt(self.p_weight)
            out[s] = c - self.defect_shift[s] if s in self.defect_shift else c
            off += n
        return out

    def update_multipliers(self, x, data=None):
        """One multiplier update of the augmented Lagrangian that enforces the discretized physics exactly.

        The physics term is p_weight * sum((c + shift)^2), with shift = multiplier / (2 p_weight) and c the scaled
        defects. Minimizing the loss, calling this (shift += c), and minimizing again from the last solution drives c
        to zero at a moderate p_weight: the states are then held to the equations and cannot follow measurement
        noise, and p_weight only sets how fast the rounds converge. The update is element-wise. With no shift (the
        default) the loss is the plain penalty. Returns the root of sum(c^2) before the update."""
        c = self.scaled_defects(x, data)
        for s, v in c.items():
            self.defect_shift[s] = self.defect_shift.get(s, 0.0) + v
        return float(jnp.sqrt(sum(jnp.sum(v ** 2) for v in c.values())))

    def reset_multipliers(self):
        self.defect_shift = {}

    def set_data_sigma(self, sigmas):
        """Measurement standard deviation of each state's gridded data: the data term becomes sum((pred - data)/sigma)^2,
        a negative log-likelihood up to a constant. Default 1."""
        self.data_sigma.update(sigmas)

    def add_scattered_data(self, state, coords, values, sigma=1.0, weight=1.0, space="cubic"):
        """Measurements of a state at scattered points: ``coords`` maps every dimension of the state (time included) to
        an array of point coordinates, all the same length as ``values``.

        Between time nodes the state comes from the cubic Hermite polynomial that Hermite-Simpson collocates; in space
        from 4-point Lagrange interpolation per dimension (``space='cubic'``, third order) or linear interpolation.
        Build the mesh first: the stencils are computed here.
        """
        mesh = self._require_mesh()
        st = self.states[state]
        values = jnp.asarray(values, dtype=float).ravel()
        n = values.shape[0]
        tq = np.asarray(coords["t"], float).ravel()
        tn = np.asarray(mesh.t_nodes)
        if tq.size != n or tq.min() < tn[0] - 1e-12 or tq.max() > tn[-1] + 1e-12:
            raise ValueError(f"scattered data for '{state}': times must match values in length and lie in the grid")
        k = np.clip(np.searchsorted(tn, tq, side="right") - 1, 0, tn.size - 2)
        stencils = []
        for dim in list(st.axes_map)[1:]:
            xp = np.asarray(mesh.grid[dim]["coords"])
            xq = np.asarray(coords[dim], float).ravel()
            if xq.size != n:
                raise ValueError(f"scattered data for '{state}': coordinate '{dim}' has {xq.size} points, not {n}")
            if xq.min() < xp[0] - 1e-12 or xq.max() > xp[-1] + 1e-12:
                raise ValueError(f"scattered data for '{state}': '{dim}' outside the physics range")
            stencils.append(_interp_stencil(xp, xq, space))
        self.scattered.append({"state": state, "k": jnp.asarray(k), "s": jnp.asarray((tq - tn[k]) / (tn[k + 1] - tn[k])),
                               "h": jnp.asarray(tn[k + 1] - tn[k]), "stencils": stencils, "data": values,
                               "sigma": sigma, "weight": float(weight)})

    def scattered_values(self, entry, X, Xdot):
        """Model values at the points of one scattered-data entry."""
        x, xd = X[entry["state"]], Xdot[entry["state"]]
        k, s, h = entry["k"], entry["s"], entry["h"]

        def spatial(a, kk):
            out = 0.0
            for combo in product(*[range(idx.shape[1]) for idx, _ in entry["stencils"]]):
                w = 1.0
                index = [kk]
                for (idx, wts), c in zip(entry["stencils"], combo):
                    index.append(idx[:, c])
                    w = w * wts[:, c]
                out = out + w * a[tuple(index)]
            return out

        h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
        h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
        return (h00 * spatial(x, k) + h10 * h * spatial(xd, k) + h01 * spatial(x, k + 1)
                + h11 * h * spatial(xd, k + 1))

    def scattered_error(self, X, Xdot):
        total = 0.0
        for e in self.scattered:
            r = (self.scattered_values(e, X, Xdot) - e["data"]) / e["sigma"]
            total = total + e["weight"] * jnp.sum(jnp.square(r))
        return total

    # --------------------------------------------------------------------------------------------- grid
    def set_grid(self, coords=None):
        """Build the mesh: regular, or with the physics node coordinates of some dimensions given, e.g.
        coords={'t': t_nodes, 'x': nodes}. Given coordinates define the grid: their number of nodes replaces the
        'Num PLP' each state was created with. A spatial dimension may be non-uniform (a stretched grid, see Ops.d):
        its nodes must be a smooth function of a uniform index, as from equidistribute(). Time nodes may be spaced
        freely (place_time_nodes). Call it before adding data, priors and boundary conditions that depend on the
        grid, and before discretize(). Nodes given to add_state are used for dimensions left out of coords."""
        coords = {**self._grid_coords, **(coords or {})}
        if coords:
            for st in self.states.values():
                for d, dim in st.dimensions.items():
                    if d in coords:
                        dim.options["Num PLP"] = int(np.size(coords[d]))
                st.grid_shape = tuple(dim.options["Num PLP"] for dim in st.dimensions.values())
                st.n_points = int(np.prod(st.grid_shape))
            Mesh({"spacing": "Custom"}).build_from_network(self, custom_spacing_physics=coords)
        else:
            Mesh({"spacing": "Regular"}).build_from_network(self)

    def _create_derivative_operators(self):
        """Kept for existing scripts: derivatives are now taken from the boundary conditions when evaluated."""
        if self.mesh is None:
            raise RuntimeError("build a Mesh first (Mesh(...).build_from_network(network))")

    def _require_mesh(self):
        """The mesh, built now (set_grid) if it has not been: the grid follows from the states' nodes."""
        if self.mesh is None:
            if not getattr(self, "states", None):
                raise RuntimeError("no states yet: add them first (add_state or create_states)")
            self.set_grid()
        return self.mesh

    @property
    def coords(self):
        """Physics coordinates of the spatial dimensions, from the mesh."""
        return {d: c for d, c in self._require_mesh().spacing_physics.items() if d != "t"}

    @property
    def t_nodes(self):
        return self._require_mesh().t_nodes

    @property
    def dt_nodes(self):
        return self._require_mesh().dt_nodes

    def _check_dt(self):
        if self.dt_physics is None:
            return
        dt = np.diff(np.asarray(self.t_nodes))
        if not np.allclose(dt, self.dt_physics, rtol=1e-9):
            warnings.warn(f"option 'dt' = {self.dt_physics:g} disagrees with the mesh time spacing "
                          f"({dt.min():g} to {dt.max():g}); the mesh spacing is used")

    def _state_for(self, dims, like):
        if like is not None:
            return self.states[like]
        cands = [s for s in self.states.values() if all(d in s.axes_map for d in dims)]
        if len(cands) != 1:
            raise ValueError(f"ops.d: say which state the array is laid out like (like=...); candidates "
                             f"{[s.name for s in cands]}")
        return cands[0]

    # ----------------------------------------------------------------------------------------- equations
    def set_physics_equation(self, state, equation_callable):
        """A no-argument callable returning a sympy expression, or a JAX callable ``f(t, X, theta, inputs, ops)``
        returning dX/dt for this state on the grid."""
        n_args = sum(1 for p in inspect.signature(equation_callable).parameters.values()  # required ones only
                     if p.default is inspect.Parameter.empty
                     and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))
        if n_args == 0:
            self.states[state].physics_equation = self._wrap_sympy(state, equation_callable())
        elif n_args == 5:
            self.states[state].physics_equation = equation_callable
        else:
            raise ValueError("an equation takes no arguments (sympy) or (t, X, theta, inputs, ops)")

    def _wrap_sympy(self, state, sym_expr):
        sym_expr = sp.sympify(sym_expr)
        ordered = sorted(sym_expr.free_symbols, key=lambda s: s.name)
        raw = lambdify(ordered, sym_expr, modules="jax")

        def wrapper(t, X, theta, inputs, ops):
            args = dict(X)
            args.update(theta)
            nd = X[state].ndim
            for name, value in inputs.items():  # one value per time, broadcast over space
                v = jnp.asarray(value)
                args[name] = v.reshape(v.shape + (1,) * (nd - v.ndim)) if v.ndim >= 1 else v
            for sym in ordered:
                if "_d_" in sym.name:
                    base, key = sym.name.split("_d_")
                    args[sym.name] = ops.d(X[base], key, like=base)
            return jnp.broadcast_to(raw(*[args[s.name] for s in ordered]), X[state].shape)

        return wrapper

    def _theta_full(self, theta):
        full = dict(self.constants)
        full.update(theta)
        return full

    def node_rhs(self, t, X, theta):
        """dX/dt for every state at times t (each X array has len(t) on its time axis)."""
        inputs = self.inputs.at(t)
        ops = Ops(self, t, theta, inputs)
        return {name: st.physics_equation(t, X, theta, inputs, ops) for name, st in self.states.items()}

    def colloc_rhs(self, t, X, theta):
        """node_rhs for the collocation: at Unknown (free) boundary nodes the slope is zero, since no equation holds
        there (the Hermite midpoint is then the average of the two ends, and the neighbours' stencils see a value
        linear in time). The forward solver keeps using node_rhs."""
        Xd = self.node_rhs(t, X, theta)
        for s, st in self.states.items():
            fm = st.free_mask()
            if fm is not None:
                Xd[s] = Xd[s] * (1.0 - fm)
        return Xd

    def solve_physics_all(self, X, theta, t=None):
        return self.node_rhs(self.t_nodes if t is None else t, X, self._theta_full(theta))

    # ------------------------------------------------------------------------------------ discretisation
    def discretize(self, method="Hermite-Simpson", scaling="raw"):
        """Collocation in time. The mesh may be built before or after; it is read when the loss is evaluated.

        scaling 'raw' (the original): physics, boundary and initial terms are plain sums of squared defects and
        residuals, so their weight relative to the data changes with the grid (a defect is about dt times the equation
        residual). 'integral': each defect is divided by its dt and the squares are integrated over space and time
        (trapezoid weights in space), boundary residuals over time and initial residuals over space. These terms then
        approximate grid-independent integrals, and p_weight, bc_weight and ic_weight keep their meaning when the
        mesh is refined.
        """
        if method not in ("Hermite-Simpson", "trapezoid"):
            raise NotImplementedError(f"unknown method '{method}'")
        if scaling not in ("raw", "integral"):
            raise ValueError("scaling must be 'raw' or 'integral'")
        self.method, self.scaling = method, scaling

        def physics_loss(X, theta, Xdot=None):
            t, dt_nodes = self.t_nodes, self.dt_nodes
            Xdot = self.colloc_rhs(t, X, theta) if Xdot is None else Xdot
            if method == "Hermite-Simpson":
                tm = 0.5 * (t[1:] + t[:-1])
                Xm = {s: 0.5 * (x[1:] + x[:-1]) + _bcast(dt_nodes, x[1:]) / 8.0 * (Xdot[s][:-1] - Xdot[s][1:])
                      for s, x in X.items()}
                Xdot_m = self.colloc_rhs(tm, Xm, theta)
            total = 0.0
            for s, x in X.items():
                dt = _bcast(dt_nodes, x[1:])
                if method == "Hermite-Simpson":
                    defect = (x[1:] - x[:-1]) - dt / 6.0 * (Xdot[s][:-1] + 4.0 * Xdot_m[s] + Xdot[s][1:])
                else:
                    defect = (x[1:] - x[:-1]) - dt / 2.0 * (Xdot[s][:-1] + Xdot[s][1:])
                mask = self.states[s].dirichlet_mask()
                if mask is not None:
                    defect = defect * (1.0 - mask)
                if self.scaling == "integral":
                    defect = defect / dt * jnp.sqrt(dt * self._space_weights(s))
                if s in self.defect_shift:
                    defect = defect + self.defect_shift[s]
                total = total + jnp.sum(jnp.square(defect))
            return total

        self.physics_error = physics_loss

    # ------------------------------------------------------------------------------- other loss terms
    def boundary_error(self, X, theta):
        t = self.t_nodes
        inputs = self.inputs.at(t)
        total = 0.0
        for s, st in self.states.items():
            for dim, (left, right) in st.bc.items():
                a = jnp.moveaxis(X[s], st.axes_map[dim], -1)
                for side, cond in (("left", left), ("right", right)):
                    if cond.is_dirichlet:
                        node = a[..., 0:1] if side == "left" else a[..., -1:]
                        r2 = jnp.square(node - cond.boundary_value(a, t, theta, inputs))
                        if self.scaling == "integral":  # over time and the other spatial dimensions
                            w = _bcast(jnp.asarray(_trapz_weights(np.asarray(t))), r2)
                            for d2 in st.bc:
                                if d2 != dim:
                                    w = w * self._require_mesh().grid[d2]["spacing"]
                            r2 = r2 * w
                        total = total + jnp.sum(r2)
        return total

    def initial_error(self, X, theta):
        total = 0.0
        if not self.initial_conditions:
            return total
        inputs0 = self.inputs.at(self.t_nodes[:1])
        for s, value in self.initial_conditions.items():
            x0 = value(theta, inputs0) if callable(value) else jnp.asarray(value)
            r2 = jnp.square(X[s][0] - x0)
            if self.scaling == "integral":
                r2 = r2 * self._space_weights(s)
            total = total + jnp.sum(r2)
        return total

    def _space_weights(self, s):
        """Trapezoid quadrature weights over the spatial grid of state s (1.0 for a state with no space)."""
        st = self.states[s]
        w = np.ones(())
        for dim in list(st.axes_map)[1:]:
            w = np.multiply.outer(w, _trapz_weights(np.asarray(self._require_mesh().grid[dim]["coords"])))
        return jnp.asarray(w)

    def data_error(self, X_dict, data_dict):
        """Measured states on each state's data grid, interpolated from the physics grid by the mesh.

        A state whose dimensions have no 'Data Min Max' uses the original convention: data at its first 'Num DLP'
        time nodes.
        """
        mesh = self._require_mesh()
        data_loss = 0.0
        for state_name, true_data in (data_dict or {}).items():
            state = self.states[state_name]
            if state.options.get("Num DLP", 0) == 0:
                continue
            true_data = jnp.asarray(true_data)
            if mesh.has_data_grid(state_name):
                predicted = mesh.interpolate(state_name, X_dict[state_name])
            else:
                predicted = X_dict[state_name][:state.options["Num DLP"], ...]
            if predicted.shape != true_data.shape:
                raise ValueError(f"Shape mismatch in data_error for state '{state_name}': predicted "
                                 f"{predicted.shape}, data {true_data.shape}")
            data_loss += jnp.sum(jnp.square((predicted - true_data) / self.data_sigma.get(state_name, 1.0)))
        return data_loss

    def collocation_error(self, x):
        """Physics residual left between the collocation points, per time interval.

        Hermite-Simpson makes the interval's Hermite cubic satisfy the equations exactly at its two ends and its
        midpoint. Elsewhere it does not, and how far it misses is the interval's local error, in the units of the
        equations: r(s) = d/dt(cubic)(s) - f(cubic(s), t(s)). It is evaluated at s = 1/4 and 3/4, integrated over
        space with the loss's quadrature weights, summed over states (Dirichlet and Unknown boundary nodes excluded:
        no equation holds there), and returned as the root mean square over each interval (shape (n_t - 1,))."""
        X, theta = self._flat_to_vec(jnp.asarray(x))
        theta = self._theta_full(theta)
        t = self.t_nodes
        h = t[1:] - t[:-1]
        F = self.colloc_rhs(t, X, theta)
        total = 0.0
        for s_ in (0.25, 0.75):
            h00, h10 = 2 * s_ ** 3 - 3 * s_ ** 2 + 1, s_ ** 3 - 2 * s_ ** 2 + s_
            h01, h11 = -2 * s_ ** 3 + 3 * s_ ** 2, s_ ** 3 - s_ ** 2
            d00, d10 = 6 * s_ ** 2 - 6 * s_, 3 * s_ ** 2 - 4 * s_ + 1
            d01, d11 = -6 * s_ ** 2 + 6 * s_, 3 * s_ ** 2 - 2 * s_
            Xs, dXs = {}, {}
            for name, v in X.items():
                hb = _bcast(h, v[1:])
                Xs[name] = h00 * v[:-1] + h10 * hb * F[name][:-1] + h01 * v[1:] + h11 * hb * F[name][1:]
                dXs[name] = (d00 * v[:-1] + d10 * hb * F[name][:-1] + d01 * v[1:] + d11 * hb * F[name][1:]) / hb
            Fs = self.colloc_rhs(t[:-1] + s_ * h, Xs, theta)
            for name in X:
                R = dXs[name] - Fs[name]
                mask = self.states[name].dirichlet_mask()
                if mask is not None:
                    R = R * (1.0 - mask)
                w = self._space_weights(name)
                axes = tuple(range(1, R.ndim))
                total = total + (jnp.sum(jnp.square(R) * w, axis=axes) if axes else jnp.square(R))
        return np.asarray(jnp.sqrt(total / 2.0))

    def evaluate(self, x, t=None, coords=None):
        """The states of solution x on the tensor grid t x coords (default: this network's own nodes), as a dict of
        arrays shaped (len(t), len(coords[d]), ...). In time each interval's Hermite cubic is used, with the slopes
        from the collocated equations: the polynomial the collocation itself fits, so values between the nodes are
        the solution's own, not an added interpolation. In space a cubic spline through the nodes (periodic where
        both ends of a dimension are Periodic). Points must lie inside the grid."""
        X, theta = self._flat_to_vec(jnp.asarray(x))
        t_old = np.asarray(self.t_nodes)
        if t is None:
            out = {k: np.asarray(v) for k, v in X.items()}
        else:
            t = np.asarray(t, float)
            span = t_old[-1] - t_old[0]
            if t.min() < t_old[0] - 1e-9 * span or t.max() > t_old[-1] + 1e-9 * span:
                raise ValueError(f"times outside the grid [{t_old[0]:g}, {t_old[-1]:g}]")
            F = self.colloc_rhs(self.t_nodes, X, self._theta_full(theta))
            out = {k: np.asarray(v) for k, v in self.states_at(jnp.asarray(t), X, F).items()}
        if not coords:
            return out
        from scipy.interpolate import CubicSpline
        for name, st in self.states.items():
            v = out[name]
            for d, axis in st.axes_map.items():
                if d == "t" or d not in coords:
                    continue
                xo, xn = np.asarray(self.coords[d]), np.asarray(coords[d], float)
                if xo.shape == xn.shape and np.allclose(xo, xn, rtol=0, atol=1e-14 * (xo[-1] - xo[0])):
                    continue
                span = xo[-1] - xo[0]
                if xn.min() < xo[0] - 1e-9 * span or xn.max() > xo[-1] + 1e-9 * span:
                    raise ValueError(f"'{d}' points outside the grid [{xo[0]:g}, {xo[-1]:g}]")
                periodic = all(isinstance(c, Periodic) for c in st.bc[d])
                if periodic:  # the two end nodes are one point
                    v = np.array(v, copy=True)
                    first = [slice(None)] * v.ndim
                    last = [slice(None)] * v.ndim
                    first[axis], last[axis] = 0, -1
                    avg = 0.5 * (v[tuple(first)] + v[tuple(last)])
                    v[tuple(first)] = avg
                    v[tuple(last)] = avg
                v = CubicSpline(xo, v, axis=axis, bc_type="periodic" if periodic else "not-a-knot")(xn)
            out[name] = v
        return out

    def transfer(self, x, new, parameters=None):
        """Solution x of this network as a starting point for network `new` (the same model on another grid): its
        states on new's nodes (evaluate) and its parameters, in physical units. Parameters that only `new` has are
        taken from `parameters` (a dict). Returns new's decision vector."""
        _, theta = self._flat_to_vec(jnp.asarray(x))
        theta = {k: float(v) for k, v in theta.items()}
        theta.update(parameters or {})
        missing = [p for p in new.parameters if p not in theta]
        if missing:
            raise ValueError(f"no value for parameters {missing}: give them in `parameters`")
        missing = [s for s in new.states if s not in self.states]
        if missing:
            raise ValueError(f"states {missing} are not in this network")
        X = self.evaluate(x, np.asarray(new.t_nodes), new.coords)
        return new._vec_to_flat({k: X[k] for k in new.states}, {p: theta[p] for p in new.parameters})

    def states_at(self, t_query, X, Xdot):
        """States at arbitrary times inside the grid, by the cubic Hermite polynomial through the nodes."""
        t = self.t_nodes
        k = jnp.clip(jnp.searchsorted(t, t_query, side="right") - 1, 0, t.shape[0] - 2)
        h = t[k + 1] - t[k]
        s = (t_query - t[k]) / h
        h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
        h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
        out = {}
        for name, x in X.items():
            b = lambda v: _bcast(v, x[k])
            out[name] = (b(h00) * x[k] + b(h10 * h) * Xdot[name][k] + b(h01) * x[k + 1]
                         + b(h11 * h) * Xdot[name][k + 1])
        return out

    def observation_error(self, X, theta, Xdot):
        total = 0.0
        for ob in self.observations:
            t = ob["t"]
            inputs = self.inputs.at(t)
            pred = ob["fn"](t, self.states_at(t, X, Xdot), theta, inputs, Ops(self, t, theta, inputs))
            total = total + ob["weight"] * jnp.sum(jnp.square((pred - ob["data"]) / ob["sigma"]))
        return total

    def loss_terms(self, x, data=None):
        X, theta = self._flat_to_vec(x)
        theta = self._theta_full(theta)
        Xdot = self.colloc_rhs(self.t_nodes, X, theta)
        rough = self._roughness_residuals(X, theta) + self._boundary_prior_residuals(X)
        return {
            "prior": sum(jnp.sum(jnp.square(r)) for r in rough) if rough else 0.0,
            "physics": self.physics_error(X, theta, Xdot),
            "data": (self.data_error(X, data) + self.observation_error(X, theta, Xdot)
                     + self.scattered_error(X, Xdot)),
            "boundary": self.boundary_error(X, theta),
            "initial": self.initial_error(X, theta),
        }

    # ----------------------------------------------------------------------- residual form (for Gauss-Newton)
    def residuals(self, x, data=None, blocks=False, roughness=None, p_weight=None, boundary_roughness=None):
        """The loss as one residual vector r, with obj_func(x) == sum(r**2). Every entry depends only on the parameters
        and on the states at two adjacent time rows, kk and kk + 1 (see residual_intervals); the Gauss-Newton solver
        uses this to color the Jacobian. Assumes an observation's value at a time depends only on the states then.
        roughness: {state: sigma} overriding set_initial_roughness, boundary_roughness likewise for
        set_boundary_roughness, and p_weight overriding self.p_weight, as arguments (see gauss_newton.Session)."""
        X, theta = self._flat_to_vec(x)
        theta = self._theta_full(theta)
        t, nt = self.t_nodes, self.t_nodes.shape[0]
        Xdot = self.colloc_rhs(t, X, theta)
        parts, labels = [], []
        # physics defects
        if self.method == "Hermite-Simpson":
            tm = 0.5 * (t[1:] + t[:-1])
            Xm = {s: 0.5 * (v[1:] + v[:-1]) + _bcast(self.dt_nodes, v[1:]) / 8.0 * (Xdot[s][:-1] - Xdot[s][1:])
                  for s, v in X.items()}
            Xdot_m = self.colloc_rhs(tm, Xm, theta)
        for s, v in X.items():
            dt = _bcast(self.dt_nodes, v[1:])
            if self.method == "Hermite-Simpson":
                d = (v[1:] - v[:-1]) - dt / 6.0 * (Xdot[s][:-1] + 4.0 * Xdot_m[s] + Xdot[s][1:])
            else:
                d = (v[1:] - v[:-1]) - dt / 2.0 * (Xdot[s][:-1] + Xdot[s][1:])
            mask = self.states[s].dirichlet_mask()
            if mask is not None:
                d = d * (1.0 - mask)
            if self.scaling == "integral":
                d = d / dt * jnp.sqrt(dt * self._space_weights(s))
            if s in self.defect_shift:
                d = d + self.defect_shift[s]
            labels.append("physics")
            parts.append(jnp.sqrt(self.p_weight if p_weight is None else p_weight) * d.ravel())
        # boundary
        inputs = self.inputs.at(t)
        for s, st in self.states.items():
            for dim, (left, right) in st.bc.items():
                a = jnp.moveaxis(X[s], st.axes_map[dim], -1)
                for side, cond in (("left", left), ("right", right)):
                    if cond.is_dirichlet:
                        node = a[..., 0:1] if side == "left" else a[..., -1:]
                        r = node - cond.boundary_value(a, t, theta, inputs)
                        if self.scaling == "integral":
                            w = _bcast(jnp.asarray(_trapz_weights(np.asarray(t))), r)
                            for d2 in st.bc:
                                if d2 != dim:
                                    w = w * self._require_mesh().grid[d2]["spacing"]
                            r = r * jnp.sqrt(w)
                        labels.append("boundary")
                        parts.append(jnp.sqrt(self.bc_weight) * r.ravel())
        # initial
        if self.initial_conditions:
            inputs0 = self.inputs.at(t[:1])
            for s, value in self.initial_conditions.items():
                x0 = value(theta, inputs0) if callable(value) else jnp.asarray(value)
                r = X[s][0] - x0
                if self.scaling == "integral":
                    r = r * jnp.sqrt(self._space_weights(s))
                labels.append("initial")
                parts.append(jnp.sqrt(self.ic_weight) * jnp.ravel(r))
        # data (d_weight multiplies every data term, as in obj_func)
        sw = jnp.sqrt(self.d_weight)
        mesh = self._require_mesh()
        for s, true in (data or {}).items():
            if self.states[s].options.get("Num DLP", 0) == 0:
                continue
            pred = mesh.interpolate(s, X[s]) if mesh.has_data_grid(s) else X[s][:self.states[s].options["Num DLP"]]
            labels.append("data")
            parts.append(sw * jnp.ravel((pred - jnp.asarray(true)) / self.data_sigma.get(s, 1.0)))
        for ob in self.observations:
            tt = ob["t"]
            inp = self.inputs.at(tt)
            pred = ob["fn"](tt, self.states_at(tt, X, Xdot), theta, inp, Ops(self, tt, theta, inp))
            labels.append("data")
            parts.append(sw * jnp.sqrt(ob["weight"]) * jnp.ravel((pred - ob["data"]) / ob["sigma"]))
        for e in self.scattered:
            labels.append("data")
            parts.append(sw * jnp.sqrt(e["weight"]) * (self.scattered_values(e, X, Xdot) - e["data"]) / e["sigma"])
        rough = self._roughness_residuals(X, theta, roughness)
        parts += rough
        labels += ["prior"] * len(rough)
        brough = self._boundary_prior_residuals(X, boundary_roughness)
        parts += brough
        labels += ["bprior"] * len(brough)
        r = jnp.concatenate([jnp.ravel(p) for p in parts])
        if blocks:  # (label, size) of each block, in order: labels physics, boundary, initial, data, prior
            return r, [(lab, int(np.size(p))) for lab, p in zip(labels, parts)]
        return r

    def residual_intervals(self, data=None):
        """For each entry of residuals(): the time interval kk whose two rows (kk, kk + 1) hold every state it uses."""
        nt = int(self.t_nodes.shape[0])
        row = lambda r: np.minimum(r, nt - 2)
        out = []
        for s, st in self.states.items():
            out.append(np.broadcast_to(np.arange(nt - 1).reshape((-1,) + (1,) * (len(st.grid_shape) - 1)),
                                       (nt - 1,) + st.grid_shape[1:]).ravel())
        for s, st in self.states.items():
            for dim, (left, right) in st.bc.items():
                for cond in (left, right):
                    if cond.is_dirichlet:
                        shp = list(st.grid_shape)
                        shp[st.axes_map[dim]] = 1
                        out.append(np.broadcast_to(row(np.arange(nt)).reshape((-1,) + (1,) * (len(shp) - 1)),
                                                   shp).ravel())
        for s in self.initial_conditions:
            out.append(np.zeros(int(np.prod(self.states[s].grid_shape[1:])), int))
        mesh = self._require_mesh()
        for s, true in (data or {}).items():
            st = self.states[s]
            if st.options.get("Num DLP", 0) == 0:
                continue
            shape = np.shape(true)
            if mesh.has_data_grid(s) and "t" in mesh.interp[s]:
                kk = np.asarray(mesh.interp[s]["t"][0])
            else:
                kk = row(np.arange(shape[0]))
            out.append(np.broadcast_to(kk.reshape((-1,) + (1,) * (len(shape) - 1)), shape).ravel())
        for ob in self.observations:
            tn = np.asarray(self.t_nodes)
            kk = np.clip(np.searchsorted(tn, np.asarray(ob["t"]), side="right") - 1, 0, nt - 2)
            shape = ob["data"].shape
            out.append(np.broadcast_to(kk.reshape((-1,) + (1,) * (len(shape) - 1)), shape).ravel())
        for e in self.scattered:
            out.append(np.asarray(e["k"]))
        for s in self.roughness:
            st = self.states[s]
            out += [np.zeros(int(np.prod(st.grid_shape[1:])), int)] * (len(st.grid_shape) - 1)
        for s in self.boundary_roughness:
            out += [np.arange(nt - 1)] * len(self._free_sides(s))
        return np.concatenate(out).astype(int)

    def residual_space_anchors(self, data=None):
        """(anchors, periods): for each entry of residuals() a spatial node (one index per spatial dimension, array
        of shape (n_residuals, n_dims)) such that every state node it uses lies within SPACE_RADIUS nodes of it in
        each dimension (see gauss_newton), and per dimension the period (n - 1 nodes: the end nodes are one point) if
        it is periodic for every state, else None. Returns None where no such anchor exists: observations (arbitrary
        functions of the state), states on different spatial grids, or a dimension periodic for some states only;
        the Jacobian is then colored in time only."""
        if self.observations:
            return None
        sts = list(self.states.values())
        dims = list(sts[0].axes_map)[1:]
        if any(list(st.axes_map)[1:] != dims for st in sts) or not dims:
            return None
        S = tuple(sts[0].grid_shape[1:])
        if any(tuple(st.grid_shape[1:]) != S for st in sts):
            return None
        periods = []
        for k, dim in enumerate(dims):
            per = [all(isinstance(c, Periodic) for c in st.bc[dim]) for st in sts]
            some = [any(isinstance(c, Periodic) for c in st.bc[dim]) for st in sts]
            if any(some) and not all(per):
                return None
            periods.append(S[k] - 1 if all(per) else None)
        nt = int(self.t_nodes.shape[0])
        d = len(dims)
        all_nodes = np.indices(S).reshape(d, -1).T  # row-major, as ravel
        out = []
        for st in sts:  # physics defects
            out.append(np.tile(all_nodes, (nt - 1, 1)))
        for st in sts:  # Dirichlet boundary residuals: node array (nt, other dims..., 1), raveled
            for k, dim in enumerate(dims):
                left, right = st.bc[dim]
                other = [S[i] for i in range(d) if i != k]
                rest = np.indices(other).reshape(d - 1, -1).T if other else np.zeros((1, 0), int)
                for cond, pos in ((left, 0), (right, S[k] - 1)):
                    if cond.is_dirichlet:
                        full = np.insert(rest, k, pos, axis=1)
                        out.append(np.tile(full, (nt, 1)))
        for s_ in self.initial_conditions:
            out.append(all_nodes)
        mesh = self._require_mesh()
        for s_, true in (data or {}).items():
            st = self.states[s_]
            if st.options.get("Num DLP", 0) == 0:
                continue
            shape = np.shape(true)
            per_dim = []
            for k, dim in enumerate(dims):
                per_dim.append(np.asarray(mesh.interp[s_][dim][0]) if mesh.has_data_grid(s_) and dim in mesh.interp[s_]
                               else np.arange(shape[1 + k]))
            grids = np.meshgrid(*per_dim, indexing="ij")
            nodes = np.stack([g.ravel() for g in grids], 1)
            out.append(np.tile(nodes, (shape[0], 1)))
        for e in self.scattered:
            cols = [idx[:, 0] + (2 if idx.shape[1] == 4 else 0) for idx, _ in e["stencils"]]
            out.append(np.stack(cols, 1))
        for s_ in self.roughness:  # one block per spatial dimension, each over all nodes
            out += [all_nodes] * d
        for s_ in self.boundary_roughness:
            n1 = S[0]
            for pos in self._free_sides(s_):
                out.append(np.full((nt - 1, 1), 0 if pos == 0 else n1 - 1))
        return np.concatenate(out).astype(int), periods

    def obj_func(self, x, data=None):
        L = self.loss_terms(x, data)
        return (self.p_weight * L["physics"] + self.d_weight * L["data"] + self.bc_weight * L["boundary"]
                + self.ic_weight * L["initial"] + L["prior"])

    # --------------------------------------------------------------------------------- packing
    def unpack(self, x):
        """Decision vector -> (states, parameters): each state as a NumPy array on the physics grid (time axis
        first) and each parameter as a float in physical units (transforms undone). The inverse of pack()."""
        X, theta = self._flat_to_vec(jnp.asarray(x))
        return {k: np.asarray(v) for k, v in X.items()}, {k: float(v) for k, v in theta.items()}

    def pack(self, states=None, parameters=None):
        """(states, parameters in physical units) -> the decision vector, e.g. a starting point for fit().

        Every parameter needs a value. A state may be an array on its grid or anything that broadcasts to it (a
        constant, or one spatial profile for every time); states left out start at zero."""
        self._require_mesh()
        parameters = parameters or {}
        missing = [p for p in self.parameters if p not in parameters]
        if missing:
            raise ValueError(f"no starting value for parameters {missing}")
        unknown = [p for p in parameters if p not in self.parameters]
        if unknown:
            raise ValueError(f"{unknown} are not parameters to estimate (constants go to set_constants)")
        X = {}
        for name, st in self.states.items():
            v = np.asarray((states or {}).get(name, 0.0), dtype=float)
            try:
                X[name] = np.broadcast_to(v, st.grid_shape)
            except ValueError:
                raise ValueError(f"state '{name}': shape {v.shape} does not fit its grid {st.grid_shape}") from None
        return self._vec_to_flat(X, parameters)

    @property
    def n_unknowns(self):
        """Length of the decision vector: the parameters, then every state node."""
        self._require_mesh()
        return len(self.parameters) + sum(st.n_points for st in self.states.values())

    def fit(self, x0, data=None, method="gauss-newton", **options):
        """Estimate the states and parameters, starting from x0 (a decision vector: pack(), or
        ForwardSolver.initial_guess). data: gridded state data {state: array}, as in create_states; scattered data
        and observations are already part of the network.

        method 'gauss-newton' (the default; Levenberg-Marquardt with a sparse Jacobian) takes the options of
        gauss_newton.levenberg_marquardt: max_iter (100), tol (1e-10), verbose, time_limit, linear, ... 'l-bfgs'
        (optax) takes maxiter (10000) and atol (gradient-norm tolerance, 1e-6), and is much slower on collocation
        problems. If discretize() was not called, the default discretization (Hermite-Simpson, raw scaling) is used.
        Returns a FitResult."""
        if getattr(self, "method", None) is None:
            self.discretize()
        if jnp.asarray(1.0).dtype != jnp.float64:
            warnings.warn("JAX is computing in float32: fits are less accurate and may stop early. Call "
                          "jax.config.update('jax_enable_x64', True) at the start of the script.", stacklevel=2)
        x0 = jnp.asarray(x0)
        if x0.shape != (self.n_unknowns,):
            raise ValueError(f"x0 has shape {x0.shape}; this network has {self.n_unknowns} unknowns (use pack())")
        if method == "gauss-newton":
            from .gauss_newton import levenberg_marquardt
            x, hist = levenberg_marquardt(self, x0, data, **options)
            stop = hist[-1]["stop"]
            return FitResult(self, x, data, method, hist[-1]["iter"], stop, hist)
        if method == "l-bfgs":
            solver = Solver(self, "l-bfgs", options)
            x = solver.fit(x0, data)
            stop = "converged" if solver.result["iterations"] < solver.max_iter else "max_iter"
            return FitResult(self, x, data, method, solver.result["iterations"], stop, [solver.result])
        raise ValueError(f"method must be 'gauss-newton' or 'l-bfgs', not {method!r}")

    def _flat_to_vec(self, x):
        """Decision vector -> (states, parameters in physical units). Parameters come first, then the states."""
        theta, ind = {}, 0
        for name in self.parameters:
            theta[name] = self.transforms[name].forward(x[ind])
            ind += 1
        X = {}
        for name, state in self.states.items():
            X[name] = jnp.reshape(x[ind:ind + state.n_points], state.grid_shape)
            ind += state.n_points
        return X, theta

    def _vec_to_flat(self, X, theta):
        parts = [jnp.reshape(self.transforms[n].inverse(jnp.asarray(theta[n], dtype=float)), (1,))
                 for n in self.parameters]
        parts += [jnp.ravel(jnp.asarray(X[name], dtype=float)) for name in self.states]
        return jnp.concatenate(parts)


def _equidistribute(x, cum, n, max_ratio, iterations=8):
    """n nodes on [x[0], x[-1]] holding equal shares of a monitor whose running integral at the points x is cum
    (piecewise linear between them). The monitor is smoothed over neighbouring cells of the new grid ([1, 2, 1] / 4
    passes, de Boor iteration), with as many passes as keep neighbouring cells within max_ratio of each other.
    Returns the nodes and the largest ratio of neighbouring cell sizes."""
    def build(passes):
        nodes = np.linspace(x[0], x[-1], n)
        for _ in range(iterations):
            Mc = np.diff(np.interp(nodes, x, cum)) / np.diff(nodes)  # monitor averaged over each new cell
            for _ in range(passes):
                Mp = np.concatenate([Mc[:1], Mc, Mc[-1:]])
                Mc = 0.25 * Mp[:-2] + 0.5 * Mp[1:-1] + 0.25 * Mp[2:]
            c = np.concatenate([[0.0], np.cumsum(Mc * np.diff(nodes))])
            nodes = np.interp(np.linspace(0, c[-1], n), c, nodes)
            nodes[0], nodes[-1] = x[0], x[-1]
        steps = np.diff(nodes)
        return nodes, float(np.max(np.maximum(steps[1:] / steps[:-1], steps[:-1] / steps[1:])))

    passes = 4
    nodes, ratio = build(passes)
    while ratio > max_ratio and passes < 4096:
        passes *= 2
        nodes, ratio = build(passes)
    return nodes, ratio


def equidistribute(x, u, n, share=0.5, max_ratio=1.2, iterations=8):
    """Node coordinates for a stretched grid that follows the steep parts of u: n nodes on [x[0], x[-1]] placed so
    every cell holds the same integral of the monitor M = sqrt(1 + (alpha u_x)^2), where u_x is taken over all rows
    of u (shape (rows, len(x)), e.g. every time) by its largest magnitude. alpha is chosen so that about `share` of
    the nodes follow the gradient and the rest stay spread evenly. The monitor is smoothed over neighbouring cells
    of the new grid ([1, 2, 1] / 4 passes, de Boor iteration), with as many passes as it takes to keep neighbouring
    cells within max_ratio of each other: the map stays smooth and the scheme second order, and the grid clusters as
    far as that smoothness allows. Nothing needs tuning. Returns the coordinates and the largest ratio of
    neighbouring cell sizes."""
    x = np.asarray(x, float)
    u = np.atleast_2d(np.asarray(u, float))
    ux = np.max(np.abs(np.gradient(u, x, axis=1)), axis=0)

    def monitor(alpha):
        return np.sqrt(1 + (alpha * ux) ** 2)

    lo, hi = 0.0, 1.0
    while np.trapezoid(monitor(hi), x) / (x[-1] - x[0]) < 1 / (1 - share):
        hi *= 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.trapezoid(monitor(mid), x) / (x[-1] - x[0]) < 1 / (1 - share):
            lo = mid
        else:
            hi = mid
    M = monitor(hi)
    cumM = np.concatenate([[0.0], np.cumsum(0.5 * (M[1:] + M[:-1]) * np.diff(x))])
    return _equidistribute(x, cumM, n, max_ratio, iterations)


def place_time_nodes(t, residual, n, share=0.5, max_ratio=2.0, order=3):
    """Time nodes from the collocation error (Network.collocation_error): n nodes on [t[0], t[-1]] where each
    interval carries the same share of the estimated error.

    On an interval of length dt the Hermite cubic's slope differs from the true one by O(dt^order) (order 3 for
    Hermite-Simpson), so the physics residual it leaves behaves like r ~ C dt^3, with C set by the solution's own
    time derivatives there. Making C dt^3 equal on every interval means node density proportional to
    C^(1/3) = r^(1/3) / dt, estimated from the current residual on the current grid. As in space, `share` of the
    nodes follow that density and the rest stay evenly spread, and neighbouring steps stay within max_ratio of each
    other. Returns the nodes and the largest neighbouring step ratio."""
    t = np.asarray(t, float)
    r = np.asarray(residual, float)
    dt = np.diff(t)
    rho = np.cbrt(np.maximum(r, 0.0)) / dt  # C^(1/3), per unit time
    mean = np.sum(rho * dt) / (t[-1] - t[0])
    beta = share / (1 - share)
    Mc = 1.0 + beta * (rho / mean if mean > 0 else 0.0)
    cum = np.concatenate([[0.0], np.cumsum(Mc * dt)])
    return _equidistribute(t, cum, n, max_ratio)


def _node_coords(state, dim, spec):
    """add_state's dimension spec -> node coordinates: a tuple (lo, hi, n), or an array of coordinates."""
    if isinstance(spec, tuple):
        if len(spec) != 3 or int(spec[2]) != spec[2]:
            raise ValueError(f"state '{state}', dimension '{dim}': a tuple must be (lo, hi, n); pass node "
                             f"coordinates as a list or array")
        lo, hi, n = float(spec[0]), float(spec[1]), int(spec[2])
        if n < 2 or not hi > lo:
            raise ValueError(f"state '{state}', dimension '{dim}': need hi > lo and n >= 2, got {spec}")
        return np.linspace(lo, hi, n)
    c = np.asarray(spec, dtype=float)
    if c.ndim != 1 or c.size < 2 or np.any(np.diff(c) <= 0):
        raise ValueError(f"state '{state}', dimension '{dim}': node coordinates must be a 1-D increasing array")
    return c


class FitResult:
    """The outcome of Network.fit.

    x           the decision vector (pass it to pack/unpack, evaluate, transfer, or as the next x0)
    states      {state: array on the physics grid, time first}
    parameters  {parameter: value in physical units}
    loss        the objective at x; terms: its parts, as Network.loss_terms (physics, boundary and initial
                before their weights)
    converged   whether the solver's own stopping test was met; stop says why it stopped: 'converged',
                'max_iter', 'time_limit', or 'no_decrease' (no damped step lowered the loss: usually the
                floating-point floor at a minimum, otherwise a sign of a wrong Jacobian)
    iterations, history, method
    """

    def __init__(self, network, x, data, method, iterations, stop, history):
        self.network, self.data, self.method = network, data, method
        self.x = np.asarray(x)
        self.iterations, self.stop, self.converged, self.history = int(iterations), stop, stop == "converged", history
        self.states, self.parameters = network.unpack(self.x)
        xj = jnp.asarray(self.x)
        self.loss = float(network.obj_func(xj, data))
        self.terms = {k: float(v) for k, v in network.loss_terms(xj, data).items()}

    def evaluate(self, t=None, coords=None):
        """The fitted states at any times and spatial points inside the grid (Network.evaluate)."""
        return self.network.evaluate(self.x, t, coords)

    def diagnostics(self, **options):
        """Parameter standard deviations and the misfit check (gauss_newton.diagnostics); meaningful when every
        data sigma is the true noise level."""
        from .gauss_newton import diagnostics
        return diagnostics(self.network, self.x, self.data, **options)

    def __repr__(self):
        params = ", ".join(f"{k}={v:.6g}" for k, v in self.parameters.items())
        return (f"FitResult({self.method}, {self.stop} after {self.iterations} iterations, loss {self.loss:.6g}"
                + (f", {params}" if params else "") + ")")


def _trapz_weights(x):
    """Trapezoid-rule weights for nodes x (on a periodic grid the two end nodes are one point, so they sum to one
    full weight there, as they should)."""
    x = np.asarray(x, float)
    w = np.zeros_like(x)
    dx = np.diff(x)
    w[:-1] += dx / 2
    w[1:] += dx / 2
    return w


def _interp_stencil(xp, xq, space):
    """Indices (n, m) and weights (n, m) interpolating from nodes xp to points xq: m = 4 (cubic Lagrange) or 2."""
    n = xp.size
    j = np.clip(np.searchsorted(xp, xq, side="right") - 1, 0, n - 2)
    if space == "linear" or n < 4:
        w = np.clip((xq - xp[j]) / (xp[j + 1] - xp[j]), 0.0, 1.0)
        return np.stack([j, j + 1], 1), np.stack([1 - w, w], 1)
    if space != "cubic":
        raise ValueError("space must be 'cubic' or 'linear'")
    start = np.clip(j - 1, 0, n - 4)
    idx = start[:, None] + np.arange(4)[None, :]
    nodes = xp[idx]
    w = np.ones_like(nodes)
    for a in range(4):
        for b in range(4):
            if a != b:
                w[:, a] *= (xq - nodes[:, b]) / (nodes[:, a] - nodes[:, b])
    return idx, w


def _bcast(v, like):
    """Reshape a per-time vector to broadcast against an array whose first axis is time."""
    v = jnp.asarray(v)
    return v.reshape(v.shape + (1,) * (like.ndim - v.ndim))


class StateVariable:
    def __init__(self, name, dimensions, min_max, state_options, dim_options):
        self.name = name
        self.axes_map = {dim: i for i, dim in enumerate(dimensions)}
        dim_options = dim_options or [{} for _ in dimensions]
        self.dimensions = {d: StateDimension(d, i, dim_options[i], min_max[i]) for i, d in enumerate(dimensions)}
        self.grid_shape = tuple(dim.options["Num PLP"] for dim in self.dimensions.values())
        self.n_points = int(np.prod(self.grid_shape))
        self.sym = sp.Symbol(name)
        self.derivative = DerivativeAccessor(name, self.dimensions)
        self.min_max = min_max
        self.bc = {d: (Extrapolate(), Extrapolate()) for d in dimensions if d != "t"}
        self.options = dict(state_options or {})

    def dirichlet_mask(self):
        """1 at Dirichlet and Unknown boundary nodes (no collocation defect there; spatial shape, broadcast over
        time), else None."""
        spatial = self.grid_shape[1:]
        if not spatial:
            return None
        mask = np.zeros(spatial)
        any_d = False
        for dim, (left, right) in self.bc.items():
            idx = [slice(None)] * len(spatial)
            for pos, cond in ((0, left), (-1, right)):
                if cond.is_dirichlet or cond.is_free:
                    idx[self.axes_map[dim] - 1] = pos
                    mask[tuple(idx)] = 1.0
                    any_d = True
        return jnp.asarray(mask) if any_d else None

    def free_mask(self):
        """1 at Unknown (free) boundary nodes (spatial shape), else None."""
        spatial = self.grid_shape[1:]
        if not spatial:
            return None
        mask = np.zeros(spatial)
        any_f = False
        for dim, (left, right) in self.bc.items():
            idx = [slice(None)] * len(spatial)
            for pos, cond in ((0, left), (-1, right)):
                if cond.is_free:
                    idx[self.axes_map[dim] - 1] = pos
                    mask[tuple(idx)] = 1.0
                    any_f = True
        return jnp.asarray(mask) if any_f else None

    def __neg__(self): return -self.sym
    def __add__(self, other): return self.sym + other
    def __radd__(self, other): return other + self.sym
    def __sub__(self, other): return self.sym - other
    def __rsub__(self, other): return other - self.sym
    def __mul__(self, other): return self.sym * other
    def __rmul__(self, other): return other * self.sym


class DerivativeAccessor:
    def __init__(self, state_name, dimensions):
        self.state_name = state_name
        self.valid_dims = dimensions

    def __getitem__(self, key):
        for dim in key:
            if dim not in self.valid_dims or dim == "t":
                raise ValueError(f"Dimension '{dim}' not valid. Valid: {list(self.valid_dims)}")
        return sp.Symbol(f"{self.state_name}_d_{''.join(sorted(key))}")


class StateDimension:
    def __init__(self, name, axes_map, dim_options, min_max):
        self.name = name
        self.axes_map = axes_map
        self.options = {"Num PLP": 100, "Num DLP": 10}
        self.options.update(dim_options or {})
        if isinstance(min_max, dict):
            self.domain = {"Physics Min Max": list(min_max["Physics Min Max"]),
                           "Data Min Max": list(min_max["Data Min Max"]) if "Data Min Max" in min_max else None}
        else:  # plain [lo, hi]: physics range only (data, if any, at the first time nodes)
            self.domain = {"Physics Min Max": list(min_max), "Data Min Max": None}


# ----------------------------------------------------------------------------------------------------------- mesh
class Mesh:
    """Physics and data grids of a network, and the interpolation from one to the other.

    spacing 'Regular': linspace over each dimension's 'Physics Min Max' ('Num PLP' nodes) and, per state, over its
    'Data Min Max' ('Num DLP' points). 'Custom': coordinates given as arrays,
        custom_spacing_physics = {dim: array}                       (time spaced freely; space uniform or smoothly stretched)
        custom_spacing_data = {state: {dim: array}} or {dim: array} (the latter applies to every state with data)
    Dimensions missing from the custom dicts fall back to 'Regular'.

    Interpolation from physics to data points is linear and separable over dimensions, stored as indices and weights
    (``P`` also holds the equivalent dense matrices, physics x data, for inspection). Data outside the physics range
    raise an error rather than being extrapolated.
    """

    def __init__(self, options_dict=None):
        self._set_options(options_dict or {})

    def _set_options(self, options_dict):
        options = {"spacing": "Regular"}
        options.update(options_dict)
        self.options = options

    def build_from_network(self, network, custom_spacing_physics=None, custom_spacing_data=None):
        if network.scattered:
            raise RuntimeError("the grid must be set before add_scattered_data: the data's interpolation stencils "
                               "are computed from the grid nodes. For a new grid, build a new Network "
                               "(see refine and Network.transfer)")
        cp = custom_spacing_physics if custom_spacing_physics is not None else self.options.get("Physics Spacing")
        cd = custom_spacing_data if custom_spacing_data is not None else self.options.get("Data Spacing")
        self._create_spacing_dict(network, cp, cd)
        self.set_grid(network)
        self._create_interpolator(network)
        network.mesh = self
        network._check_dt()
        return self

    def _create_spacing_dict(self, network, custom_spacing_physics=None, custom_spacing_data=None):
        if self.options["spacing"] not in ("Regular", "Custom"):
            raise NotImplementedError("Spacing must be 'Regular' or 'Custom'")
        custom = self.options["spacing"] == "Custom"
        cp = (custom_spacing_physics or {}) if custom else {}
        cd = (custom_spacing_data or {}) if custom else {}
        physics, data = {}, {}
        for sname, state in network.states.items():
            data[sname] = {}
            has_data = state.options.get("Num DLP", 0) > 0
            for dname, dim in state.dimensions.items():
                lo, hi = dim.domain["Physics Min Max"]
                coords = np.asarray(cp[dname], float) if dname in cp else np.linspace(lo, hi, dim.options["Num PLP"])
                if coords.size != dim.options["Num PLP"]:
                    raise ValueError(f"'{dname}': {coords.size} physics coordinates for {dim.options['Num PLP']} nodes")
                if dname in physics and not np.allclose(physics[dname], coords):
                    raise ValueError(f"states disagree on the physics grid of dimension '{dname}'")
                physics[dname] = coords
                if not has_data:
                    continue
                if sname in cd and isinstance(cd[sname], dict) and dname in cd[sname]:
                    data[sname][dname] = np.asarray(cd[sname][dname], float)
                elif dname in cd and not isinstance(cd[dname], dict):
                    data[sname][dname] = np.asarray(cd[dname], float)
                elif dim.domain["Data Min Max"] is not None:
                    dlo, dhi = dim.domain["Data Min Max"]
                    data[sname][dname] = np.linspace(dlo, dhi, dim.options["Num DLP"])
        self.spacing_physics = physics
        self.spacing_data = {s: d for s, d in data.items() if d}
        return self.spacing_physics, self.spacing_data

    def set_grid(self, network):
        grid = {}
        for dname, coords in self.spacing_physics.items():
            n = coords.size
            steps = np.diff(coords)
            if np.any(steps <= 0):
                raise ValueError(f"physics coordinates of '{dname}' must be increasing")
            uniform = bool(np.allclose(steps, steps[0], rtol=1e-9))
            grid[dname] = {"n": n, "min": float(coords[0]), "max": float(coords[-1]),
                           "spacing": float(coords[-1] - coords[0]) / (n - 1), "coords": coords, "uniform": uniform}
            if dname != "t" and not uniform:  # stretched grid: metrics of x(xi), xi = 0..1 uniform
                if n < 4:
                    raise ValueError(f"stretched dimension '{dname}' needs at least 4 nodes")
                hx = 1.0 / (n - 1)
                xg = np.concatenate([[3 * coords[0] - 3 * coords[1] + coords[2]], coords,
                                     [3 * coords[-1] - 3 * coords[-2] + coords[-3]]])
                grid[dname].update(xi_spacing=hx, J=jnp.asarray((xg[2:] - xg[:-2]) / (2 * hx)),
                                   J2=jnp.asarray((xg[2:] - 2 * xg[1:-1] + xg[:-2]) / hx ** 2),
                                   max_ratio=float(np.max(np.maximum(steps[1:] / steps[:-1], steps[:-1] / steps[1:]))))
        if "t" not in grid:
            raise ValueError("the network has no time dimension 't'")
        self.grid = grid
        self.data_grid = {s: {d: {"n": v.size, "vector": v} for d, v in dims.items()}
                          for s, dims in self.spacing_data.items()}
        self.t_nodes = jnp.asarray(grid["t"]["coords"])
        self.dt_nodes = jnp.diff(self.t_nodes)

    def _create_interpolator(self, network):
        self.axes = {s: dict(st.axes_map) for s, st in network.states.items()}
        self.interp, self.P = {}, {}
        for sname, dims in self.spacing_data.items():
            self.interp[sname], self.P[sname] = {}, {}
            for dname, xd in dims.items():
                xp = self.spacing_physics[dname]
                tol = 1e-12 * max(1.0, abs(xp[-1] - xp[0]))
                if xd.min() < xp[0] - tol or xd.max() > xp[-1] + tol:
                    raise ValueError(f"state '{sname}', dimension '{dname}': data range [{xd.min():g}, {xd.max():g}] "
                                     f"is outside the physics range [{xp[0]:g}, {xp[-1]:g}]")
                idx = np.clip(np.searchsorted(xp, xd, side="right") - 1, 0, xp.size - 2)
                w = np.clip((xd - xp[idx]) / (xp[idx + 1] - xp[idx]), 0.0, 1.0)
                P = np.zeros((xp.size, xd.size))
                P[idx, np.arange(xd.size)] += 1.0 - w
                P[idx + 1, np.arange(xd.size)] += w
                self.interp[sname][dname] = (jnp.asarray(idx), jnp.asarray(w))
                self.P[sname][dname] = P
        return self.P

    def has_data_grid(self, state_name):
        return state_name in self.interp and bool(self.interp[state_name])

    def interpolate(self, state_name, U):
        """A state on the physics grid -> its values on its data grid (linear in each dimension with data)."""
        for dname, (idx, w) in self.interp[state_name].items():
            axis = self.axes[state_name][dname]
            a = jnp.moveaxis(U, axis, 0)
            ww = w.reshape(w.shape + (1,) * (a.ndim - 1))
            U = jnp.moveaxis((1.0 - ww) * a[idx] + ww * a[idx + 1], 0, axis)
        return U


# ------------------------------------------------------------------------------------------------------- solver
class Solver:
    def __init__(self, network: Network, solver="l-bfgs", solver_options=None):
        self._set_options(solver_options or {})
        if solver not in ("l-bfgs", "gauss-newton"):
            raise NotImplementedError(f"solver '{solver}'")
        self.method = solver
        import optax
        import optax.tree

        def run_opt(init_params, fun, opt, max_iter, tol):
            value_and_grad_fun = optax.value_and_grad_from_state(fun)

            def step(carry):
                params, state = carry
                value, grad = value_and_grad_fun(params, state=state)
                updates, state = opt.update(grad, state, params, value=value, grad=grad, value_fn=fun)
                return optax.apply_updates(params, updates), state

            def continuing(carry):
                _, state = carry
                it = optax.tree.get(state, "count")
                err = optax.tree.norm(optax.tree.get(state, "grad"))
                return (it == 0) | ((it < max_iter) & (err >= tol))

            return jax.lax.while_loop(continuing, step, (init_params, opt.init(init_params)))

        self.opt = optax.lbfgs()
        self.run_opt = run_opt
        self.network = network
        self.obj_func = network.obj_func

    def _set_options(self, options_dict):
        self._given = dict(options_dict)  # what the caller set, so each method can apply its own defaults
        options = {"atol": 1e-6, "maxiter": 10000}
        options.update(options_dict)  # the caller's settings win over the defaults
        self.options = options
        self.max_iter = options["maxiter"]
        self.tol = options["atol"]

    def fit(self, x0, data=None):
        """Minimize the network's loss from x0. 'gauss-newton' (Levenberg-Marquardt with a sparse Jacobian, see
        gauss_newton.py) uses options maxiter (default 100 there) and atol as its relative tolerance."""
        if self.method == "gauss-newton":
            from .gauss_newton import levenberg_marquardt
            x, hist = levenberg_marquardt(self.network, x0, data, max_iter=self._given.get("maxiter", 100),
                                          tol=self._given.get("atol", 1e-10),
                                          verbose=self._given.get("verbose", False))
            self.history = hist
            self.result = {"iterations": hist[-1]["iter"], "loss": hist[-1]["loss"], "stop": hist[-1]["stop"]}
            return jnp.asarray(x)
        import optax.tree
        fun = lambda x: self.obj_func(x, data)
        final, state = self.run_opt(jnp.asarray(x0), fun, self.opt, max_iter=self.max_iter, tol=self.tol)
        self.result = {"iterations": int(optax.tree.get(state, "count")),
                       "grad_norm": float(optax.tree.norm(optax.tree.get(state, "grad"))),
                       "loss": float(fun(final))}
        return final
