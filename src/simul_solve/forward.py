"""Forward solve of a Network's equations by the method of lines, with diffrax.

The right-hand side is the same ``node_rhs`` the collocation uses, evaluated one time at a time, so a forward solve
and a collocation fit share one definition of the physics. Uses:

* initial guesses for the collocation states (``ForwardSolver.initial_guess``)
* forward simulation for a given parameter set (``ForwardSolver.solve``)
* single shooting: wrap ``solve`` in a loss and differentiate through it (diffrax supports reverse-mode AD)

Dirichlet nodes follow their boundary value: their time derivative is dg/dt, taken with jax.jvp, and the initial
state is set to g(t0) there.

Inputs that switch abruptly (for example a current turned off) should be listed in ``jump_ts`` so the step-size
controller restarts at the discontinuity instead of stepping across it.
"""

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

import diffrax


class ForwardSolver:
    def __init__(self, network, solver=None, rtol=1e-8, atol=1e-10, max_steps=100_000, jump_ts=None):
        self.net = network
        self.solver = solver if solver is not None else diffrax.Kvaerno5()
        self.rtol, self.atol, self.max_steps = rtol, atol, max_steps
        self.jump_ts = None if jump_ts is None else jnp.asarray(jump_ts, dtype=float)

    # ------------------------------------------------------------------------------ helpers
    def _dirichlet_sides(self):
        for s, st in self.net.states.items():
            for dim, (left, right) in st.bc.items():
                for side, cond in (("left", left), ("right", right)):
                    if cond.is_dirichlet:
                        yield s, st.axes_map[dim], side, cond

    def _boundary(self, X, s, axis, side, cond, t, theta):
        tt = jnp.reshape(t, (1,))
        a = jnp.moveaxis(X[s], axis, -1)
        return cond.boundary_value(a, tt, theta, self.net.inputs.at(tt))

    def _set_slice(self, arr, axis, side, value):
        a = jnp.moveaxis(arr, axis, -1)
        a = a.at[..., 0:1].set(value) if side == "left" else a.at[..., -1:].set(value)
        return jnp.moveaxis(a, -1, axis)

    def initial_state(self, theta, X0=None):
        """X at t0 (each with a length-1 time axis), from X0 or the network's initial conditions."""
        net = self.net
        t0 = net.t_nodes[:1]
        X = {}
        for s, st in net.states.items():
            if X0 is not None and s in X0:
                x0 = jnp.asarray(X0[s], dtype=float)
            elif s in net.initial_conditions:
                v = net.initial_conditions[s]
                x0 = jnp.asarray(v(theta, net.inputs.at(t0)) if callable(v) else v, dtype=float)
            else:
                raise ValueError(f"no initial state for '{s}': pass X0 or set an initial condition")
            X[s] = jnp.broadcast_to(x0, st.grid_shape[1:])[None, ...]
        for s, axis, side, cond in self._dirichlet_sides():
            X[s] = self._set_slice(X[s], axis, side, self._boundary(X, s, axis, side, cond, t0[0], theta))
        return X

    # ------------------------------------------------------------------------------ solve
    def solve(self, theta, X0=None, t_eval=None):
        """Integrate from the first time node. theta: estimated parameters in physical units (constants are added).

        Returns each state with the time axis first, at ``t_eval`` (default: the network's time nodes).
        """
        net = self.net
        theta = net._theta_full(theta)
        t_eval = net.t_nodes if t_eval is None else jnp.asarray(t_eval, dtype=float)
        X_init = self.initial_state(theta, X0)
        y0, unravel = ravel_pytree(X_init)
        sides = list(self._dirichlet_sides())

        def f(t, y, args):
            X = unravel(y)
            Xd = net.node_rhs(jnp.reshape(t, (1,)), X, theta)
            for s, axis, side, cond in sides:
                _, dg = jax.jvp(lambda tt: self._boundary(X, s, axis, side, cond, tt, theta), (t,),
                                (jnp.ones_like(t),))
                Xd[s] = self._set_slice(Xd[s], axis, side, dg)
            return ravel_pytree(Xd)[0]

        controller = diffrax.PIDController(rtol=self.rtol, atol=self.atol, jump_ts=self.jump_ts)
        sol = diffrax.diffeqsolve(diffrax.ODETerm(f), self.solver, t0=t_eval[0], t1=t_eval[-1], dt0=None, y0=y0,
                                  saveat=diffrax.SaveAt(ts=t_eval), stepsize_controller=controller,
                                  max_steps=self.max_steps)
        frames = jax.vmap(unravel)(sol.ys)
        return {s: frames[s][:, 0, ...] for s in net.states}

    def initial_guess(self, theta, X0=None):
        """Decision vector for the collocation: the given parameters and the forward-solved states."""
        X = self.solve(theta, X0)
        return self.net._vec_to_flat(X, theta)
