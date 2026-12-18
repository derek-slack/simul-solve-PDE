"""Boundary conditions for the finite-difference operators.

Every spatial derivative is a second-order central difference over the node values plus one ghost value beyond each
end of the grid. A boundary condition supplies that ghost value, so the same stencil applies at every node and the
condition can be anything that determines the ghost: a fixed value, a gradient, periodicity, or extrapolation.

Values may be constants or callables ``g(t, theta, inputs)``. ``t`` is the array of times being evaluated (the time
axis of the field), ``theta`` the parameters and constants, and ``inputs`` the external inputs evaluated at ``t``. The
callable returns a scalar, an array of shape ``(len(t),)``, or anything that broadcasts to the boundary slice of the
field. Callables must be JAX-traceable.

Grid convention: nodes include both ends of the domain, ``linspace(min, max, n)``, spacing ``h = (max - min)/(n - 1)``.

Conditions
----------
Extrapolate()   No condition; the ghost is the quadratic extrapolation of the first three nodes, so the first
                derivative at the boundary is the second-order one-sided difference. The default.
Dirichlet(g)    u = g at the boundary node. The node stays an unknown; collocation replaces its defect with the
                residual u - g, and the forward solver drives it with dg/dt.
Neumann(g)      du/dn = g in the coordinate direction (d/dz, not the outward normal): ghost = u_1 - 2 h g on the
                left, u_{n-2} + 2 h g on the right. Second-order accurate.
Periodic()      The two end nodes are the same point: left ghost = u_{n-2}, right ghost = u_1.
"""

from __future__ import annotations

from typing import Callable, Optional, Union

import jax.numpy as jnp

Value = Union[float, Callable]


def _evaluate(value, t, theta, inputs):
    return value(t, theta, inputs) if callable(value) else value


def _to_boundary_shape(v, a):
    """Broadcast a boundary value to the boundary slice of ``a`` (a has the differentiated axis last, time first)."""
    target = a[..., 0].shape
    v = jnp.asarray(v, dtype=a.dtype)
    if v.ndim == 1 and v.shape[0] == target[0] and len(target) > 1:  # one value per time
        v = v.reshape((target[0],) + (1,) * (len(target) - 1))
    return jnp.broadcast_to(v, target)[..., None]


class BoundaryCondition:
    """Base class. ``ghost`` returns the value one spacing beyond the boundary, shape ``a[..., :1]``."""

    is_dirichlet = False
    is_free = False

    def ghost(self, a, side: str, h: float, t, theta, inputs):
        raise NotImplementedError

    def __repr__(self):
        return type(self).__name__ + "()"


class Extrapolate(BoundaryCondition):
    def ghost(self, a, side, h, t, theta, inputs):
        if side == "left":
            return 3.0 * a[..., 0:1] - 3.0 * a[..., 1:2] + a[..., 2:3]
        return 3.0 * a[..., -1:] - 3.0 * a[..., -2:-1] + a[..., -3:-2]


class Unknown(Extrapolate):
    """No boundary condition is known. The boundary node's value is an unknown input (a function of time), not
    governed by any equation there: its collocation defect is dropped, so the interior physics uses it like a
    Dirichlet value, and nothing is assumed about the derivatives at the boundary (Extrapolate instead imposes a hidden
    condition through its ghost node). Pair it with Network.set_boundary_roughness, a smoothness prior in time on the
    boundary values, else they are fixed by the data alone. In the collocation the node's Hermite slope is zero
    (the value is linear in time over each interval); in a forward solve it is extrapolated like Extrapolate."""

    is_free = True


class Dirichlet(BoundaryCondition):
    is_dirichlet = True

    def __init__(self, value: Value):
        self.value = value

    def boundary_value(self, a, t, theta, inputs):
        return _to_boundary_shape(_evaluate(self.value, t, theta, inputs), a)

    def ghost(self, a, side, h, t, theta, inputs):
        g = self.boundary_value(a, t, theta, inputs)
        if side == "left":
            return 3.0 * g - 3.0 * a[..., 1:2] + a[..., 2:3]
        return 3.0 * g - 3.0 * a[..., -2:-1] + a[..., -3:-2]

    def __repr__(self):
        return f"Dirichlet({self.value!r})"


class Neumann(BoundaryCondition):
    def __init__(self, value: Value):
        self.value = value

    def ghost(self, a, side, h, t, theta, inputs):
        g = _to_boundary_shape(_evaluate(self.value, t, theta, inputs), a)
        if side == "left":
            return a[..., 1:2] - 2.0 * h * g
        return a[..., -2:-1] + 2.0 * h * g

    def __repr__(self):
        return f"Neumann({self.value!r})"


class Periodic(BoundaryCondition):
    def ghost(self, a, side, h, t, theta, inputs):
        if side == "left":
            return a[..., -2:-1]
        return a[..., 1:2]


def central_difference(a, order: int, h: float, left_ghost, right_ghost):
    """Derivative of ``a`` along its last axis at every node, from the padded array."""
    p = jnp.concatenate([left_ghost, a, right_ghost], axis=-1)
    if order == 1:
        return (p[..., 2:] - p[..., :-2]) / (2.0 * h)
    if order == 2:
        return (p[..., 2:] - 2.0 * p[..., 1:-1] + p[..., :-2]) / h ** 2
    raise NotImplementedError("derivatives above second order per dimension are not implemented")


def as_pair(bc: Optional[Union[BoundaryCondition, tuple]]):
    """Accept one condition for both sides or a (left, right) pair."""
    if bc is None:
        return Extrapolate(), Extrapolate()
    if isinstance(bc, BoundaryCondition):
        return bc, bc
    left, right = bc
    return (left or Extrapolate()), (right or Extrapolate())
