"""Parameter transforms: the optimizer works on an unconstrained variable z, the physics sees theta = forward(z).

Parameters that span many orders of magnitude or have bounds converge much better this way (for example a
diffusivity of 1e-9 m^2/s through Log, or a fraction in (0, 1) through Logit).

Each transform may carry a scale: Log(scale=1e-9) means theta = 1e-9 * exp(z), so z is order one at the expected value.
"""

from __future__ import annotations

import jax.numpy as jnp


class Transform:
    def forward(self, z):
        raise NotImplementedError

    def inverse(self, theta):
        raise NotImplementedError


class Identity(Transform):
    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def forward(self, z):
        return self.scale * z

    def inverse(self, theta):
        return theta / self.scale


class Log(Transform):
    """theta = scale * exp(z): positive parameters."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def forward(self, z):
        return self.scale * jnp.exp(z)

    def inverse(self, theta):
        return jnp.log(theta / self.scale)


class Bounded(Transform):
    """theta = lo + (hi - lo) * sigmoid(z): parameters with hard bounds."""

    def __init__(self, lo: float, hi: float):
        if not hi > lo:
            raise ValueError("Bounded needs hi > lo")
        self.lo, self.hi = lo, hi

    def forward(self, z):
        return self.lo + (self.hi - self.lo) / (1.0 + jnp.exp(-z))

    def inverse(self, theta):
        s = (theta - self.lo) / (self.hi - self.lo)
        return jnp.log(s / (1.0 - s))


def Logit():
    """theta in (0, 1)."""
    return Bounded(0.0, 1.0)


def make(spec) -> Transform:
    """Build a transform from an instance, None, 'identity', 'log', 'logit' or ('bounded', lo, hi)."""
    if spec is None:
        return Identity()
    if isinstance(spec, Transform):
        return spec
    if isinstance(spec, str):
        key = spec.lower()
        if key == "identity":
            return Identity()
        if key == "log":
            return Log()
        if key == "logit":
            return Logit()
    if isinstance(spec, (tuple, list)) and len(spec) == 3 and str(spec[0]).lower() == "bounded":
        return Bounded(float(spec[1]), float(spec[2]))
    raise ValueError(f"unknown transform {spec!r}")
