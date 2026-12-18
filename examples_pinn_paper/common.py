"""Shared pieces for the PINN-paper comparisons: one L-BFGS driver used by both methods, and a small JAX PINN.

Both methods run the same optimizer (optax L-BFGS with its default zoom line search) in float64 on the same machine,
so the comparison is between the representations: grid values + collocation defects versus a neural network +
automatic differentiation. Each run is split into chunks so the error can be recorded against wall time.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optax.tree
from jax.flatten_util import ravel_pytree


def lbfgs_history(fun, x0, max_iter, chunk, report, tol=1e-12, time_limit=None, memory=10, rel_tol=None):
    """Minimize fun from x0 with L-BFGS. After every ``chunk`` iterations call report(x) -> dict and record it with
    the wall time (compilation included, as a user would see it). Stops at max_iter, gradient norm < tol, or
    time_limit seconds, or when a whole chunk lowers the loss by less than rel_tol (relative).
    Returns (x, history list)."""
    opt = optax.lbfgs(memory_size=memory)
    vg = optax.value_and_grad_from_state(fun)

    def step(carry):
        params, state = carry
        value, grad = vg(params, state=state)
        updates, state = opt.update(grad, state, params, value=value, grad=grad, value_fn=fun)
        return optax.apply_updates(params, updates), state

    @jax.jit
    def run_chunk(params, state, stop_at):
        def cont(carry):
            _, st = carry
            it = optax.tree.get(st, "count")
            g = optax.tree.norm(optax.tree.get(st, "grad"))
            return (it == 0) | ((it < stop_at) & (g >= tol))
        return jax.lax.while_loop(cont, step, (params, state))

    t0 = time.time()
    params, state = jnp.asarray(x0), opt.init(jnp.asarray(x0))
    hist = [dict(iter=0, time=0.0, loss=float(fun(params)), **report(params))]
    it = 0
    while it < max_iter:
        params, state = run_chunk(params, state, min(it + chunk, max_iter))
        params.block_until_ready()
        it_new = int(optax.tree.get(state, "count"))
        g = float(optax.tree.norm(optax.tree.get(state, "grad")))
        hist.append(dict(iter=it_new, time=time.time() - t0, loss=float(fun(params)), grad=g, **report(params)))
        if it_new == it or g < tol or (time_limit and hist[-1]["time"] > time_limit):
            break
        prev_loss = hist[-2]["loss"]
        if rel_tol and len(hist) > 2 and prev_loss - hist[-1]["loss"] < rel_tol * abs(prev_loss):
            break
        it = it_new
    return params, hist


def adam_history(fun, x0, n_iter, chunk, report, lr=1e-3, time_limit=None):
    """Adam (as in Raissi's code, learning rate 1e-3) with the same chunked recording as lbfgs_history."""
    opt = optax.adam(lr)
    grad = jax.value_and_grad(fun)

    @jax.jit
    def run_chunk(params, state):
        def body(_, carry):
            p, s = carry
            _, g = grad(p)
            u, s = opt.update(g, s, p)
            return optax.apply_updates(p, u), s
        return jax.lax.fori_loop(0, chunk, body, (params, state))

    t0 = time.time()
    params, state = jnp.asarray(x0), opt.init(jnp.asarray(x0))
    hist = [dict(iter=0, time=0.0, loss=float(fun(params)), **report(params))]
    for c in range(n_iter // chunk):
        params, state = run_chunk(params, state)
        params.block_until_ready()
        hist.append(dict(iter=(c + 1) * chunk, time=time.time() - t0, loss=float(fun(params)), **report(params)))
        if time_limit and hist[-1]["time"] > time_limit:
            break
    return params, hist


def join(*hists):
    """Concatenate histories of consecutive phases, offsetting iterations and times."""
    out, t_off, it_off = [], 0.0, 0
    for h in hists:
        for r in (h if not out else h[1:]):
            out.append(dict(r, time=r["time"] + t_off, iter=r["iter"] + it_off))
        t_off, it_off = out[-1]["time"], out[-1]["iter"]
    return out


# ------------------------------------------------------------------------------------------------------ PINN
def init_mlp(key, layers):
    """Xavier-normal weights, zero biases (as in Raissi's code)."""
    params = []
    for din, dout in zip(layers[:-1], layers[1:]):
        key, sub = jax.random.split(key)
        params.append((jax.random.normal(sub, (din, dout)) * np.sqrt(2.0 / (din + dout)), jnp.zeros(dout)))
    return params


def mlp(params, z, lb, ub):
    """Inputs scaled to [-1, 1], tanh hidden layers, linear output. z: (d,) -> (out,)."""
    h = 2.0 * (z - lb) / (ub - lb) - 1.0
    for W, b in params[:-1]:
        h = jnp.tanh(h @ W + b)
    W, b = params[-1]
    return h @ W + b


def flatten(tree):
    """A pytree as one flat vector, and the function that rebuilds it."""
    return ravel_pytree(tree)


def time_to(hist, key, target):
    """Wall time at which hist[key] first falls to target or below (None if never)."""
    for h in hist:
        if h[key] <= target:
            return h["time"]
    return None
