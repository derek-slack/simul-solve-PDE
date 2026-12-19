"""Grid refinement driven by the solution: spatial nodes where the states change fastest, time nodes where the
collocation leaves the largest physics residual, and the continuation loop that solves on each new grid from the
previous solution.

Space and time are refined by the same rule, equidistribution of a monitor, with the monitor from what each
dimension's discretization gets wrong: in space the state's gradient (central differences lose accuracy where it is
steep), in time the residual of the Hermite cubic between the collocation points (Network.collocation_error).
"""

import time

import jax.numpy as jnp
import numpy as np

from .boundary import Periodic
from .PhysicalNetwork import equidistribute, place_time_nodes


def adapt_grid(net, x, space=None, time_nodes=None, states=None, share=0.5, max_ratio=1.2, time_share=0.5,
               time_max_ratio=2.0):
    """Node coordinates for a new grid, from the solution x of network net.

    space: the number of nodes of every spatial dimension (an int), or a dict {dim: n} (dimensions left out keep
    their nodes). Each listed dimension is placed by equidistribute() from the states' largest gradient along it
    (each state scaled by its range, so states in different units count alike; `states` limits which ones). A
    dimension periodic for every state stays uniform (a stretched periodic grid is not supported).
    time_nodes: the number of time nodes, placed by place_time_nodes() from net.collocation_error(x); None keeps
    the current time nodes.
    share, max_ratio (space) and time_share, time_max_ratio (time): the fraction of nodes that follow the monitor
    and the bound on the ratio of neighbouring steps. Space is bounded more tightly because central differences
    keep second order only on a smoothly varying grid; each Hermite-Simpson interval is exact to its own order
    whatever its neighbours' size, so in time the bound only keeps steps from jumping.

    Returns (coords, info): coords holds every dimension ('t' and each spatial one), ready for Network.set_grid;
    info the largest neighbour ratio per dimension and the largest interval residual."""
    info = {}
    coords = {"t": np.asarray(net.t_nodes, float)}
    if time_nodes:
        r = net.collocation_error(x)
        coords["t"], info["t_ratio"] = place_time_nodes(coords["t"], r, int(time_nodes), share=time_share,
                                                        max_ratio=time_max_ratio)
        info["residual"] = float(np.max(r))
    dims = {d: np.asarray(c, float) for d, c in net.coords.items()}
    if space is None:
        counts = {}
    elif isinstance(space, dict):
        counts = {d: int(n) for d, n in space.items()}
    else:
        counts = {d: int(space) for d in dims}
    unknown = [d for d in counts if d not in dims]
    if unknown:
        raise ValueError(f"no spatial dimensions {unknown}")
    X, _ = net._flat_to_vec(jnp.asarray(x))
    use = [s for s in (states or net.states) if s in net.states]
    for d, xo in dims.items():
        if d not in counts:
            coords[d] = xo
            continue
        n = counts[d]
        having = [s for s in use if d in net.states[s].axes_map]
        if all(all(isinstance(c, Periodic) for c in net.states[s].bc[d]) for s in having):
            coords[d] = np.linspace(xo[0], xo[-1], n)
            info[f"{d}_ratio"] = 1.0
            continue
        rows = []
        for s in having:
            v = np.moveaxis(np.asarray(X[s]), net.states[s].axes_map[d], -1).reshape(-1, xo.size)
            scale = np.ptp(v)
            rows.append(v / scale if scale > 0 else v)
        coords[d], info[f"{d}_ratio"] = equidistribute(xo, np.concatenate(rows), n, share=share, max_ratio=max_ratio)
    return coords, info


def refine(build, net, x, stages, solve=None, parameters=None, verbose=True, **adapt_options):
    """Continuation over a sequence of grids: for each stage, place new nodes from the current solution
    (adapt_grid), build the network on them, start from the current solution carried over (Network.transfer) and
    solve.

    build(coords, **kwargs) -> a discretized Network on the given node coordinates (call net.set_grid(coords) in it
    before adding data and priors). stages: a list of dicts, each holding adapt_grid arguments
    (e.g. {'space': 257, 'time_nodes': 50}) or explicit nodes under 'coords' (dimensions left out keep their
    nodes), and optionally 'build': keyword arguments for build (e.g. a physics weight for that stage).
    solve(net, x0) -> (x, history); default gauss_newton.levenberg_marquardt. parameters: values for parameters
    the first new network adds. adapt_options are passed to every adapt_grid call (share, max_ratio, ...).

    Returns (net, x, records), one record per stage: the coordinates, adapt_grid's info, the solver history and the
    wall time."""
    if solve is None:
        from .gauss_newton import levenberg_marquardt
        solve = levenberg_marquardt
    records = []
    for k, stage in enumerate(stages):
        t0 = time.time()
        stage = dict(stage)
        kwargs = stage.pop("build", {})
        if "coords" in stage:
            coords = {"t": np.asarray(net.t_nodes, float), **{d: np.asarray(c, float) for d, c in net.coords.items()}}
            coords.update({d: np.asarray(c, float) for d, c in stage.pop("coords").items()})
            info = {}
            if stage:
                raise ValueError(f"a stage with 'coords' takes no adapt_grid arguments: {sorted(stage)}")
        else:
            coords, info = adapt_grid(net, x, **{**adapt_options, **stage})
        new = build(coords, **kwargs)
        x0 = net.transfer(x, new, parameters if k == 0 else None)
        x, hist = solve(new, x0)
        net = new
        records.append(dict(coords=coords, info=info, history=hist, time=time.time() - t0))
        if verbose:
            shape = " x ".join(f"{len(c)} {d}" for d, c in coords.items())
            ratios = ", ".join(f"{key[:-6]} {v:.2f}" for key, v in info.items() if key.endswith("_ratio"))
            print(f"  refine stage {k + 1}: {shape}, neighbour ratios {ratios or '-'}, loss {hist[-1]['loss']:.4e}, "
                  f"{records[-1]['time']:.1f} s", flush=True)
    return net, np.asarray(x), records
