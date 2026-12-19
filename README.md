# Physical-Network

A state and parameter estimation solving method for ODEs and PDEs by direct collocation.

The states on a space–time grid and the unknown parameters are all decision variables of one optimization. The
objective combines

| term | what it measures |
| --- | --- |
| physics | collocation defects in time (Hermite–Simpson or trapezoid) of dX/dt = f(t, X, θ, inputs) |
| data | measured states on their own data grid (interpolated from the physics grid), and/or observation functions of the states at any times |
| boundary | the residual u − g at Dirichlet boundary nodes |
| initial | the residual X(t₀) − X₀(θ), when an initial condition is set |

weighted by `p_weight`, `d_weight`, `bc_weight` and `ic_weight` (all 1 by default). Spatial derivatives are
second-order central differences; boundary conditions supply the ghost values beyond each end of the grid.
Everything is JAX. The default solver is Gauss–Newton (Levenberg–Marquardt) with an exact sparse Jacobian; optax
L-BFGS is also available.

`Network` holds the physics (states, parameters, equations, conditions, data). `Mesh` holds the discretization:
physics grids, each state's data grid, and the interpolation between them.

A forward solver (`simul_solve.forward`, diffrax) integrates the same equations by the method of lines. It gives initial
guesses for the collocation and can be differentiated through for single-shooting fits.

## Installation

From GitHub (no PyPI release yet):

```
pip install "simul-solve[forward] @ git+https://github.com/derek-slack/simul-solve-PDE"
```

or, for development, from a local checkout (edits take effect without reinstalling):

```
pip install -e ".[forward]"
```

Dependencies are jax, optax, sympy, numpy and scipy. The extra `forward` adds diffrax for the forward solver; `test` adds
pytest; `examples` adds matplotlib and scipy. For a GPU, install the CUDA build of jax first.

## Quick start

Declare the states and their grids, the parameters to estimate, the equations and the data, then fit:

```python
import jax
jax.config.update("jax_enable_x64", True)          # float64: the fits assume it
import numpy as np
from simul_solve import Network, Dirichlet, Neumann

net = Network()
U = net.add_state('U', t=(0, 0.5, 41), z=(0, 1, 21))           # (lo, hi, n) or an array of node coordinates
net.create_parameters(['D'], transforms={'D': 'log'})           # estimated; the optimizer works on log D
net.set_physics_equation('U', lambda: net.parameters['D'] * U.derivative['zz'])
net.set_boundary_condition('U', 'z', (Dirichlet(0.0), Neumann(0.0)))
net.set_initial_condition('U', np.sin(np.pi * np.linspace(0, 1, 21) / 2))
net.add_scattered_data('U', {'t': t_obs, 'z': z_obs}, u_obs, sigma=1e-3)   # measurements at any points
net.discretize(scaling='integral')                              # grid-independent loss terms
net.p_weight = net.bc_weight = net.ic_weight = 1e6              # hold the equations and conditions tightly

res = net.fit(net.pack({'U': 0.5}, {'D': 0.3}))                 # starting states and parameter values
res.parameters        # {'D': 0.5003}, in physical units
res.states['U']       # the fitted field on the grid, time first
res.converged, res.stop, res.iterations
res.evaluate(t, {'z': z})   # the solution anywhere inside the grid
res.diagnostics()     # parameter standard deviations and a misfit check (with true noise sigmas)
```

The grid is built from the states on first use. `net.fit` uses Gauss–Newton by default (and calls `discretize()` if
you have not). Set the scaling and weights as above: with the defaults ('raw' scaling, every weight 1) the physics is
too weak a penalty here, and the states simply follow the data. The rest of this README covers the full interface.

## Defining a problem

```python
from simul_solve import Network, Mesh, Solver
from simul_solve.boundary import Dirichlet, Neumann, Periodic
from simul_solve import transforms as tr
from simul_solve.forward import ForwardSolver

net = Network()
net.create_states(
    ['U'], [['t', 'z']],
    [[{'Physics Min Max': [0, 0.5], 'Data Min Max': [0.02, 0.48]},      # per state, per dimension
      {'Physics Min Max': [0, 1],   'Data Min Max': [0.08, 0.97]}]],
    [{'Num PLP': 41, 'Num DLP': 15}],                                   # per state ('Num DLP' 0: no state data)
    [[{'Num PLP': 41, 'Num DLP': 15}, {'Num PLP': 21, 'Num DLP': 6}]])  # per state, per dimension
net.create_parameters(['D'], transforms={'D': 'log'})                    # optimizer works on log D
net.set_constants({'u_b': 0.5})                                         # known, not estimated
net.set_inputs({'q': (t_samples, q_samples)})                           # forcing: callable of t, or samples

Mesh({'spacing': 'Regular'}).build_from_network(net)                    # attaches itself as net.mesh
```

A plain `[lo, hi]` in place of the domain dict gives a physics range only; data for that state are then taken at its
first `Num DLP` time nodes (the original convention). `net.set_grid()` is shorthand for a regular mesh.

### Mesh

`'Regular'` spaces every dimension with `linspace` over its range: physics nodes over `Physics Min Max`, data points
over `Data Min Max`. `'Custom'` takes coordinates:

```python
Mesh({'spacing': 'Custom'}).build_from_network(
    net,
    custom_spacing_physics={'t': t_nodes},                  # time spaced freely; space uniform or smoothly stretched
    custom_spacing_data={'U': {'t': t_sensor, 'z': z_sensor}})
```

Dimensions left out fall back to regular spacing. Node spacing is `(max − min)/(n − 1)`, the same as the node
positions. Data are interpolated linearly and separably in each dimension (`mesh.P[state][dim]` holds the
physics × data matrices); data outside the physics range raise an error instead of being extrapolated. If a
`'dt'` option disagrees with the mesh, the mesh is used and a warning says so.

### Equations

A sympy expression (no arguments):

```python
net.set_physics_equation('U', lambda: net.parameters['D'] * net.states['U'].derivative['zz'])
```

or a JAX callable `f(t, X, theta, inputs, ops)` returning dX/dt on the grid. `theta` holds parameters and constants
in physical units. `ops.d` differentiates any array laid out like a state, including functions of the state, which
sympy cannot express:

```python
phi = lambda u: u + u**3
flux = (Dirichlet(lambda t, th, u: phi(th['u_b'])), Neumann(lambda t, th, u: -u['q'] / th['D']))
net.set_physics_equation('U', lambda t, X, th, u, ops:
                         th['D'] * ops.d(phi(X['U']), 'zz', like='U', bc={'z': flux}))
```

A condition on U is not a condition on φ(U), so derivatives of derived fields take their own `bc`.

### Boundary conditions

`net.set_boundary_condition('U', 'z', (left, right))`, or one condition for both ends. Values are constants or
callables `g(t, theta, inputs)`.

| condition | meaning |
| --- | --- |
| `Extrapolate()` | none (default); first derivative one-sided second order at the ends |
| `Dirichlet(g)` | u = g; the node's defect is replaced by the residual u − g |
| `Neumann(g)` | du/dz = g (coordinate direction, not outward normal) |
| `Periodic()` | the end nodes are the same point |

### Initial conditions and observations

```python
net.set_initial_condition('U', lambda th, u: jnp.full(21, th['u_b']))  # or an array
net.add_observation('surface', lambda t, X, th, u, ops: jnp.log(X['U'][:, -1]), t_obs, y_obs, sigma=1e-3)
```

Observations are for data that are a function of the states rather than a state itself. States between time nodes
come from the cubic Hermite polynomial through the node values and their time derivatives, the same polynomial
Hermite–Simpson collocates.

### Solving

```python
net.discretize()                                    # 'Hermite-Simpson' (default) or 'trapezoid'
x0 = ForwardSolver(net).initial_guess({'D': 0.3})   # forward-solved states as the starting point (or net.pack)
res = net.fit(x0, {'U': u_data})                    # state data on its data grid; Gauss-Newton by default
res.parameters, res.states                          # physical units / arrays on the grid (net.unpack(res.x))
res.terms                                           # each loss term at the solution
```

Options go to the solver: `net.fit(x0, max_iter=50, tol=1e-12, verbose=True, time_limit=600)` for Gauss–Newton
(`simul_solve.gauss_newton.levenberg_marquardt`), or `net.fit(x0, method='l-bfgs', maxiter=5000, atol=1e-12)`.
`res.stop` says why the solver stopped: `'converged'`, `'max_iter'`, `'time_limit'`, or `'no_decrease'` (no damped
step lowered the loss: usually the floating-point floor at a minimum, otherwise a sign of a wrong Jacobian). L-BFGS
needs thousands of iterations on collocation problems where Gauss–Newton needs tens.

`net.pack(states, parameters)` and `net.unpack(x)` convert between the decision vector and named values; `pack`
broadcasts a constant or a single spatial profile to the whole grid. The older `Solver(net, method, options).fit(x0)`
still works.

### Refining the grid from the solution

Write the model once as a function of its node coordinates, solve on a coarse grid, then let `refine` place new
nodes from each solution and carry the solution over as the next starting point:

```python
from simul_solve import Network, refine
from simul_solve.gauss_newton import levenberg_marquardt

def build(coords, p_weight=1e6):          # coords = {'t': ..., 'x': ...}
    net = Network()
    ...                                    # create_states, create_parameters
    net.set_grid(coords)                   # the coordinates set the node counts
    ...                                    # equations, data, priors, boundary conditions
    net.discretize(scaling='integral')
    net.p_weight = p_weight
    return net

net = build({'t': np.linspace(0, 1, 100), 'x': np.linspace(-1, 1, 65)})
x, _ = levenberg_marquardt(net, x0)
net, x, records = refine(build, net, x, [{'space': 129}, {'space': 257, 'time_nodes': 50}])
U = net.evaluate(x, t_query, {'x': x_query})['U']   # the solution anywhere inside the grid
```

Spatial nodes go where the states are steep (`equidistribute`), time nodes where the collocation leaves the largest
physics residual between its collocation points (`Network.collocation_error`, `place_time_nodes`); both keep
neighbouring steps within a set ratio. A stage may instead give explicit nodes, `{'coords': {'x': ...}}`, and
`build` arguments, `{'build': {'p_weight': 1e8}}`; `solve=` swaps in another optimizer. The pieces are public too:
`adapt_grid(net, x, space=..., time_nodes=...)` returns the new coordinates, `net.transfer(x, new_net)` the
starting point on another grid, and `net.evaluate(x, t, coords)` the states on any tensor grid (Hermite cubic in
time, cubic spline in space).

## Notes

- Time is the first axis of every state.
- Dirichlet and initial conditions are penalties, so they hold to the level of the rest of the loss. Raise
  `bc_weight` or `ic_weight` to tighten them.
- At a Neumann boundary node the ghost-node second derivative is first order pointwise; the solution is still second
  order (see `tests/`).

## Tests

```
pip install -e ".[test]"
python -m pytest -q
```
