"""simul_solve: simultaneous state and parameter estimation for PDEs by direct collocation."""

from .PhysicalNetwork import FitResult, Inputs, Mesh, Network, Ops, Solver, equidistribute, place_time_nodes
from .boundary import Dirichlet, Extrapolate, Neumann, Periodic, Unknown
from .adapt import adapt_grid, refine
from . import transforms

__version__ = "0.1.0"

__all__ = ["Network", "FitResult", "Mesh", "Solver", "Inputs", "Ops", "Dirichlet", "Neumann", "Periodic", "Extrapolate",
           "Unknown", "equidistribute", "place_time_nodes", "adapt_grid", "refine", "transforms"]
# The forward solver needs diffrax (optional extra): from simul_solve.forward import ForwardSolver
