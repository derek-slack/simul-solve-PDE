"""Levenberg-Marquardt (damped Gauss-Newton) for the collocation least-squares problem, with a sparse Jacobian.

The loss is sum(r**2) for the residual vector of Network.residuals. Every residual depends on the parameters and on
the states at two adjacent time rows (kk, kk + 1). Two state columns at the same spatial node whose time rows differ
by an even number therefore never meet in one residual, so the Jacobian is recovered exactly from one JVP per
(state, row parity, spatial node) and one per parameter: 2 * n_spatial + n_parameters JVPs however many time nodes
there are. Without observations every residual also has an anchor node (Network.residual_space_anchors) and
depends only on nodes within some reach of it, measured from the equations at the first call; columns are then
colored in space too (spatial index mod m per dimension, m = 2 * reach + 1): about 2 * m^d * n_states + n_parameters
JVPs suffice, whatever the grid size. Every Jacobian is checked against one JVP along a random direction, so a wider
or nonlocal dependence the measurement missed widens the coloring instead of giving a wrong Jacobian. On a periodic grid of N = n - 1 distinct points
distances are taken around the circle, m divides N, and the duplicate end node gets a group of its own. The damped normal equations are solved with a sparse direct solver: PARDISO (pip install pypardiso; nested-
dissection ordering, fast on these grid-structured matrices) when installed, else SuperLU, whose minimum-degree
orderings fill in badly here and limit it to small grids.

This uses the structure L-BFGS ignores: on a collocation problem the curvature is set by the stiffness of the
discretized PDE, and L-BFGS needs thousands of iterations where Gauss-Newton needs tens.
"""

import os
import time
import warnings
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from .PhysicalNetwork import Ops

# PARDISO (Intel MKL) runs single-threaded unless MKL_NUM_THREADS is set: with its default thread pool, idle MKL
# threads keep spinning after each solve and slow everything else on the CPU (measured: 23.9 s with the default, 15.9 s
# single-threaded, same results). Takes effect if set before MKL loads, which happens on the first solve.
os.environ.setdefault("MKL_NUM_THREADS", "1")


def _spd_solve(M, b):
    """Solve M y = b for a sparse symmetric positive definite M (in float64 whatever JAX's precision)."""
    M, b = M.astype(np.float64), np.asarray(b, dtype=np.float64)
    try:
        import pypardiso
    except ImportError:
        return spla.spsolve(M.tocsc(), b, permc_spec="COLAMD")
    solver = pypardiso.PyPardisoSolver(mtype=2)  # real SPD: Cholesky
    y = solver.solve(sps.triu(M, format="csr"), b)
    solver.free_memory(everything=True)
    return y




class SPDSolver:
    """Repeated solves with sparse symmetric positive definite matrices that share a sparsity pattern, as in the
    Levenberg-Marquardt loop (the pattern of J^T J + mu D stays put while its values change).

    With pypardiso, PARDISO's analysis (fill-reducing reordering and symbolic factorization, phase 11) runs once per
    pattern and each solve only refactors numerically and solves (phase 23); the analysis is redone automatically
    when the pattern changes. Without pypardiso it falls back to a fresh SuperLU factorization per solve."""

    def __init__(self):
        try:
            import pypardiso
            self.solver = pypardiso.PyPardisoSolver(mtype=2)
        except ImportError:
            self.solver = None
        self.key = None
        self.analyses = 0

    def solve(self, M, b):
        """b may be a vector or a matrix of right-hand sides (columns)."""
        M, b = M.astype(np.float64), np.asarray(b, dtype=np.float64)
        if self.solver is None:
            if b.ndim == 2:
                return spla.splu(M.tocsc(), permc_spec="COLAMD").solve(b)
            return spla.spsolve(M.tocsc(), b, permc_spec="COLAMD")
        U = sps.triu(M, format="csr")
        U.sort_indices()
        key = (U.shape, U.nnz, hash(U.indptr.tobytes()), hash(U.indices.tobytes()))
        s = self.solver
        if key != self.key:
            if self.key is not None:
                s.free_memory(everything=False)
            s.set_phase(11)
            s._call_pardiso(U, np.zeros(U.shape[0]))
            self.key = key
            self.analyses += 1
        s.set_phase(23)
        return s._call_pardiso(U, np.asfortranarray(b) if b.ndim == 2 else np.ascontiguousarray(b))

    def close(self):
        if self.solver is not None:
            self.solver.free_memory(everything=True)


class BlockCG:
    """The damped Gauss-Newton step (J^T J + mu D) dx = -g by preconditioned conjugate gradients, without factoring
    the whole matrix: products with J^T J are two sparse products with J, and the preconditioner is block-Jacobi over
    blocks of `time_block` consecutive time rows (all states, all spatial nodes of those rows) plus one dense block
    for the parameters. Each block is factored on its own (SuperLU), independently of the others, so the cost grows
    like the number of blocks times a small spatial factorization, not like a factorization of the full
    space-time system. CG stops at relative residual `rtol` (an inexact Newton step: the Levenberg-Marquardt
    acceptance test guards it)."""

    def __init__(self, jac, time_block=4, rtol=1e-6, max_iter=2000, coarsen=4):
        """coarsen: spatial coarsening factor of the coarse-grid correction (0 or 1: none). The coarse grid keeps
        every coarsen-th node in each spatial dimension (only dimensions where (n - 1) is divisible by it) and every
        time row; the coarse operator is the Galerkin product P^T (J^T J + mu D) P with P interpolating linearly in
        space, and the preconditioner is symmetric multiplicative: block solve, coarse correction, block solve. The
        coarse grid takes the smooth, global modes that the time blocks alone cannot, which would otherwise make the
        CG count grow as the grid is refined."""
        self.jac, self.time_block, self.rtol, self.max_iter = jac, time_block, rtol, max_iter
        self.iterations, self.failures = [], 0
        self._coarse = SPDSolver()
        nt = jac.blocks[0][2]
        self.groups = []
        for k0 in range(0, nt, time_block):
            idx = [off + np.arange(k0, min(k0 + time_block, nt))[:, None] * nsp + np.arange(nsp)[None, :]
                   for _, off, nt_, nsp, _S in jac.blocks]
            self.groups.append(np.concatenate([i.ravel() for i in idx]))
        self.params = np.arange(jac.n_p)
        self.P = self._prolongation(coarsen) if coarsen and coarsen > 1 else None

    def _prolongation(self, c):
        """Sparse P (fine unknowns x coarse unknowns): parameters kept, each state interpolated linearly in space
        from every c-th node (in index space), time rows kept."""
        def interp_1d(n):
            if (n - 1) % c or n <= c:
                return sps.identity(n, format="csr")
            nc = (n - 1) // c + 1
            rows, cols, vals = [], [], []
            for i in range(n):
                j, r = divmod(i, c)
                if r == 0:
                    rows.append(i), cols.append(j), vals.append(1.0)
                else:
                    w = r / c
                    rows += [i, i]
                    cols += [j, j + 1]
                    vals += [1 - w, w]
            return sps.csr_matrix((vals, (rows, cols)), shape=(n, nc))

        mats = [sps.identity(self.jac.n_p, format="csr")]
        for _, off, nt, nsp, S in self.jac.blocks:
            M = sps.identity(nt, format="csr")
            for n in S:
                M = sps.kron(M, interp_1d(n), format="csr")
            mats.append(M)
        P = sps.block_diag(mats, format="csr")
        return P if P.shape[1] < P.shape[0] else None

    def prepare(self, J):
        """Per Gauss-Newton iteration: the pieces that do not depend on the damping."""
        self.J = J.tocsr()
        self.JT = self.J.T.tocsr()
        Jc = self.J.tocsc()
        self.d = np.asarray(self.J.multiply(self.J).sum(axis=0)).ravel()
        self.d = np.maximum(self.d, 1e-12 * self.d.max())
        self.blocks = [(Jc[:, g].T @ Jc[:, g]).tocsc() for g in self.groups]
        Jp = Jc[:, self.params].toarray()
        self.App = Jp.T @ Jp
        if self.P is not None:
            JcP = (self.J @ self.P).tocsr()
            self.Ac0 = (JcP.T @ JcP).tocsr()
            self.PdP = None
        return self.d

    def solve(self, b, mu):
        n = self.J.shape[1]
        d = self.d
        factors = [spla.splu((B + sps.diags(mu * d[g])).tocsc(), permc_spec="COLAMD")
                   for B, g in zip(self.blocks, self.groups)]
        Pinv = np.linalg.inv(self.App + np.diag(mu * d[self.params])) if self.params.size else None

        def block(v):
            z = np.empty_like(v)
            for lu, g in zip(factors, self.groups):
                z[g] = lu.solve(v[g])
            if Pinv is not None:
                z[self.params] = Pinv @ v[self.params]
            return z

        Amul = lambda v: self.JT @ (self.J @ v) + mu * d * v
        if self.P is None:
            prec = block
        else:
            Ac = self.Ac0 + (self.P.T @ sps.diags(mu * d) @ self.P)
            coarse = self._coarse  # one solver kept: the coarse pattern is fixed, so its analysis is reused
            coarse_solve = lambda v: coarse.solve(Ac, v)

            def prec(v):  # symmetric multiplicative two-level: block, coarse, block
                z = block(v)
                z = z + self.P @ coarse_solve(self.P.T @ (v - Amul(z)))
                return z + block(v - Amul(z))

        A = spla.LinearOperator((n, n), matvec=Amul, dtype=float)
        M = spla.LinearOperator((n, n), matvec=prec, dtype=float)
        count = [0]
        y, info = spla.cg(A, b, rtol=self.rtol, maxiter=self.max_iter, M=M,
                          callback=lambda _: count.__setitem__(0, count[0] + 1))
        self.iterations.append(count[0])
        if info != 0:  # not converged to rtol (or a breakdown): the step is still tried and judged by the loss
            self.failures += 1
        return y

    def close(self):
        self._coarse.close()


class SparseJacobian:
    def __init__(self, network, data=None, batch=64, space_coloring=True):
        """The residual and JVP functions are compiled with the hyperparameters as an argument (self.hyper:
        {'roughness': {state: sigma}, 'p_weight': value}; None: the network's stored values), so changing them reuses
        the compiled code."""
        self.net, self.data, self.batch = network, data, batch
        self.hyper = None
        self.kk = network.residual_intervals(data)
        anchors = network.residual_space_anchors(data) if space_coloring else None
        self.anchor, self.periods = anchors if anchors is not None else (None, None)
        self.reach, self.m = None, None  # measured from the equations at the first call (_measure_reach)
        self.checks = 0
        self.n_p = len(network.parameters)
        self.blocks, off = [], self.n_p
        for s, st in network.states.items():
            nt, nsp = st.grid_shape[0], int(np.prod(st.grid_shape[1:]))
            self.blocks.append((s, off, nt, nsp, tuple(st.grid_shape[1:])))
            off += st.n_points
        self.n = off
        self.rows_for = {a: np.where(self.kk % 2 == a, self.kk, self.kk + 1) for a in (0, 1)}
        fh = lambda x, h: network.residuals(x, data, roughness=None if h is None else h["roughness"],
                                           p_weight=None if h is None else h["p_weight"],
                                           boundary_roughness=None if h is None else h["broughness"])
        self.timing = {k: 0.0 for k in ("jac: tangents (host)", "jac: JVPs (device)", "jac: unpack (host)",
                                         "jac: sparse build (host)")}
        self._f = jax.jit(fh)
        self._jvps = jax.jit(jax.vmap(lambda x, v, h: jax.jvp(lambda y: fh(y, h), (x,), (v,))[1],
                                      in_axes=(None, 0, None)))

    def f(self, x):
        return self._f(jnp.asarray(x), self._hyper())

    def jvps(self, x, V):
        return self._jvps(x, V, self._hyper())

    def _hyper(self):
        if self.hyper is None:
            return None
        return {"roughness": {k: jnp.asarray(v, dtype=float) for k, v in self.hyper["roughness"].items()},
                "broughness": {k: jnp.asarray(v, dtype=float) for k, v in self.hyper.get("broughness", {}).items()},
                "p_weight": jnp.asarray(self.hyper["p_weight"], dtype=float)}

    def _set_colors(self, reach):
        """Colors per spatial dimension: index mod m, m = 2 reach + 1, so two nodes of one color are never both
        within reach of one anchor (m divides the period of a periodic dimension). Where no such m saves work, the
        columns are colored in time only."""
        self.reach, self.m = list(reach), []
        S = self.blocks[0][4]
        for r, per, n in zip(self.reach, self.periods, S):
            m = 2 * r + 1
            if per is not None:
                divisors = [mm for mm in range(m, per // 2 + 1) if per % mm == 0]
                if not divisors:
                    self.anchor, self.m = None, None
                    return
                m = divisors[0]
            elif m >= n:
                self.anchor, self.m = None, None
                return
            self.m.append(m)

    def _measure_reach(self, x):
        """How far, per spatial dimension, a residual reaches from its anchor node: JVPs with one-hot tangents at
        nodes near each end and in the middle of every state's grid (every combination in several dimensions), at a
        slightly perturbed x so that no dependence vanishes by an exact zero. The reach is then a property of the
        equations, priors and boundary conditions actually set, not an assumed stencil width; every Jacobian is still
        checked against a random JVP (see __call__), which catches a dependence these probes miss."""
        rng = np.random.default_rng(0)
        xp = jnp.asarray(x + 1e-3 * rng.standard_normal(np.shape(x)) * (1 + np.abs(x)))
        probes = []
        for s, off, nt, nsp, S in self.blocks:
            tt = nt // 2
            pos = [sorted({min(max(p, 0), n - 1) for p in (0, 1, 2, 3, n // 2, n - 4, n - 3, n - 2, n - 1)})
                   for n in S]
            for node in product(*pos):
                probes.append((tt, node, off + tt * nsp + int(np.ravel_multi_index(node, S))))
        reach = [0] * len(self.periods)
        for i0 in range(0, len(probes), self.batch):
            chunk = probes[i0:i0 + self.batch]
            V = np.zeros((self.batch, self.n))
            for b, (_, _, col) in enumerate(chunk):
                V[b, col] = 1.0
            out = np.asarray(self.jvps(xp, jnp.asarray(V)))
            for b, (tt, node, _) in enumerate(chunk):
                nz = np.nonzero(out[b])[0]
                if np.any((self.kk[nz] != tt) & (self.kk[nz] != tt - 1)):
                    raise RuntimeError("a residual depends on states beyond its two time rows: the Jacobian cannot be "
                                       "colored in time")
                for k, per in enumerate(self.periods):
                    d = np.abs(self.anchor[nz, k] - node[k])
                    if per:
                        d = np.minimum(d % per, per - d % per)
                    if d.size:
                        reach[k] = max(reach[k], int(d.max()))
        return reach

    def _color_nodes(self, S, combo):
        """Flat spatial indices of the nodes of one color combination (per dimension a color or 'end')."""
        per_dim = []
        for k, c in enumerate(combo):
            if c == "end":
                per_dim.append(np.array([S[k] - 1]))
            else:
                per = self.periods[k]
                per_dim.append(np.arange(c, per if per else S[k], self.m[k]))
        grids = np.meshgrid(*per_dim, indexing="ij")
        return np.ravel_multi_index(tuple(g.ravel() for g in grids), S)

    def _group_tangents(self, groups):
        V = np.zeros((len(groups), self.n))
        for b, g in enumerate(groups):
            if g[0] == "check":
                V[b] = self._check_v
            elif g[0] == "p":
                V[b, g[1]] = 1.0
            else:
                _, off, nt, nsp, S, a, combo = g
                cols = np.array([combo]) if self.anchor is None else self._color_nodes(S, combo)
                V[b, (off + np.arange(a, nt, 2)[:, None] * nsp + cols[None, :]).ravel()] = 1.0
        return V

    def __call__(self, x):
        """The sparse Jacobian at x, from colored JVPs. One more JVP, along a random direction v (it usually fills
        a padding slot of the last batch, so it costs nothing), checks it: if J v differs from the JVP beyond
        rounding, some residual depends on nodes the coloring assumed it does not (a wider stencil or a nonlocal
        term). The reach is then doubled and the Jacobian rebuilt, down to coloring in time only; if even that
        fails, an error is raised rather than a wrong Jacobian returned."""
        x = np.asarray(x, dtype=float)
        if self.anchor is not None and self.reach is None:
            self._set_colors(self._measure_reach(x))
        while True:
            J, err = self._build(x)
            if err <= 0:
                return J
            if self.anchor is None:
                raise RuntimeError(f"sparse Jacobian disagrees with a JVP (relative error {err:.1e}) even with "
                                   "columns colored in time only: a residual depends on states beyond its two time "
                                   "rows")
            warnings.warn(f"sparse Jacobian disagrees with a JVP (relative error {err:.1e}): a residual reaches more "
                          f"than {self.reach} nodes from its anchor; coloring with twice that reach", stacklevel=2)
            self._set_colors([2 * r + 1 for r in self.reach])

    def _build(self, x):
        rng = np.random.default_rng(self.checks)
        self.checks += 1
        self._check_v = rng.choice([-1.0, 1.0], self.n)
        groups = [("p", i) for i in range(self.n_p)]
        for s, off, nt, nsp, S in self.blocks:
            if self.anchor is None:
                combos = range(nsp)
            else:
                lists = [list(range(m)) + (["end"] if per else []) for m, per in zip(self.m, self.periods)]
                combos = list(product(*lists))
            groups += [("s", off, nt, nsp, S, a, c) for a in (0, 1) for c in combos]
        groups.append(("check",))
        rows, cols, vals = [], [], []
        check = None
        x = jnp.asarray(x)
        T = self.timing
        for i0 in range(0, len(groups), self.batch):
            chunk = groups[i0:i0 + self.batch]
            t = time.perf_counter()
            V = self._group_tangents(chunk)
            if len(chunk) < self.batch:  # keep one compiled shape
                V = np.vstack([V, np.zeros((self.batch - len(chunk), self.n))])
            V = jnp.asarray(V)
            T["jac: tangents (host)"] += time.perf_counter() - t
            t = time.perf_counter()
            out = np.asarray(self.jvps(x, V))  # np.asarray waits for the device
            T["jac: JVPs (device)"] += time.perf_counter() - t
            t = time.perf_counter()
            for b, g in enumerate(chunk):
                if g[0] == "check":
                    check = out[b]
                    continue
                nz = np.nonzero(out[b])[0]
                if g[0] == "p":
                    c = np.full(nz.size, g[1])
                else:
                    _, off, nt, nsp, S, a, combo = g
                    if self.anchor is None:
                        jj = combo
                    else:  # in each dimension, the one node of this color within reach of the anchor
                        idx = []
                        for k, ck in enumerate(combo):
                            if ck == "end":
                                idx.append(np.full(nz.size, S[k] - 1))
                                continue
                            lo = self.anchor[nz, k] - self.reach[k]
                            jk = lo + (ck - lo) % self.m[k]
                            if self.periods[k]:
                                jk = jk % self.periods[k]
                            elif np.any((jk < 0) | (jk >= S[k])):  # beyond the grid: not this color's node
                                return None, np.inf
                            idx.append(jk)
                        jj = np.ravel_multi_index(tuple(idx), S)
                    c = off + self.rows_for[a][nz] * nsp + jj
                rows.append(nz)
                cols.append(c)
                vals.append(out[b, nz])
            T["jac: unpack (host)"] += time.perf_counter() - t
        t = time.perf_counter()
        m = self.kk.size
        J = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, self.n))
        Jv = J @ self._check_v
        scale = abs(J) @ np.ones(self.n)
        eps = np.finfo(check.dtype).eps
        bad = np.abs(Jv - check) > 1e3 * eps * (scale + np.abs(check)) + np.finfo(float).tiny
        err = float(np.linalg.norm(Jv - check) / max(np.linalg.norm(check), 1e-300)) if np.any(bad) else 0.0
        T["jac: sparse build (host)"] += time.perf_counter() - t
        return J, err


def levenberg_marquardt(network, x0, data=None, max_iter=100, tol=1e-10, report=None, verbose=False, batch=64,
                        time_limit=None, space_coloring=True, profile=False, jac=None, lin=None, mu0=1e-3,
                        linear="direct", time_block=4, cg_rtol=1e-6, coarsen=4):
    """Minimize sum(r**2). Stops when the relative decrease of the loss and the relative step are both below tol, or
    after max_iter Jacobians. report(x) -> dict is recorded with wall time after each accepted step.
    profile: time each part of the iteration (setup, residuals, Jacobian pieces, normal equations, linear solves,
    report) and print the split at the end; it is also returned in the last history entry under 'timing'.
    linear: 'direct' (sparse Cholesky of J^T J + mu D, PARDISO) or 'cg' (BlockCG: conjugate gradients with a
    block-Jacobi preconditioner over `time_block` time rows and a coarse-grid correction coarsened by `coarsen` in
    space; no factorization of the full system, for large grids).
    jac, lin, mu0: a SparseJacobian, an SPDSolver and a starting damping to reuse from an earlier call (see Session);
    by default new ones are made. The last history entry holds the final damping under 'mu'.
    Returns (x, history). The last history entry holds 'status': 'converged' (the tolerance was met), 'max_iter',
    'time_limit' or 'no_decrease' (30 damping increases found no step that lowers the loss)."""
    t_setup = time.perf_counter()
    own_jac, own_lin = jac is None, lin is None
    jac = SparseJacobian(network, data, batch, space_coloring) if own_jac else jac
    T = jac.timing
    for k in T:
        T[k] = 0.0
    T.update({"setup (coloring, first residual + compile)": 0.0, "residuals": 0.0, "normal equations (J^T J, host)": 0.0,
              "linear solves (host)": 0.0, "report": 0.0})
    n_solves, n_res = 0, 0
    lin = SPDSolver() if own_lin else lin
    cg = BlockCG(jac, time_block=time_block, rtol=cg_rtol, coarsen=coarsen) if linear == "cg" else None
    J = None
    t0 = time.time()
    x = np.asarray(x0, dtype=float)
    r = np.asarray(jac.f(x))
    T["setup (coloring, first residual + compile)"] += time.perf_counter() - t_setup
    cost = float(r @ r)
    hist = [dict(iter=0, time=0.0, loss=cost, **(report(x) if report else {}))]
    mu, nu = mu0, 2.0
    status = "max_iter"
    for it in range(1, max_iter + 1):
        J = jac(x)
        tt = time.perf_counter()
        g = J.T @ r
        if cg is None:
            A = (J.T @ J).tocsr()
            d = A.diagonal()
            d = np.maximum(d, 1e-12 * d.max())
        else:
            d = cg.prepare(J)  # diagonal time blocks of J^T J only
        T["normal equations (J^T J, host)"] += time.perf_counter() - tt
        accepted = False
        for _ in range(30):
            tt = time.perf_counter()
            dx = lin.solve(A + sps.diags(mu * d), -g) if cg is None else cg.solve(-g, mu)
            T["linear solves (host)"] += time.perf_counter() - tt
            n_solves += 1
            tt = time.perf_counter()
            r_new = np.asarray(jac.f(x + dx))
            T["residuals"] += time.perf_counter() - tt
            n_res += 1
            cost_new = float(r_new @ r_new)
            Jdx = J @ dx
            pred = -(2 * g @ dx + Jdx @ Jdx)
            rho = (cost - cost_new) / pred if pred > 0 else -1.0
            if rho > 0 and np.isfinite(cost_new):
                accepted = True
                break
            mu, nu = mu * nu, nu * 2
        if not accepted:  # no step lowers the loss: at a minimum to rounding, or a bad model or start
            status = "no_decrease"
            break
        rel_decrease = (cost - cost_new) / max(cost, 1e-300)
        rel_step = np.linalg.norm(dx) / (np.linalg.norm(x) + 1e-300)
        x, r, cost = x + dx, r_new, cost_new
        mu, nu = mu * max(1 / 3, 1 - (2 * rho - 1) ** 3), 2.0
        tt = time.perf_counter()
        rep_vals = report(x) if report else {}
        T["report"] += time.perf_counter() - tt
        hist.append(dict(iter=it, time=time.time() - t0, loss=cost, mu=mu, **rep_vals))
        if verbose:
            print(f"    LM {it}: loss {cost:.6e}, mu {mu:.1e}, step {rel_step:.1e}, {hist[-1]['time']:.1f} s",
                  flush=True)
        if rel_decrease < tol and rel_step < np.sqrt(tol):
            status = "converged"
            break
        if time_limit and hist[-1]["time"] > time_limit:
            status = "time_limit"
            break
    if own_lin:
        lin.close()
    if cg is not None:
        cg.close()
    hist[-1]["mu"] = mu
    hist[-1]["status"] = status
    if cg is not None and cg.failures:
        hist[-1]["cg_failures"] = cg.failures
        warnings.warn(f"conjugate gradients missed the tolerance in {cg.failures} of {len(cg.iterations)} solves",
                      stacklevel=2)
    if status != "converged" and verbose:
        print(f"    LM stopped: {status}", flush=True)
    total = time.time() - t0 + T["setup (coloring, first residual + compile)"]
    timing = dict(T, total=total, iterations=hist[-1]["iter"], linear_solves=n_solves, residual_evals=n_res,
                  pardiso_analyses=lin.analyses, cg_iterations=list(cg.iterations) if cg else None,
                  unknowns=int(jac.n), jacobian_nnz=int(J.nnz) if J is not None else 0)
    hist[-1]["timing"] = timing
    if profile:
        known = sum(v for k, v in T.items())
        solver = (f"CG iterations per solve {cg.iterations}" if cg else f"{lin.analyses} analyses")
        print(f"    profile: {timing['iterations']} iterations, {n_solves} linear solves ({solver}), "
              f"{jac.n} unknowns, "
              f"J nnz {timing['jacobian_nnz']}, total {total:.2f} s", flush=True)
        for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
            print(f"      {k:44s} {v:7.2f} s  {100 * v / total:5.1f}%", flush=True)
        print(f"      {'other (python loop, step logic)':44s} {total - known:7.2f} s  "
              f"{100 * (total - known) / total:5.1f}%", flush=True)
    return x, hist


def _checked(M, Y, B, what):
    """Relative residual of the solve M Y = B, with a warning when it is not small. M = J^T J is singular when some
    combination of unknowns is fixed by neither data, physics nor priors (for example no initial condition and no
    initial-state prior); a direct solver may then return a large, wrong answer without an error, so the answer is
    checked instead of trusted."""
    res = float(np.linalg.norm(M @ Y - B) / max(np.linalg.norm(B), 1e-300))
    if not np.isfinite(res) or res > 1e-6:
        warnings.warn(f"{what}: J^T J is singular or nearly so (solve residual {res:.1e}); some unknowns are not "
                      "determined by the data, physics or priors, and these results are not reliable", stacklevel=3)
    return res


def _spd_solve_many(M, B):
    """Solve M Y = B for several right-hand sides (columns of B), factoring M once."""
    M, B = M.astype(np.float64), np.asarray(B, dtype=np.float64)
    try:
        import pypardiso
    except ImportError:
        lu = spla.splu(M.tocsc(), permc_spec="COLAMD")
        return lu.solve(np.asarray(B))
    empty = np.flatnonzero(np.diff(M.tocsr().indptr) == 0)
    if empty.size:
        raise ValueError(f"J^T J is singular: unknowns {empty[:10].tolist()}{'...' if empty.size > 10 else ''} enter no "
                         "residual (a parameter that appears in no equation, or a node no term touches)")
    solver = pypardiso.PyPardisoSolver(mtype=2)
    Y = solver.solve(sps.triu(M, format="csr"), np.asfortranarray(B))
    solver.free_memory(everything=True)
    return Y


def diagnostics(network, x, data=None, probes=30, seed=0, batch=64):
    """Uncertainty and goodness of fit at a fitted x, from the Gauss-Newton approximation.

    The loss sum(r**2) is twice a negative log-likelihood when every data sigma is the true noise level (and the
    physics, boundary, initial and prior terms are read as Gaussian priors), so J^T J approximates the Fisher
    information and its inverse the covariance of the unknowns. Returned:

    params, std, cov   the physical parameters, their standard deviations and covariance (delta method through the
                       parameter transforms), with the uncertainty of every state accounted for
    chi2, n_data       the data misfit sum(((model - data) / sigma)**2) and the number of data
    dof                effective number of data-fitted unknowns, trace of the data block of the hat matrix
                       J (J^T J)^-1 J^T (Hutchinson estimate with `probes` random vectors)
    chi2_ratio         chi2 / (n_data - dof): about 1 for a consistent fit. Well below 1: the states are fitting
                       noise (physics weight too weak for this sigma). Well above 1: model or discretization
                       error, or sigma too small.
    solve_residual     relative residual of the linear solve; a warning is given above 1e-6 (J^T J singular: some
                       unknowns undetermined, the error bars meaningless)
    """
    x = np.asarray(x, dtype=float)
    jac = SparseJacobian(network, data, batch)
    J = jac(x)
    r, blocks = network.residuals(jnp.asarray(x), data, blocks=True)
    r = np.asarray(r)
    is_data = np.concatenate([np.full(n, lab == "data") for lab, n in blocks])
    n_p = jac.n_p
    A = (J.T @ J).tocsr()
    rng = np.random.default_rng(seed)
    Jd = J[is_data]
    Z = rng.choice([-1.0, 1.0], size=(Jd.shape[0], probes))
    JdZ = np.asarray(Jd.T @ Z)
    E = np.zeros((A.shape[0], n_p))
    E[np.arange(n_p), np.arange(n_p)] = 1.0
    RHS = np.hstack([E, JdZ])
    Y = _spd_solve_many(A, RHS)
    solve_residual = _checked(A, Y, RHS, "diagnostics")
    cov_z = Y[:n_p, :n_p]
    cov_z = 0.5 * (cov_z + cov_z.T)
    dof = float(np.mean(np.sum(JdZ * Y[:, n_p:], axis=0)))

    names = list(network._flat_to_vec(jnp.asarray(x))[1].keys())

    def physical(zp):
        xx = jnp.concatenate([zp, jnp.asarray(x[n_p:])])
        th = network._flat_to_vec(xx)[1]
        return jnp.stack([jnp.asarray(th[k], dtype=float) for k in names])

    zp = jnp.asarray(x[:n_p])
    G = np.asarray(jax.jacfwd(physical)(zp))
    cov = G @ cov_z @ G.T
    chi2 = float(np.sum(r[is_data] ** 2)) / float(network.d_weight)
    n_data = int(is_data.sum())
    return {"params": dict(zip(names, np.asarray(physical(zp)).tolist())),
            "std": dict(zip(names, np.sqrt(np.diag(cov)).tolist())), "cov": cov.tolist(), "names": names,
            "chi2": chi2, "n_data": n_data, "dof": dof, "chi2_ratio": chi2 / max(n_data - dof, 1e-12),
            "solve_residual": solve_residual}


# ---------------------------------------------------------------------------------------------- sessions
class Session:
    """Repeated Gauss-Newton fits on one mesh, sharing everything that does not change between them: the compiled
    residual and JVP functions (the roughness prior strengths are arguments, not constants), the Jacobian coloring,
    PARDISO's analysis of the sparsity pattern, and the damping and solution of the last fit (warm starts).
    Use it for hyperparameter searches; build a new one when the mesh changes."""

    def __init__(self, network, data=None, batch=64):
        self.net, self.data = network, data
        self.jac = SparseJacobian(network, data, batch)
        self.lin = SPDSolver()
        self.mu = 1e-3
        self.hyper = {"roughness": {s: float(v) for s, v in network.roughness.items()},
                      "broughness": {s: float(v) for s, v in network.boundary_roughness.items()},
                      "p_weight": float(network.p_weight)}
        self.jac.hyper = self._copy()
        self._rank = {}

    def _copy(self):
        return {"roughness": dict(self.hyper["roughness"]), "broughness": dict(self.hyper["broughness"]),
                "p_weight": self.hyper["p_weight"]}

    def fit(self, x0, roughness=None, p_weight=None, max_iter=50, tol=1e-10, report=None, profile=False,
            boundary_roughness=None):
        if roughness:
            self.hyper["roughness"].update({s: float(v) for s, v in roughness.items()})
        if boundary_roughness:
            self.hyper["broughness"].update({s: float(v) for s, v in boundary_roughness.items()})
        if p_weight is not None:
            self.hyper["p_weight"] = float(p_weight)
        self.jac.hyper = self._copy()
        self.net.p_weight = self.hyper["p_weight"]  # keep the network consistent with the session
        for s_, v in self.hyper["roughness"].items():
            self.net.roughness[s_] = v
        for s_, v in self.hyper["broughness"].items():
            self.net.boundary_roughness[s_] = v
        x, h = levenberg_marquardt(self.net, x0, self.data, max_iter=max_iter, tol=tol, report=report,
                                   profile=profile, jac=self.jac, lin=self.lin, mu0=self.mu)
        self.mu = float(np.clip(h[-1]["mu"], 1e-10, 1e3))
        return x, h

    def close(self):
        self.lin.close()

    # ------------------------------------------------------------------ pieces of the evidence
    def row_groups(self, x):
        """{group: row indices} for the initial-state prior of each state ('prior:<state>'), its boundary prior
        ('bprior:<state>') and all physics defects ('physics'), and the residual vector at x."""
        h = self.jac._hyper()
        r, blocks = self.net.residuals(jnp.asarray(x), self.data, blocks=True, roughness=h["roughness"],
                                       p_weight=h["p_weight"], boundary_roughness=h["broughness"])
        prior_blocks, bprior_blocks, physics, off = [], [], [], 0
        for lab, n in blocks:
            if lab == "prior":
                prior_blocks.append(np.arange(off, off + n))
            elif lab == "bprior":
                bprior_blocks.append(np.arange(off, off + n))
            elif lab == "physics":
                physics.append(np.arange(off, off + n))
            off += n
        groups, k = {}, 0
        for s in self.net.roughness:
            n_dims = len(self.net.states[s].axes_map) - 1
            groups[f"prior:{s}"] = np.concatenate(prior_blocks[k:k + n_dims])
            k += n_dims
        k = 0
        for s in self.net.boundary_roughness:
            n_sides = len(self.net._free_sides(s))
            if n_sides:
                groups[f"bprior:{s}"] = np.concatenate(bprior_blocks[k:k + n_sides])
            k += n_sides
        if physics:
            groups["physics"] = np.concatenate(physics)
        return groups, np.asarray(r)

    def hat_traces(self, x, groups, probes=30, seed=0, exact=False):
        """{group: tr(J_R (J^T J)^-1 J_R^T)} for each set of residual rows R (how much of those residuals the fit
        absorbs), from one factorization: Hutchinson estimates with `probes` random sign vectors per group, or exact
        (dense; small problems only). Also returns J."""
        J = self.jac(np.asarray(x))
        A = (J.T @ J).tocsr()
        rng = np.random.default_rng(seed)
        cols, B_parts = {}, []
        for name, rows in groups.items():
            JR = J[rows]
            B = JR.T.toarray() if exact else np.asarray(JR.T @ rng.choice([-1.0, 1.0], size=(len(rows), probes)))
            cols[name] = (sum(b.shape[1] for b in B_parts), B.shape[1])
            B_parts.append(B)
        B = np.hstack(B_parts)
        Y = self.lin.solve(A, B)
        _checked(A, Y, B, "hat_traces")
        out = {}
        for name, (c0, nc) in cols.items():
            v = np.sum(B[:, c0:c0 + nc] * Y[:, c0:c0 + nc], axis=0)
            out[name] = float(np.sum(v) if exact else np.mean(v))
        return out, J

    def hat_trace(self, x, rows, probes=30, seed=0, exact=False):
        return self.hat_traces(x, {"r": rows}, probes, seed, exact)[0]["r"]

    def prior_rank(self, x, state):
        """Rank of the initial-state roughness operator of a state: what it leaves free is its null space. In one
        spatial dimension it is computed densely; in several, the operator stacks one second difference per dimension,
        so its null space is the product of the 1-D null spaces and rank = N - prod_k nullity_k, from 1-D operators
        only. Computed once per state."""
        if state in self._rank:
            return self._rank[state]
        X, theta = self.net._flat_to_vec(jnp.asarray(x))
        theta = self.net._theta_full(theta)
        st = self.net.states[state]
        dims = list(st.axes_map)[1:]
        S = tuple(st.grid_shape[1:])
        t0 = self.net.t_nodes[:1]
        ops = Ops(self.net, t0, theta, self.net.inputs.at(t0))
        nullities = []
        for k, dim in enumerate(dims):
            def line_op(v, k=k, dim=dim):
                shape = [1] * len(S)
                shape[k] = S[k]
                field = jnp.broadcast_to(jnp.reshape(v, shape), S)[None]  # varies along dim k only
                d2 = ops.d(field, dim + dim, like=state)[0]
                return d2[tuple(slice(None) if i == k else 0 for i in range(len(S)))]  # one line along dim k

            D = np.asarray(jax.jacfwd(line_op)(jnp.zeros(S[k])))
            nullities.append(S[k] - int(np.linalg.matrix_rank(D)))
        rank = int(np.prod(S)) - int(np.prod(nullities)) if len(S) > 1 else S[0] - nullities[0]
        self._rank[state] = rank
        return rank

    # ------------------------------------------------------------------ evidence-based hyperparameters
    def tune(self, x, roughness=True, physics=False, iterations=10, probes=30, tol=0.02, refit_iter=30,
             report=None, verbose=True, exact=False, max_factor=4.0):
        """Choose hyperparameters by maximizing the Laplace evidence (type-II maximum likelihood), with warm-started
        refits on this mesh. Each is the precision of a Gaussian term, and the evidence is stationary when
        precision = (n - gamma) / energy (MacKay's fixed point):

        roughness  the smoothness priors on unobserved inputs, residuals rho / sigma:
                   sigma^2 = |rho|^2 / (rank - gamma_R), with gamma_R = tr(J_R (J^T J)^-1 J_R^T) the prior directions
                   the data and physics do not determine; for the initial state (rank of its curvature operator) and
                   for Unknown boundary values (first differences in time: rank (n_t - 1) per free end)
        physics    p_weight, the precision of the collocation defects c (the model-error level the grid allows):
                   p_weight = (n_c - gamma_c) / |c|^2, n_c the number of defects (Dirichlet-masked ones excluded).
                   Often undetermined: when the states can absorb every defect (gamma_c ~ n_c) the update is 0 / 0,
                   and the evidence is flat in p_weight once the physics holds well within the noise (exact physics
                   is then as good as any finite weight). In that case p_weight is left unchanged, with a warning.

        Both are updated together from one factorization per step, then the fit is redone. Only traces are needed
        (Hutchinson, or exact for small problems), no log-determinants. The same random probes are used at every
        step, so the update is a deterministic map and its convergence can be detected. A prior whose directions are
        already all fixed by the prior itself (gamma > 0.99 rank: the data say nothing more about them, e.g. constant
        boundary values) is left as it is from then on, since tightening it further changes nothing. Each step changes
        a hyperparameter by at most max_factor. Start from a converged fit: from a poor one (e.g. physics parameters far off) the updates can run
        away. Returns (x, history: per step the old and new values, the gammas, and the refit)."""
        if physics and self.net.defect_shift:
            raise ValueError("physics=True with augmented-Lagrangian multipliers set (update_multipliers): the physics "
                             "term is then not a Gaussian on the defects, so it has no evidence to maximize; call "
                             "network.reset_multipliers() first, or tune the priors only")
        hist = []
        t0 = time.time()
        frozen = set()
        for it in range(iterations):
            groups, r = self.row_groups(x)
            groups = {k: v for k, v in groups.items() if k not in frozen}
            if not physics:
                groups.pop("physics", None)
            if not roughness:
                groups = {k: v for k, v in groups.items() if not k.startswith(("prior:", "bprior:"))}
            if not groups:
                break
            gam, J = self.hat_traces(x, groups, probes=probes, seed=0, exact=exact)
            info, new_r, new_b, new_p = {}, {}, {}, None
            for name, idx in groups.items():
                if name.startswith("bprior:"):
                    s = name[7:]
                    sigma = self.hyper["broughness"][s]
                    rho2 = float(np.sum((r[idx] * sigma) ** 2))
                    rank = len(idx)  # first differences in time: full row rank
                    if gam[name] > 0.99 * rank:
                        frozen.add(name)
                        new_b[s] = sigma
                    else:
                        free = rank - gam[name]
                        new_b[s] = float(np.clip(np.sqrt(rho2 / free), sigma / max_factor, sigma * max_factor))
                    info[f"boundary {s}"] = dict(sigma=sigma, sigma_new=new_b[s], gamma=gam[name], rank=rank,
                                                 rate2=rho2)
                elif name.startswith("prior:"):
                    s = name[6:]
                    sigma = self.hyper["roughness"][s]
                    rho2 = float(np.sum((r[idx] * sigma) ** 2))
                    rank = self.prior_rank(x, s)
                    if gam[name] > 0.99 * rank:
                        frozen.add(name)
                        new_r[s] = sigma
                    else:
                        free = rank - gam[name]
                        new_r[s] = float(np.clip(np.sqrt(rho2 / free), sigma / max_factor, sigma * max_factor))
                    info[s] = dict(sigma=sigma, sigma_new=new_r[s], gamma=gam[name], rank=rank, curvature2=rho2)
                else:
                    pw = self.hyper["p_weight"]
                    c2 = float(np.sum(r[idx] ** 2)) / pw
                    n_c = int(np.count_nonzero(J[idx].getnnz(axis=1)))
                    if gam[name] > 0.99 * n_c:
                        import warnings
                        warnings.warn(f"physics weight undetermined by the evidence (gamma {gam[name]:.1f} of "
                                      f"{n_c}: the fit absorbs every defect); keeping p_weight {pw:g}")
                        new_p = pw
                    else:
                        free = n_c - gam[name]
                        new_p = float(np.clip(free / max(c2, 1e-300), pw / max_factor, pw * max_factor))
                    info["physics"] = dict(p_weight=pw, p_weight_new=new_p, gamma=gam[name], n=n_c, defects2=c2)
            olds = ([self.hyper["roughness"][s] for s in new_r] + [self.hyper["broughness"][s] for s in new_b]
                    + ([self.hyper["p_weight"]] if new_p else []))
            news = list(new_r.values()) + list(new_b.values()) + ([new_p] if new_p else [])
            change = max([abs(np.log(n / o)) for n, o in zip(news, olds)] or [0.0])
            x, h = self.fit(x, roughness=new_r or None, p_weight=new_p, max_iter=refit_iter, report=report,
                            boundary_roughness=new_b or None)
            rec = {k: v for k, v in h[-1].items() if k not in ("timing", "iter", "time")}
            rec.update(iter=it + 1, time=time.time() - t0, refit_iterations=h[-1]["iter"], change=change,
                       states={k: v for k, v in info.items() if k != "physics" and not k.startswith("boundary ")},
                       boundaries={k[9:]: v for k, v in info.items() if k.startswith("boundary ")},
                       physics=info.get("physics"))
            hist.append(rec)
            if verbose:
                parts = []
                for k, d in info.items():
                    if k == "physics":
                        parts.append(f"p_weight {d['p_weight']:.3g} -> {d['p_weight_new']:.3g} "
                                     f"(gamma {d['gamma']:.0f} of {d['n']})")
                    else:
                        parts.append(f"{k if k.startswith('boundary') else k + ' initial'} sigma {d['sigma']:.4g} -> "
                                     f"{d['sigma_new']:.4g} (gamma {d['gamma']:.1f} of rank {d['rank']})")
                print(f"    evidence step {it + 1}: " + "; ".join(parts)
                      + f"; refit {h[-1]['iter']} it, {rec['time']:.1f} s", flush=True)
            if change < tol:
                break
        if verbose and frozen:
            print(f"    held (prior already fixes every direction): {', '.join(sorted(frozen))}", flush=True)
        return x, hist

    def tune_roughness(self, x, **kw):
        """tune() for the roughness priors only."""
        return self.tune(x, roughness=True, physics=False, **kw)
