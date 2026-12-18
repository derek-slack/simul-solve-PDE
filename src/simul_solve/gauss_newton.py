"""Levenberg-Marquardt (damped Gauss-Newton) for the collocation least-squares problem, with a sparse Jacobian.

The loss is sum(r**2) for the residual vector of Network.residuals. Every residual depends on the parameters and on
the states at two adjacent time rows (kk, kk + 1). Two state columns at the same spatial node whose time rows differ
by an even number therefore never meet in one residual, so the Jacobian is recovered exactly from one JVP per
(state, row parity, spatial node) and one per parameter: 2 * n_spatial + n_parameters JVPs however many time nodes
there are. On a 1-D grid without observations every residual also stays within SPACE_RADIUS nodes of an anchor
node, so columns are colored in space too (spatial index mod m, m >= 2 * SPACE_RADIUS + 1): then about
2 * m * n_states + n_parameters JVPs suffice, whatever the grid size. On a periodic grid of N = n - 1 distinct points
distances are taken around the circle, m divides N, and the duplicate end node gets a group of its own. The damped normal equations are solved with a sparse direct solver: PARDISO (pip install pypardiso; nested-
dissection ordering, fast on these grid-structured matrices) when installed, else SuperLU, whose minimum-degree
orderings fill in badly here and limit it to small grids.

This uses the structure L-BFGS ignores: on a collocation problem the curvature is set by the stiffness of the
discretized PDE, and L-BFGS needs thousands of iterations where Gauss-Newton needs tens.
"""

import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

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


SPACE_RADIUS = 4  # Hermite-Simpson with second derivatives reaches 2 nodes (3 at an extrapolated end)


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
        M, b = M.astype(np.float64), np.asarray(b, dtype=np.float64)
        if self.solver is None:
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
        return s._call_pardiso(U, np.ascontiguousarray(b))

    def close(self):
        if self.solver is not None:
            self.solver.free_memory(everything=True)


class SparseJacobian:
    def __init__(self, network, data=None, batch=64, space_coloring=True):
        self.net, self.data, self.batch = network, data, batch
        self.kk = network.residual_intervals(data)
        anchors = network.residual_space_anchors(data) if space_coloring else None
        self.anchor, self.period = anchors if anchors is not None else (None, None)
        self.m = 2 * SPACE_RADIUS + 1
        if self.period is not None:
            divisors = [m for m in range(self.m, self.period // 2 + 1) if self.period % m == 0]
            if divisors:
                self.m = divisors[0]
            else:
                self.anchor = self.period = None
        self.n_p = len(network.parameters)
        self.blocks, off = [], self.n_p
        for s, st in network.states.items():
            nt, nsp = st.grid_shape[0], int(np.prod(st.grid_shape[1:]))
            self.blocks.append((s, off, nt, nsp))
            off += st.n_points
        self.n = off
        self.rows_for = {a: np.where(self.kk % 2 == a, self.kk, self.kk + 1) for a in (0, 1)}
        f = lambda x: network.residuals(x, data)
        self.timing = {k: 0.0 for k in ("jac: tangents (host)", "jac: JVPs (device)", "jac: unpack (host)",
                                         "jac: sparse build (host)")}
        self.f = jax.jit(f)
        self.jvps = jax.jit(jax.vmap(lambda x, v: jax.jvp(f, (x,), (v,))[1], in_axes=(None, 0)))

    def _group_tangents(self, groups):
        V = np.zeros((len(groups), self.n))
        for b, g in enumerate(groups):
            if g[0] == "p":
                V[b, g[1]] = 1.0
            else:
                _, off, nt, nsp, a, j = g
                if self.anchor is None or j == "end":
                    cols = np.array([nsp - 1 if j == "end" else j])
                else:
                    cols = np.arange(j, self.period if self.period else nsp, self.m)
                V[b, (off + np.arange(a, nt, 2)[:, None] * nsp + cols[None, :]).ravel()] = 1.0
        return V

    def __call__(self, x):
        groups = [("p", i) for i in range(self.n_p)]
        for s, off, nt, nsp in self.blocks:
            colors = list(range(self.m)) + (["end"] if self.period else []) if self.anchor is not None else range(nsp)
            groups += [("s", off, nt, nsp, a, j) for a in (0, 1) for j in colors]
        rows, cols, vals = [], [], []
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
                nz = np.nonzero(out[b])[0]
                if g[0] == "p":
                    c = np.full(nz.size, g[1])
                else:
                    _, off, nt, nsp, a, j = g
                    if j == "end":
                        jj = nsp - 1
                    elif self.anchor is not None:  # the one node of this color within reach of the anchor
                        lo = self.anchor[nz] - SPACE_RADIUS
                        jj = lo + (j - lo) % self.m
                        if self.period:
                            jj = jj % self.period
                        elif np.any((jj < 0) | (jj >= nsp)):
                            raise RuntimeError("residual depends on a node outside the grid: coloring failed")
                    else:
                        jj = j
                    c = off + self.rows_for[a][nz] * nsp + jj
                rows.append(nz)
                cols.append(c)
                vals.append(out[b, nz])
            T["jac: unpack (host)"] += time.perf_counter() - t
        t = time.perf_counter()
        m = self.kk.size
        J = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, self.n))
        T["jac: sparse build (host)"] += time.perf_counter() - t
        return J


def levenberg_marquardt(network, x0, data=None, max_iter=100, tol=1e-10, report=None, verbose=False, batch=64,
                        time_limit=None, space_coloring=True, profile=False):
    """Minimize sum(r**2). Stops when the relative decrease of the loss and the relative step are both below tol, or
    after max_iter Jacobians. report(x) -> dict is recorded with wall time after each accepted step.
    profile: time each part of the iteration (setup, residuals, Jacobian pieces, normal equations, linear solves,
    report) and print the split at the end; it is also returned in the last history entry under 'timing'.
    Returns (x, history)."""
    t_setup = time.perf_counter()
    jac = SparseJacobian(network, data, batch, space_coloring)
    T = jac.timing
    T.update({"setup (coloring, first residual + compile)": 0.0, "residuals": 0.0, "normal equations (J^T J, host)": 0.0,
              "linear solves (PARDISO, host)": 0.0, "report": 0.0})
    n_solves, n_res = 0, 0
    lin = SPDSolver()
    t0 = time.time()
    x = np.asarray(x0, dtype=float)
    r = np.asarray(jac.f(x))
    T["setup (coloring, first residual + compile)"] += time.perf_counter() - t_setup
    cost = float(r @ r)
    hist = [dict(iter=0, time=0.0, loss=cost, **(report(x) if report else {}))]
    mu, nu = 1e-3, 2.0
    for it in range(1, max_iter + 1):
        J = jac(x)
        tt = time.perf_counter()
        g = J.T @ r
        A = (J.T @ J).tocsr()
        d = A.diagonal()
        d = np.maximum(d, 1e-12 * d.max())
        T["normal equations (J^T J, host)"] += time.perf_counter() - tt
        accepted = False
        for _ in range(30):
            tt = time.perf_counter()
            dx = lin.solve(A + sps.diags(mu * d), -g)
            T["linear solves (PARDISO, host)"] += time.perf_counter() - tt
            n_solves += 1
            tt = time.perf_counter()
            r_new = np.asarray(jac.f(x + dx))
            T["residuals"] += time.perf_counter() - tt
            n_res += 1
            cost_new = float(r_new @ r_new)
            pred = -(2 * g @ dx + dx @ (A @ dx))
            rho = (cost - cost_new) / pred if pred > 0 else -1.0
            if rho > 0 and np.isfinite(cost_new):
                accepted = True
                break
            mu, nu = mu * nu, nu * 2
        if not accepted:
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
        if (rel_decrease < tol and rel_step < np.sqrt(tol)) or (time_limit and hist[-1]["time"] > time_limit):
            break
    lin.close()
    total = time.time() - t0 + T["setup (coloring, first residual + compile)"]
    timing = dict(T, total=total, iterations=hist[-1]["iter"], linear_solves=n_solves, residual_evals=n_res,
                  pardiso_analyses=lin.analyses,
                  unknowns=int(jac.n), jacobian_nnz=int(J.nnz) if hist[-1]["iter"] else 0)
    hist[-1]["timing"] = timing
    if profile:
        known = sum(v for k, v in T.items())
        print(f"    profile: {timing['iterations']} iterations, {n_solves} linear solves ({lin.analyses} analyses), "
              f"{jac.n} unknowns, "
              f"J nnz {timing['jacobian_nnz']}, total {total:.2f} s", flush=True)
        for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
            print(f"      {k:44s} {v:7.2f} s  {100 * v / total:5.1f}%", flush=True)
        print(f"      {'other (python loop, step logic)':44s} {total - known:7.2f} s  "
              f"{100 * (total - known) / total:5.1f}%", flush=True)
    return x, hist


def _spd_solve_many(M, B):
    """Solve M Y = B for several right-hand sides (columns of B), factoring M once."""
    M, B = M.astype(np.float64), np.asarray(B, dtype=np.float64)
    try:
        import pypardiso
    except ImportError:
        lu = spla.splu(M.tocsc(), permc_spec="COLAMD")
        return lu.solve(np.asarray(B))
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
    Y = _spd_solve_many(A, np.hstack([E, JdZ]))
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
            "chi2": chi2, "n_data": n_data, "dof": dof, "chi2_ratio": chi2 / max(n_data - dof, 1e-12)}
