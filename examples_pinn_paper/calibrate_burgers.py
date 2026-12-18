"""Are the Gauss-Newton error bars honest on the Burgers inverse problem?

For several noise draws (seeds), fit lambda1 and lambda2 by collocation + Gauss-Newton and compute the predicted
standard deviations and the misfit check (gauss_newton.diagnostics). Calibrated error bars mean the spread of the
estimates across seeds matches the mean predicted standard deviation. The spread is measured around the seeds' mean,
not the true value, because the grid's discretization bias is the same for every seed.

    python calibrate_burgers.py --seeds 10 --factors 4 --weights 1e6
"""

import argparse
import json
import os
import time

import jax

jax.config.update("jax_enable_x64", os.environ.get("X64", "1") == "1")
import numpy as np  # noqa: E402

import burgers_inverse as B  # noqa: E402
from simul_solve.gauss_newton import diagnostics  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def fit(seed, noise, factors, weights, rough_sigma):
    D = B.load_data(noise, seed)
    captured = {}
    orig = B.build_colloc

    def build(*a, **k):  # keep the last network built, to run the diagnostics on it
        net = orig(*a, **k)
        captured["net"] = net
        return net

    B.build_colloc = build
    try:
        import jax.numpy as jnp
        from simul_solve import gauss_newton
        lm = gauss_newton.levenberg_marquardt

        def lm_keep(net, x, **kw):
            xx, h = lm(net, x, **kw)
            captured["x"] = xx
            return xx, h

        B.levenberg_marquardt = lm_keep
        t0 = time.time()
        hist, u_err, _ = B.run_colloc(D, noise, factors, weights, 50, rough_sigma=rough_sigma)
        t_fit = time.time() - t0
    finally:
        B.build_colloc = orig
        B.levenberg_marquardt = lm
    t0 = time.time()
    d = diagnostics(captured["net"], captured["x"], probes=30, seed=seed)
    d.update(seed=seed, u_err=u_err, t_fit=t_fit, t_diag=time.time() - t0)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--factors", default="4")
    ap.add_argument("--weights", default="1e6")
    ap.add_argument("--rough-sigma", type=float, default=10.0)
    a = ap.parse_args()
    factors = [int(f) for f in a.factors.split(",")]
    weights = [float(w) for w in a.weights.split(",")]
    weights = weights * len(factors) if len(weights) == 1 else weights
    rows = []
    for s in range(a.seeds):
        d = fit(s, a.noise, factors, weights, a.rough_sigma)
        rows.append(d)
        p, sd = d["params"], d["std"]
        print(f"seed {s}: l1 {p['l1']:.6f} +- {sd['l1']:.6f}   l2 {p['l2']:.7f} +- {sd['l2']:.7f}   "
              f"chi2/(N-dof) {d['chi2_ratio']:.3f} (chi2 {d['chi2']:.0f}, N {d['n_data']}, dof {d['dof']:.0f})   "
              f"fit {d['t_fit']:.0f} s, diagnostics {d['t_diag']:.0f} s", flush=True)
    print("\nparameter   mean estimate   spread across seeds   mean predicted std   spread / predicted")
    for k, true in (("l1", B.L1), ("l2", B.L2)):
        est = np.array([r["params"][k] for r in rows])
        pred = np.array([r["std"][k] for r in rows])
        print(f"{k:9s}   {est.mean():.7f}       {est.std(ddof=1):.7f}             {pred.mean():.7f}"
              f"            {est.std(ddof=1) / pred.mean():.2f}    (true {true:.7f})")
    print(f"chi2/(N-dof): mean {np.mean([r['chi2_ratio'] for r in rows]):.3f}")
    tag = f"noise{a.noise:g}_f{a.factors.replace(',', '-')}_w{a.weights.replace(',', '-')}"
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"calibration_{tag}.json"), "w") as f:
        json.dump(dict(args=vars(a), runs=rows), f, indent=1)


if __name__ == "__main__":
    main()
