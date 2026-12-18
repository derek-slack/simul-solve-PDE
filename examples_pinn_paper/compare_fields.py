"""Where does each method's field error come from? Splits the squared error against the reference solution by
region of the (t, x) plane, for the fields saved by burgers_inverse.py (results/field_<method>_noise<n>_seed<s>.npy).

    python compare_fields.py --noise 0.01 --seed 1
"""

import argparse
import os

import numpy as np

import burgers_inverse as B

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    D = B.load_data(a.noise, a.seed)
    t, x, U = D["t"], D["x"], D["U"]
    T, X = np.meshgrid(t, x, indexing="ij")
    regions = {
        "first time row (t = 0)": T == t[0],
        "early times (0 < t < 0.1)": (T > t[0]) & (T < 0.1),
        "shock zone (|x| < 0.05, t >= 0.1)": (np.abs(X) < 0.05) & (T >= 0.1),
        "near the ends (|x| > 0.9, t >= 0.1)": (np.abs(X) > 0.9) & (T >= 0.1),
        "smooth interior (rest)": None,
    }
    used = np.zeros_like(T, dtype=bool)
    for k, m in regions.items():
        if m is not None:
            used |= m
    regions["smooth interior (rest)"] = ~used
    norm2 = np.sum(U ** 2)
    fields = {}
    for m in ("colloc", "pinn"):
        f = os.path.join(HERE, "results", f"field_{m}_noise{a.noise:g}_seed{a.seed}.npy")
        if os.path.exists(f):
            fields[m] = np.load(f)
    if not fields:
        raise SystemExit("no saved fields: run burgers_inverse.py for this noise and seed first")
    print(f"noise {a.noise:.0%}, seed {a.seed}; each entry: that region's share of the relative L2 error^2 "
          f"(so the column sums to the total)")
    print(f"{'region':40s} {'cells':>6s} " + " ".join(f"{m:>12s}" for m in fields))
    for k, m in regions.items():
        row = [np.sum((F - U)[m] ** 2) / norm2 for F in fields.values()]
        print(f"{k:40s} {int(m.sum()):6d} " + " ".join(f"{v:12.3e}" for v in row))
    tot = [np.sum((F - U) ** 2) / norm2 for F in fields.values()]
    print(f"{'total (relative L2 error^2)':40s} {T.size:6d} " + " ".join(f"{v:12.3e}" for v in tot))
    print(f"{'relative L2 error':40s} {'':6s} " + " ".join(f"{np.sqrt(v):12.3e}" for v in tot))
    print("\nroughness of the error along x (rms of its second difference / rms of the error; ~0 smooth, ~2 noise):")
    for m, F in fields.items():
        E = F - U
        print(f"  {m:8s} {np.sqrt(np.mean(np.diff(E, 2, axis=1) ** 2)) / np.sqrt(np.mean(E ** 2)):.2f}")


if __name__ == "__main__":
    main()
