"""Summarize results/*.json: a table of final errors and times, time-to-accuracy, and error-vs-time figures."""

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")


def load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, pattern)))]


def time_to(hist, key, target):
    for h in hist:
        if h[key] <= target:
            return h["time"]
    return np.nan


def burgers():
    rows = []
    for noise in (0.0, 0.01):
        for method in ("colloc", "pinn"):
            runs = load(f"burgers_{method}_noise{noise:g}_seed*.json")
            if not runs:
                continue
            fin = lambda k: np.array([r["history"][-1][k] for r in runs])
            rich = []
            for r in runs:  # Richardson extrapolation of lambda2 from the last two grids (second order in h)
                last = {}
                for h in r["history"]:
                    if isinstance(h.get("nx_factor"), (int, float)):  # uniform grids only
                        last[h["nx_factor"]] = h["lambda2"]
                f = sorted(last)
                rich.append(100 * abs(last[f[-1]] + (last[f[-1]] - last[f[-2]]) / 3 - 0.01 / np.pi) / (0.01 / np.pi)
                            if len(f) > 1 else np.nan)
            rows.append(dict(noise=noise, method=method, n=len(runs), e1=fin("e1"), e2=fin("e2"), e2r=np.array(rich),
                             time=fin("time"), u=np.array([r["u_rel_l2"] for r in runs]),
                             t1=np.array([time_to(r["history"], "e2", 1.0) for r in runs]),
                             t05=np.array([time_to(r["history"], "e2", 0.5) for r in runs])))
    return rows


def fmt(a, f="{:.3f}"):
    return " / ".join(f.format(v) for v in a)


def main():
    out = ["## Burgers inverse (per seed 0 / 1 / 2)", "",
           "| noise | method | lambda1 err % | lambda2 err % | field rel. L2 | wall time s | time to lambda2 < 1 % | "
           "time to lambda2 < 0.5 % | lambda2 err %, Richardson |", "|---|---|---|---|---|---|---|---|---|"]
    for r in burgers():
        out.append(f"| {r['noise']:.0%} | {r['method']} | {fmt(r['e1'])} | {fmt(r['e2'])} | {fmt(r['u'], '{:.1e}')} "
                   f"| {fmt(r['time'], '{:.0f}')} | {fmt(r['t1'], '{:.0f}')} | {fmt(r['t05'], '{:.0f}')} | {fmt(r['e2r'], '{:.4f}')} |")
    out += ["", "## Forward problems", "", "| problem | method | setting | wall time s | error |", "|---|---|---|---|---|"]
    for prob in ("schrodinger", "allen_cahn"):
        for r in load(f"{prob}_*.json"):
            a = r["args"]
            setting = (f"grid x{a['nx_factor']}" if r["method"] != "pinn" else f"budget {a['time_limit']:.0f} s")
            h = r["history"][-1]
            out.append(f"| {prob} | {r['method']} | {setting} | {h['time']:.1f} | {h['err']:.2e} |")
    text = "\n".join(out)
    open(os.path.join(R, "summary.md"), "w").write(text + "\n")
    print(text)
    figures()


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"colloc": "#1f6f8b", "pinn": "#c8553d", "mol": "#5a9e4b"}
    names = {"colloc": "collocation + Gauss-Newton", "pinn": "PINN (JAX, L-BFGS)", "mol": "method of lines"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, noise in zip(axes, (0.0, 0.01)):
        for method in ("colloc", "pinn"):
            for i, r in enumerate(load(f"burgers_{method}_noise{noise:g}_seed*.json")):
                h = r["history"][1:]
                ax.loglog([x["time"] for x in h], [max(x["e2"], 1e-4) for x in h], color=colors[method],
                          alpha=0.85, lw=1.5, label=names[method] if i == 0 else None)
        ax.set_title(f"Burgers inverse, {noise:.0%} noise")
        ax.set_xlabel("wall time (s), same 2-core CPU")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("lambda2 error (%)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(R, "burgers_time_to_accuracy.png"), dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, prob, paper in zip(axes, ("schrodinger", "allen_cahn"), (1.97e-3, 6.99e-3)):
        for r in load(f"{prob}_*.json"):
            h = r["history"]
            if r["method"] == "colloc" and r["args"].get("windows", 1) > 1:  # partial windows: final only
                ax.scatter([h[-1]["time"]], [h[-1]["err"]], color=colors["colloc"], marker="s", zorder=3,
                           label=names["colloc"] + f" ({r['args']['windows']} time windows)")
            elif r["method"] == "mol":
                ax.scatter([h[-1]["time"]], [h[-1]["err"]], color=colors["mol"], zorder=3,
                           label=names["mol"] if r["args"]["nx_factor"] == 1 else None)
                ax.annotate(f"x{r['args']['nx_factor']}", (h[-1]["time"], h[-1]["err"]), fontsize=8,
                            xytext=(4, 2), textcoords="offset points")
            else:
                h = h[1:]
                ax.loglog([x["time"] for x in h], [x["err"] for x in h], color=colors[r["method"]],
                          label=names[r["method"]])
        ax.axhline(paper, color="gray", ls="--", lw=1, label="paper's PINN result")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title({"schrodinger": "Schrödinger (forward)", "allen_cahn": "Allen-Cahn (forward)"}[prob])
        ax.set_xlabel("wall time (s)")
        ax.set_ylabel("relative L2 error")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(R, "forward_time_to_accuracy.png"), dpi=150)


if __name__ == "__main__":
    main()
