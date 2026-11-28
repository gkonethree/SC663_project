"""Run Part C1: Differential network estimation (Separate vs Fused Graphical Lasso)."""
import sys
from pathlib import Path
import argparse
import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ggm.generate import (
    er_graph,
    hub_graph,
    precision_diag_dominant,
    precision_projection,
)
from ggm.metrics import edges_from
from ggm.diff_net import make_differential_pair, run_differential_roc, sample_reps


def pareto_frontier(fpr, tpr, add_endpoints=True):
    """Return non-dominated upper-left Pareto points (min FPR, max TPR)."""
    xs = np.asarray(fpr, dtype=float).ravel()
    ys = np.asarray(tpr, dtype=float).ravel()

    # Sort by ascending FPR; break ties with highest TPR first.
    order = sorted(range(len(xs)), key=lambda idx: (xs[idx], -ys[idx]))
    pf_fpr, pf_tpr = [], []
    best_tpr = -1.0

    for idx in order:
        x, y = xs[idx], ys[idx]
        if y > best_tpr + 1e-12:
            pf_fpr.append(x)
            pf_tpr.append(y)
            best_tpr = y

    if add_endpoints:
        if not pf_fpr or pf_fpr[0] > 0.0:
            pf_fpr = [0.0] + pf_fpr
            pf_tpr = [0.0] + pf_tpr
        if pf_fpr[-1] < 1.0:
            pf_fpr = pf_fpr + [1.0]
            pf_tpr = pf_tpr + [1.0]

    return np.asarray(pf_fpr, dtype=float), np.asarray(pf_tpr, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=40)
    ap.add_argument("--n_rep", type=int, default=20)
    ap.add_argument("--n_del", type=int, default=5)
    ap.add_argument("--n_add", type=int, default=5)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="3 reps for fast verification")
    args = ap.parse_args()

    n_rep = 3 if args.quick else args.n_rep
    os.makedirs(args.out, exist_ok=True)
    np.random.seed(2026)

    p = args.p
    Ns = [200]
    ratios = np.geomspace(1.1, 0.01, 20)

    # Build Q1 from Part A models and perturb deleted + added edges to get Q2
    configs = {
        "ER|diag-dom": precision_diag_dominant(er_graph(p, 0.2)),
        "Hub|diag-dom": precision_diag_dominant(hub_graph(p, 4)),
        "ER|projection": precision_projection(er_graph(p, 0.2)),
        "Hub|projection": precision_projection(hub_graph(p, 4)),
    }

    results = {
        "p": p,
        "Ns": Ns,
        "n_rep": n_rep,
        "n_del": args.n_del,
        "n_add": args.n_add,
        "ratios": ratios.tolist(),
        "panels": {},
    }

    t0 = time.time()
    for key, Q1_base in configs.items():
        Q1, Q2 = make_differential_pair(Q1_base, n_del=args.n_del, n_add=args.n_add)

        delta_edges = edges_from(Q2 - Q1, tol=1e-10)
        n_changed = int(delta_edges.sum() // 2)
        results["panels"][key] = {"n_changed_edges": n_changed, "by_N": {}}

        for N in Ns:
            # Generate n_rep * N samples once; separate and fused use the same data.
            X1_all = sample_reps(Q1, N, n_rep)
            X2_all = sample_reps(Q2, N, n_rep)
            res = run_differential_roc(Q1, Q2, X1_all, X2_all, N, N, ratios, n_rep=n_rep)
            pf_fpr, pf_tpr = pareto_frontier(res["fused"]["fpr"], res["fused"]["tpr"])
            res["fused"]["pareto_fpr"] = pf_fpr.tolist()
            res["fused"]["pareto_tpr"] = pf_tpr.tolist()
            results["panels"][key]["by_N"][str(N)] = res
            sep = res["separate"]
            print(
                f"[{time.time()-t0:6.1f}s] {key:16s} N={N:3d} | "
                f"Separate F1: {sep['best_f1']:.3f} (ratio Q1={sep['best_ratio_Q1']:.3g}, "
                f"Q2={sep['best_ratio_Q2']:.3g}), Fused best F1: {res['fused']['best_f1']:.3f}"
            )

    out_json = os.path.join(args.out, "partC1.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    # Plot Pareto ROC comparison (full and zoomed FPR <= 0.2)
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(Ns)))
    keys = list(results["panels"].keys())
    for tag, xmax in (("", 1.0), ("_zoom", 0.2)):
        fig, axes = plt.subplots(2, 2, figsize=(9, 8), sharex=True, sharey=True)
        for ax, key in zip(axes.ravel(), keys):
            for c, N in zip(cols, Ns):
                panel_n = results["panels"][key]["by_N"][str(N)]
                r = panel_n["fused"]
                ax.plot(r["pareto_fpr"], r["pareto_tpr"], "-", color=c,
                        lw=1.8, marker="o", markersize=3)
                r = panel_n["separate"]
                ax.plot(r["fpr"], r["tpr"], "*", color=c, markersize=12,
                        markeredgecolor="k")
            ax.plot([0, 1], [0, 1], ":", color="gray", lw=0.8)
            ax.set_xlim(0, xmax)
            ax.set_ylim(0, 1.02)
            ax.set_title(key.replace("|", ", "), fontsize=10)
            ax.set_xlabel("average FPR (changed edges)")
            ax.set_ylabel("average TPR (changed edges)")

        handles = [Line2D([], [], color=c, label=f"N={N}") for c, N in zip(cols, Ns)]
        handles += [
            Line2D([], [], color="k", ls="-", label="Fused graphical lasso (joint)"),
            Line2D([], [], color="k", ls="", marker="*", markersize=10,
                   label="Separate glasso (Q2 - Q1, best-F1 lambda each)"),
        ]
        axes[0, 0].legend(handles=handles, fontsize=8, loc="lower right")
        fig.suptitle(
            f"Part C1 Differential Network Pareto ROC (p={p}, {args.n_del} del + {args.n_add} add, {n_rep} reps)",
            fontsize=11,
        )
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"partC1_roc{tag}.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()