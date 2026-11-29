import json
import os
import time
import numpy as np
from .generate import (er_graph, hub_graph, precision_diag_dominant,
                      sample_gaussian, precision_projection)
from .glasso import glasso_path, lam_max_glasso
from .nbhd import nbhd_path, lam_max_nbhd
from .metrics import edges_from, tpr_fpr_f1
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# An estimator maps (X, ratios) to one boolean adjacency per ratio; the actual
# penalty is lam = ratio * (that estimator's own lam_max), so paths are comparable.

def glasso_estimator(X, ratios):
    bad = np.where(X.std(0) == 0)[0]
    if len(bad):
        raise ValueError(f"column {bad[0]} is constant; drop it first")
    # Correlation, not covariance: the l1 penalty is not scale invariant, so on
    # the covariance one lam penalises high-variance variables' edges less.
    # The zero pattern (the graph) is the same for both; this matches nbhd,
    # which standardises internally.
    S = np.corrcoef(X, rowvar=False)
    Zs = glasso_path(S, np.asarray(ratios) * lam_max_glasso(S))
    return [edges_from(Z, 1e-5) for Z in Zs]


def nbhd_estimator(X, ratios, rule="or"):
    """Neighbourhood selection with our lasso, OR rule by default."""
    return nbhd_path(X, np.asarray(ratios) * lam_max_nbhd(X), rule=rule)


def run_roc(ests, Q, adj, N, ratios, n_rep):

    acc = {k: np.zeros((3, len(ratios))) for k in ests}

    for _ in range(n_rep):
        X = sample_gaussian(Q, N)
        for k, est in ests.items():
            acc[k] += np.array([tpr_fpr_f1(a, adj) for a in est(X, ratios)]).T
    out = {}

    for k, a in acc.items():
        a = a / n_rep
        out[k] = {"tpr": a[0].tolist(), "fpr": a[1].tolist(), "f1": a[2].tolist(),
                  "best_f1": float(a[2].max())}
    return out


NETWORKS = {
    "ER": lambda p: er_graph(p, 0.2),
    "Hub": lambda p: hub_graph(p, 4),
}
METHODS = {"diag-dom": precision_diag_dominant, "projection" : precision_projection}


def build_models(p):
    models = {}
    for (network_name, network_function) in NETWORKS.items():
        adj = network_function(p)
        for (q_method_name, q_method_function) in METHODS.items():    
            models[(network_name, q_method_name)] = (adj, q_method_function(adj))
    return models


def run_partA(p=40, Ns=(20, 60, 150), n_rep=20, n_ratios=40,out_dir="results",verbose=True):
    
    os.makedirs(out_dir, exist_ok=True)
    ratios = np.geomspace(1.1, 0.01, n_ratios)
    ests = {"glasso": glasso_estimator, "nbhd": nbhd_estimator}
    models = build_models(p)
    results = {"p": p, "Ns": list(Ns), "n_rep": n_rep, "ratios": ratios.tolist(),
               "panels": {}, "edge_strengths": {}}
    
    t0 = time.time()
    for (nn, mn), (adj, Q) in models.items():
        key = f"{nn}|{mn}"
        s = np.abs(Q[adj])
        
        results["edge_strengths"][key] = {
            "n_edges": int(adj.sum() // 2), 
            "mean": float(s.mean()),
            "min": float(s.min()), "max": float(s.max()), "values": s.tolist(),
            "lambda_min_Q": float(np.linalg.eigvalsh(Q).min())
            }
        
        results["panels"][key] = {}
        for N in Ns:
            results["panels"][key][str(N)] = run_roc(ests, Q, adj, N, ratios, n_rep)
            if verbose:
                r = results["panels"][key][str(N)]
                print(f"[{time.time()-t0:6.0f}s] {key:18s} N={N:4d} ")

    with open(os.path.join(out_dir, "partA.json"), "w") as f:
        json.dump(results, f)

    plot_partA(results, out_dir)
    return results


def plot_partA(results, out_dir):
    Ns = results["Ns"]
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(Ns)))
    keys = list(results["panels"])
    for tag, xmax in (("", 1.0),):
        fig, axes = plt.subplots(2, 2, figsize=(9, 8), sharex=True, sharey=True)
        for ax, key in zip(axes.ravel(), keys):
            for c, N in zip(cols, Ns):
                for est, ls in (("glasso", "-"), ("nbhd", "--")):
                    r = results["panels"][key][str(N)][est]
                    ax.plot(r["fpr"], r["tpr"], ls, color=c, lw=1.6)
            ax.plot([0, 1], [0, 1], ":", color="gray", lw=0.8)
            ax.set_xlim(0, xmax); ax.set_ylim(0, 1.0)
            ax.set_title(key.replace("|", ", "), fontsize=10)
            ax.set_xlabel("average FPR"); ax.set_ylabel("average TPR")
        
        h = [Line2D([], [], color=c, label=f"N={N}") for c, N in zip(cols, Ns)]
        h += [Line2D([], [], color="k", ls="-", label="graphical lasso"),
              Line2D([], [], color="k", ls="--", label="neighbourhood sel. (OR)")]
        axes[0, 0].legend(handles=h, fontsize=8, loc="lower right")
        fig.suptitle(f"Average ROC curves, p={results['p']}, "
                     f"{results['n_rep']} repetitions", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"partA_roc{tag}.png"), dpi=150)
        plt.close(fig)

    all_values = np.concatenate([
        results["edge_strengths"][key]["values"] for key in keys
    ])

    global_min = all_values.min()
    global_max = all_values.max()
    bins = np.linspace(global_min, global_max, 16)  # 15 equal-width bins
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True)
    for ax, key in zip(axes.ravel(), keys):
        s = results["edge_strengths"][key]

        ax.hist(s["values"], bins=bins, color="steelblue")
        ax.set_title(
            f"{key.replace('|', ', ')}: |q~| mean {s['mean']:.2f}, "
            f"range [{s['min']:.2f}, {s['max']:.2f}]",
            fontsize=9
        )
        ax.set_xlabel("|q~_ij| on edges")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "partA_strengths.png"), dpi=150)
    plt.close(fig)
