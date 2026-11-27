import sys
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)   
import json
import os
import numpy as np
from ggm.experiments import glasso_estimator, nbhd_estimator
from ggm.glasso import glasso_admm
from ggm.nbhd import lam_max_nbhd
from ggm.real import (load_sachs, standardize, lam_max_glasso_data,
                      pick_lambda_by_sim, stability_selection, stable_network,
                      make_pd_on_graph, matched_simulation)

OUT, THRESH, N_HALVES = "results", 0.8, 100
os.makedirs(OUT, exist_ok=True)
df = load_sachs("data/sachs/sachs.2005.logxplus10.continuous.txt")
names = list(df.columns)
X = standardize(df.values)
N, p = X.shape


lambda_vals = np.geomspace(1.1, 0.002, 50)
ests = {"glasso": (glasso_estimator, lam_max_glasso_data),
        "nbhd": (nbhd_estimator, lam_max_nbhd)}
res = {"N": N, "p": p, "threshold": THRESH, "n_halves": N_HALVES}
freqs = {}
for k, (est, lmf) in ests.items():
    ratio = pick_lambda_by_sim(est, p, N, lambda_vals)
    lam = ratio * lmf(X)
    full =est(X, [ratio])[0]
    freq = stability_selection(X, est, lmf, ratio, n_halves=N_HALVES)
    stable = stable_network(freq, THRESH)
    freqs[k] = freq
    S = np.corrcoef(X, rowvar=False)

    if k == "glasso":                      
        _, Z_ref, _ = glasso_admm(S, lam)  
    Z = Z_ref                              
    Zfill = np.where((Z == 0) & stable, np.linalg.inv(S), Z)

    Q = make_pd_on_graph(Zfill, stable)
    tpr, fpr, f1 = matched_simulation(Q, N, est, lmf, lam, n_rep=50, seed=5)
    iu = np.triu_indices(p, 1)
    edges = [(names[i], names[j], float(freq[i, j]))
             for i, j in zip(*iu) if stable[i, j]]
    edges.sort(key=lambda e: -e[2])
    res[k] = {
        "ratio": ratio, "lambda_abs": float(lam),
        "n_edges_full_data": int(full.sum() // 2),
        "n_stable": int(stable.sum() // 2),
        "matched_sim_tpr": float(tpr), "matched_sim_fpr": float(fpr),
        "matched_sim_f1": float(f1),
        "stable_edges": edges,
        "freq_hist": np.histogram(freq[iu], bins=[0, .2, .5, .8, 1.0001])[0].tolist(),
    }
    r = res[k]
    print(f"\n== {k}: lambda/lam_max={ratio:.4f} (abs {lam:.4f}); full-data edges "
          f"{r['n_edges_full_data']}/{p*(p-1)//2}; stable (>= {THRESH:.0%}) {r['n_stable']}")
    print(f"   matched simulation: TPR={tpr:.3f}  FPR={fpr:.3f}  F1={f1:.3f}")
    print("   selection-frequency histogram [0-.2,.2-.5,.5-.8,.8-1]:", r["freq_hist"])
    for e in edges[:12]:
        print(f"   {e[0]:>5s}-{e[1]:<5s} freq={e[2]:.2f}")
json.dump(res, open(os.path.join(OUT, "partB.json"), "w"), indent=1)


matplotlib.use("Agg")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, (k, f) in zip(axes, freqs.items()):
    im = ax.imshow(f, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(p)); ax.set_xticklabels(names, rotation=90)
    ax.set_yticks(range(p)); ax.set_yticklabels(names)
    ax.set_title(f"{k}: selection frequency ({N_HALVES} halves)", fontsize=10)
fig.colorbar(im, ax=axes, fraction=0.03)
fig.savefig(os.path.join(OUT, "partB_freq.png"), dpi=150, bbox_inches="tight")
