"""Agreement of our ADMM graphical lasso with sklearn (for the report)."""
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)


import warnings
import numpy as np
from sklearn.covariance import graphical_lasso
from ggm.generate import er_graph, precision_diag_dominant, sample_gaussian
from ggm.glasso import glasso_admm
from ggm.metrics import edges_from

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)
p, N, lam = 40, 400, 0.08
Q = precision_diag_dominant(er_graph(p, 0.05, rng), rng)
X = sample_gaussian(Q, N, rng)
S = X.T @ X / N
_, Z, it = glasso_admm(S, lam, tol=1e-10, max_iter=50000)
_, P = graphical_lasso(S, alpha=lam, tol=1e-10, max_iter=2000)
print(f"p={p} N={N} lam={lam}  ADMM iterations: {it}")
print("max |Z_admm - Theta_sklearn|        :", np.abs(Z - P).max())
print("edges: ours", int(edges_from(Z).sum() // 2),
      " sklearn", int(edges_from(P, 1e-6).sum() // 2),
      " identical support:", bool((edges_from(Z) == edges_from(P, 1e-6)).all()))
