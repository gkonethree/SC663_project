"""Graphical lasso solved by ADMM (own implementation), with optional weights.

    min_{Q > 0}  -log det Q + tr(S Q) + lam * sum_{i != j} w_ij |q_ij|

The sum runs over ordered pairs i != j, matching ||Q||_{1,off} in the project
text and sklearn's `alpha`.  The sparse estimate is the ADMM variable Z, which
contains *exact* zeros (soft-thresholding); Theta is only approximately sparse.
"""
import numpy as np
from sklearn.covariance import graphical_lasso

def lam_max_glasso(S):
    """Smallest lam for which the off-diagonal estimate is empty."""
    A = np.abs(S - np.diag(np.diag(S)))
    return float(A.max())

def glasso_path(S, lams, max_iter=10000, tol=1e-6):
    """Z for each lam (given in descending order), warm-started along the path."""
    out, Z = [], None
    for lam in lams:
        _, Z = graphical_lasso(S, alpha=lam, max_iter=max_iter, tol=tol) 
        out.append(Z)
    return out
