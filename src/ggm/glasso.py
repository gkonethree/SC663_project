"""Graphical lasso solved by ADMM (own implementation), with optional weights.

    min_{Q > 0}  -log det Q + tr(S Q) + lam * sum_{i != j} w_ij |q_ij|

The sum runs over ordered pairs i != j, matching ||Q||_{1,off} in the project
text and sklearn's `alpha`.  The sparse estimate is the ADMM variable Z, which
contains *exact* zeros (soft-thresholding); Theta is only approximately sparse.
"""
import numpy as np
from gglasso.solver.single_admm_solver import ADMM_SGL

import contextlib
import io

def lam_max_glasso(S):
    """Smallest lam for which the off-diagonal estimate is empty."""
    A = np.abs(S - np.diag(np.diag(S)))
    return float(A.max())

def glasso_path(S, lams, weights=None, max_iter=2000, tol=1e-6):
    """Compute sparse precision matrices along a descending lambda path."""
    p = S.shape[0]
    Omega = np.eye(p)
    Theta = Omega.copy()
    X = np.zeros((p, p))
    out = []

    for lam in lams:
        with contextlib.redirect_stdout(io.StringIO()):
            sol, info = ADMM_SGL(S, lambda1=float(lam), Omega_0=Omega, Theta_0=Theta, X_0=X, max_iter=max_iter, tol=tol, lambda1_mask=weights)
        Omega = sol["Omega"]
        Theta = sol["Theta"]
        X = sol["X"]
        out.append(Theta.copy())
    return out
