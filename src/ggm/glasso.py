import numpy as np
from gglasso.solver.single_admm_solver import ADMM_SGL

import contextlib
import io

def lam_max_glasso(S):
    """Smallest lam for which the off-diagonal estimate is empty."""
    A = np.abs(S - np.diag(np.diag(S)))
    return float(A.max())

def glasso_admm(S, lam, weights=None, max_iter=2000, tol=1e-6):
    """Graphical lasso with ADMM (SGL solver)."""
    p = S.shape[0]
    Omega = np.eye(p)
    Theta = Omega.copy()
    X = np.zeros((p, p))
    with contextlib.redirect_stdout(io.StringIO()):
        sol, info = ADMM_SGL(S, lambda1=float(lam), Omega_0=Omega, Theta_0=Theta, X_0=X, max_iter=max_iter, tol=tol, lambda1_mask=weights)
    return sol["Theta"]
    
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
        Theta = (Theta + Theta.T) / 2.0
        Omega = (Omega + Omega.T) / 2.0
        X = sol["X"]
        X = (X + X.T) / 2.0
        out.append(Theta.copy())
    return out
