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
