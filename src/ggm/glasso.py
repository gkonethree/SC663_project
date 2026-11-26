"""Graphical lasso solved by ADMM (own implementation), with optional weights.

    min_{Q > 0}  -log det Q + tr(S Q) + lam * sum_{i != j} w_ij |q_ij|

The sum runs over ordered pairs i != j, matching ||Q||_{1,off} in the project
text and sklearn's `alpha`.  The sparse estimate is the ADMM variable Z, which
contains *exact* zeros (soft-thresholding); Theta is only approximately sparse.
"""
import numpy as np


def lam_max_glasso(S):
    """Smallest lam for which the off-diagonal estimate is empty."""
    A = np.abs(S - np.diag(np.diag(S)))
    return float(A.max())


def _soft(A, T):
    return np.sign(A) * np.maximum(np.abs(A) - T, 0.0)


def glasso_admm(S, lam, weights=None, rho=1.0, max_iter=5000, tol=1e-6,
                init=None):
    """Return (Theta, Z, n_iter).  `init` is an optional warm start for Z."""
    p = S.shape[0]
    W = np.ones((p, p)) if weights is None else np.asarray(weights, float)
    T = lam * W / rho
    np.fill_diagonal(T, 0.0)                    # diagonal is not penalised
    Z = np.diag(1.0 / np.maximum(np.diag(S), 1e-8)) if init is None else init.copy()
    U = np.zeros((p, p))
    for it in range(1, max_iter + 1):
        # Theta-update: closed form through an eigendecomposition
        d, V = np.linalg.eigh(rho * (Z - U) - S)
        Theta = (V * ((d + np.sqrt(d * d + 4.0 * rho)) / (2.0 * rho))) @ V.T
        # Z-update: weighted soft-threshold (off-diagonal only)
        Z_old = Z
        Z = _soft(Theta + U, T)
        # dual update
        U = U + Theta - Z
        r = np.linalg.norm(Theta - Z)
        s = rho * np.linalg.norm(Z - Z_old)
        eps = tol * (1.0 + max(np.linalg.norm(Theta), np.linalg.norm(Z)))
        if r < eps and s < eps:
            break
    return Theta, Z, it


def glasso_path(S, lams, weights=None, max_iter=2000, tol=1e-6):
    """Z for each lam (given in descending order), warm-started along the path."""
    out, Z = [], None
    for lam in lams:
        _, Z, _ = glasso_admm(S, lam, weights=weights, max_iter=max_iter,
                              tol=tol, init=Z)
        out.append(Z)
    return out
