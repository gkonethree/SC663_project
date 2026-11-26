"""Neighbourhood selection (Meinshausen-Buhlmann) with our own lasso solver.

Each variable is regressed on all the others with the lasso,
    (1/2N) ||x_j - X_{-j} b||^2 + lam ||b||_1,
solved by cyclic coordinate descent on the Gram matrix.  The p regressions
share the Gram matrix, so one sweep updates coordinate k for all p nodes at
once (vectorised), which makes full lambda paths cheap.
"""
import numpy as np


def _soft(a, t):
    return np.sign(a) * np.maximum(np.abs(a) - t, 0.0)


def _cd_gram(G, C, lam, B0=None, zero_diag=False, max_iter=500, tol=1e-8):
    """Coordinate descent for min 0.5 b'Gb - c'b + lam||b||_1, one problem per
    column of C.  If zero_diag, B[j, j] is pinned to 0 (node j is not its own
    predictor), which turns the p x p case into neighbourhood selection."""
    d = G.shape[0]
    B = np.zeros_like(C) if B0 is None else B0.copy()
    for _ in range(max_iter):
        delta = 0.0
        for k in range(d):
            rho = C[k] - G[k] @ B + G[k, k] * B[k]
            gkk = G[k, k] if G[k, k] > 0 else np.inf   # constant column: coef 0, no NaN
            new = _soft(rho, lam) / gkk
            if zero_diag:
                new[k] = 0.0
            delta = max(delta, np.abs(new - B[k]).max())
            B[k] = new
        if delta < tol:
            break
    return B


def lasso_cd(X, y, lam, beta0=None, max_iter=1000, tol=1e-8):
    """Single lasso: (1/2N)||y - Xb||^2 + lam||b||_1 (no intercept)."""
    N = X.shape[0]
    G = X.T @ X / N
    C = (X.T @ y / N)[:, None]
    B0 = None if beta0 is None else np.asarray(beta0, float)[:, None]
    return _cd_gram(G, C, lam, B0, False, max_iter, tol)[:, 0]


def _gram_standardized(X):
    Xc = X - X.mean(0)
    sd = Xc.std(0)
    sd[sd == 0] = 1.0
    Xs = Xc / sd
    return (Xs.T @ Xs) / X.shape[0]


def lam_max_nbhd(X):
    """Smallest lam for which every one of the p lassos is empty."""
    G = _gram_standardized(X)
    return float(np.abs(G - np.diag(np.diag(G))).max())


def nbhd_path(X, lams, rule="or", max_iter=500, tol=1e-8):
    """Adjacency (bool p x p) for each lam in `lams` (descending), warm-started.
    rule='or': i~j if either regression selects the other; 'and': both do."""
    G = _gram_standardized(X)
    B, out = None, []
    for lam in lams:
        B = _cd_gram(G, G, lam, B, True, max_iter, tol)
        nz = B != 0
        out.append(nz | nz.T if rule == "or" else nz & nz.T)
    return out
