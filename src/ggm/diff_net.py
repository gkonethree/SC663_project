"""Part C1: Differential network estimation (Separate vs Fused Graphical Lasso)."""
import numpy as np
from gglasso.problem import glasso_problem

from .glasso import glasso_path, lam_max_glasso
from .metrics import edges_from, tpr_fpr_f1
from .generate import sample_gaussian


def solve_fused_glasso(S1, S2, N1, N2, lam1, lam2, latent=False, do_scaling=False):
    """Solve the 2-class Fused Graphical Lasso using `gglasso`.

    Parameters
    ----------
    S1, S2 : np.ndarray
        Empirical covariance matrices of shape (p, p).
    N1, N2 : int
        Sample sizes for class 1 and class 2.
    lam1, lam2 : float
        Sparsity (`lambda1`) and fusion (`lambda2`) regularization parameters
        passed to `gglasso`.
    latent : bool
        Whether to include a low-rank latent component.
    do_scaling : bool
        Whether `gglasso` scales inputs internally.

    Returns
    -------
    Q1, Q2 : np.ndarray
        Estimated precision matrices of shape (p, p).
    """
    S = np.stack([S1, S2], axis=0)
    N = np.array([N1, N2], dtype=float)

    prob = glasso_problem(
        S,
        N,
        reg="FGL",
        reg_params={"lambda1": float(lam1), "lambda2": float(lam2)},
        latent=latent,
        do_scaling=do_scaling,
    )
    prob.solve()

    prec = np.asarray(prob.solution.precision_)
    Q1 = 0.5 * (prec[0] + prec[0].T)
    Q2 = 0.5 * (prec[1] + prec[1].T)
    return Q1, Q2


def fused_glasso_path(S1, S2, N1, N2, lams, latent=False, do_scaling=False):
    """Compute (Q1, Q2) over a 2D grid of (`lam1`, `lam2`) values using `gglasso`.

    Returns a list of `(i, j, Q1, Q2)` tuples indexing `(lams[i], lams[j])`.
    """
    out = []
    for i, lam1 in enumerate(lams):
        for j, lam2 in enumerate(lams):
            Q1, Q2 = solve_fused_glasso(
                S1,
                S2,
                N1,
                N2,
                lam1=float(lam1),
                lam2=float(lam2),
                latent=latent,
                do_scaling=do_scaling,
            )
            out.append((i, j, Q1, Q2))
    return out


def make_differential_pair(Q1, n_del=5, n_add=5, lo=0.3, hi=0.6, delta=0.1):
    """Construct Q2 from Q1 by deleting n_del edges and adding n_add new edges.
    If Q2 is not positive definite, add the same multiple of I to both Q1 and Q2
    so that Delta = Q2 - Q1 remains unchanged and sparse off the diagonal.
    """
    p = Q1.shape[0]
    adj1 = edges_from(Q1)
    iu = np.triu_indices(p, 1)
    existing = list(zip(iu[0][adj1[iu]], iu[1][adj1[iu]]))
    non_existing = list(zip(iu[0][~adj1[iu]], iu[1][~adj1[iu]]))

    del_idx = np.random.choice(len(existing), size=min(n_del, len(existing)), replace=False)
    add_idx = np.random.choice(len(non_existing), size=min(n_add, len(non_existing)), replace=False)

    edge_mag = np.abs(Q1[adj1])  # new edges drawn in the range of existing |q_ij|
    Q2 = Q1.copy()
    for idx in del_idx:
        i, j = existing[idx]
        Q2[i, j] = Q2[j, i] = 0.0
    for idx in add_idx:
        i, j = non_existing[idx]
        sign = np.random.choice([-1.0, 1.0])
        val = sign * np.random.uniform(edge_mag.min(), edge_mag.max())
        Q2[i, j] = Q2[j, i] = val

    min_eig = min(np.linalg.eigvalsh(Q1).min(), np.linalg.eigvalsh(Q2).min())
    if min_eig <= 1e-4:
        shift = delta - min_eig
        Q1 = Q1 + shift * np.eye(p)
        Q2 = Q2 + shift * np.eye(p)
    return Q1, Q2


def sample_reps(Q, N, n_rep):
    """Draw n_rep * N samples from N(0, Q^{-1}); rows rep*N:(rep+1)*N form rep `rep`."""
    return np.vstack([sample_gaussian(Q, N) for _ in range(n_rep)])


def _rep_covs(X_all, n_rep):
    return [np.cov(X, rowvar=False, bias=True) for X in np.split(X_all, n_rep)]


def separate_glasso_select(covs, true_adj, ratios):
    """For each lambda, run glasso on every rep and average F1 against `true_adj`;
    pick the lambda with best average F1 and return that lambda's estimate per rep.

    lam = ratio * lam_max_glasso(S_rep), as in Part A.
    """
    ratios = np.asarray(ratios)
    paths = [glasso_path(S, ratios * lam_max_glasso(S)) for S in covs]
    f1 = np.array([[tpr_fpr_f1(edges_from(Z), true_adj)[2] for Z in path]
                   for path in paths]).mean(0)              # (n_ratios,)
    best = int(np.argmax(f1))
    return [path[best] for path in paths], best, f1


def run_differential_roc(Q1, Q2, X1_all, X2_all, N1, N2, ratios, n_rep=20):
    """Compare Separate vs Fused Graphical Lasso on Delta = Q2 - Q1.

    X1_all, X2_all hold n_rep * N1 and n_rep * N2 pre-generated samples; both
    methods use the same reps.

    Separate: Q1 and Q2 are each fit with their own lambda, the one with best
    average F1 (over reps) for recovering that Q's own graph; Delta is the
    difference of those estimates, giving one (TPR, FPR, F1) point.
    Fused: 2D (lam1, lam2) grid via `gglasso`, as before.
    """
    true_delta = edges_from(Q2 - Q1, tol=1e-10)
    covs1, covs2 = _rep_covs(X1_all, n_rep), _rep_covs(X2_all, n_rep)
    ratios = np.asarray(ratios)
    n_grid = len(ratios)

    # (i) Separate graphical lasso, lambda tuned per class on its own graph
    Q1_hats, b1, f1_path1 = separate_glasso_select(covs1, edges_from(Q1), ratios)
    Q2_hats, b2, f1_path2 = separate_glasso_select(covs2, edges_from(Q2), ratios)
    acc_sep = np.mean([tpr_fpr_f1(edges_from(z2 - z1, tol=1e-8), true_delta)
                       for z1, z2 in zip(Q1_hats, Q2_hats)], axis=0)

    # (ii) Joint Fused graphical lasso 2D grid over (lam1, lam2) via gglasso
    acc_fused = np.zeros((3, n_grid, n_grid))
    for S1, S2 in zip(covs1, covs2):
        lmax = max(lam_max_glasso(S1), lam_max_glasso(S2))
        fused_grid = fused_glasso_path(S1, S2, N1, N2, ratios * lmax)
        for i, j, q1_hat, q2_hat in fused_grid:
            acc_fused[:, i, j] += tpr_fpr_f1(edges_from(q2_hat - q1_hat, tol=1e-8), true_delta)
    acc_fused /= n_rep

    return {
        "separate": {
            "tpr": [float(acc_sep[0])],
            "fpr": [float(acc_sep[1])],
            "f1": [float(acc_sep[2])],
            "best_f1": float(acc_sep[2]),
            "best_ratio_Q1": float(ratios[b1]),
            "best_ratio_Q2": float(ratios[b2]),
            "f1_path_Q1": f1_path1.tolist(),
            "f1_path_Q2": f1_path2.tolist(),
        },
        "fused": {
            "tpr": acc_fused[0].tolist(),
            "fpr": acc_fused[1].tolist(),
            "f1": acc_fused[2].tolist(),
            "best_f1": float(acc_fused[2].max()),
        },
    }
