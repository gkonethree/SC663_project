"""Edge-recovery metrics (upper triangle only)."""
import numpy as np


def edges_from(M, tol=1e-8):
    """Boolean off-diagonal support of a matrix."""
    e = np.abs(M) > tol
    np.fill_diagonal(e, False)
    return e


def tpr_fpr_f1(est, true):
    """TPR = TP/|E|, FPR = FP/(C(p,2)-|E|), F1 = 2TP/(2TP+FP+FN)."""
    iu = np.triu_indices_from(true, 1)
    e, t = est[iu].astype(bool), true[iu].astype(bool)
    tp = float(np.sum(e & t)); fp = float(np.sum(e & ~t)); fn = float(np.sum(~e & t))
    n_pos, n_neg = t.sum(), (~t).sum()
    tpr = tp / n_pos if n_pos else 0.0
    fpr = fp / n_neg if n_neg else 0.0
    den = 2 * tp + fp + fn
    f1 = 2 * tp / den if den else 0.0
    return tpr, fpr, f1
