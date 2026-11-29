"""Part B: real-data pipeline (Sachs et al. protein signalling data)."""
import itertools
import re
import numpy as np
import pandas as pd
from .generate import er_graph, precision_diag_dominant, sample_gaussian, unit_diag
from .glasso import lam_max_glasso
from .metrics import edges_from, tpr_fpr_f1
from .experiments import run_roc


def estimate_at(est, lam_max_fn, X, lam):
    """Edge set at an *absolute* penalty lam (est works with ratios)."""
    return est(X, [lam / lam_max_fn(X)])[0]

def load_sachs(path):
    """Tab separated table, one column per protein / phospholipid."""
    return pd.read_csv(path, sep="\t")


def parse_sachs_truth(path):
    """(nodes, directed edges) of the consensus signalling network."""
    txt = open(path).read().splitlines()
    nodes = txt[txt.index("Graph Nodes:") + 1].split(";")
    edges = [(m.group(1), m.group(2)) for line in txt
             if (m := re.match(r"\d+\.\s+(\w+)\s+-->\s+(\w+)", line))]
    return nodes, edges


def skeleton(nodes, edges):
    idx = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)), bool)
    for a, b in edges:
        A[idx[a], idx[b]] = A[idx[b], idx[a]] = True
    return A


def moral_graph(nodes, edges):
    """Skeleton plus an edge between every two parents of a common child:
    the conditional-dependence graph a precision matrix would show."""
    idx = {n: i for i, n in enumerate(nodes)}
    A = skeleton(nodes, edges)
    for child in nodes:
        pa = [idx[a] for a, b in edges if b == child]
        for i, j in itertools.combinations(pa, 2):
            A[i, j] = A[j, i] = True
    return A


def standardize(X):
    X = np.asarray(X, float)
    sd = X.std(0)
    bad = np.where(sd == 0)[0]
    if len(bad):
        raise ValueError(f"column {bad[0]} is constant; drop it before standardising")
    return (X - X.mean(0)) / sd


def lam_max_glasso_data(X):
    """lam_max of the graphical lasso exactly as `glasso_estimator` computes it
    (correlation matrix of X), so an absolute lam converts to the right ratio
    on every half-sample."""
    return lam_max_glasso(np.corrcoef(X, rowvar=False))



def pick_lambda_by_sim(estimator, p, N, ratios, n_graphs=5, n_rep=10, prob=0.2, seed=None,
                       return_f1=False):
    """Ratio (lam / lam_max) with the best mean F1 on simulated data that has
    the same p and N as the real data (Part A style: ER network, diag-dominant Q).
    Simulated data are standardised, exactly like the real data, before estimation."""
    if seed is not None:
        np.random.seed(seed)        # generate.* use the global RNG
    est_std = lambda X, r: estimator(standardize(X), r)
    f1 = np.zeros(len(ratios))
    for _ in range(n_graphs):
        adj = er_graph(p, prob)
        Q = precision_diag_dominant(adj)
        f1 += np.array(run_roc({"e": est_std}, Q, adj, N, ratios, n_rep)["e"]["f1"])
    f1 = f1 / n_graphs                      # mean F1 over graphs x reps
    best = int(np.argmax(f1))
    ratio = float(np.asarray(ratios)[best])
    return (ratio, float(f1[best])) if return_f1 else ratio


def stability_selection(X, estimator, lam_max_fn, ratio, n_halves=50, seed=None):
    """Selection frequency of each pair over random halves, all fitted at the
    same absolute lam = ratio * lam_max_fn(X) (lam_max of the FULL data)."""
    rng = np.random.default_rng(seed)
    N, p = X.shape
    lam = ratio * lam_max_fn(X)
    freq = np.zeros((p, p))
    for _ in range(n_halves):
        idx = rng.choice(N, N // 2, replace=False)
        freq += estimate_at(estimator, lam_max_fn, X[idx], lam)
    return freq / n_halves


def stable_network(freq, thresh=0.8):
    A = freq >= thresh
    np.fill_diagonal(A, False)
    return A


def precision_on_graph(S, adj, tol=1e-10, max_iter=1000):
    """Maximum-likelihood precision matrix with zeros off the graph `adj`
    (no penalty on the edges), by the algorithm of Hastie, Tibshirani &
    Friedman (ESL 17.3.1). Positive definite whenever S is."""
    p = S.shape[0]
    W = S.copy()
    B = np.zeros((p, p))                  # column j: regression coefs of node j
    for _ in range(max_iter):
        W_old = W.copy()
        for j in range(p):
            o = np.arange(p) != j
            nb = np.where(adj[j] & o)[0]
            beta = np.zeros(p)
            if len(nb):
                beta[nb] = np.linalg.solve(W[np.ix_(nb, nb)], S[nb, j])
            w12 = W[:, o] @ beta[o]
            w12[j] = S[j, j]
            W[:, j] = W[j, :] = w12
            B[:, j] = beta
        if np.abs(W - W_old).max() < tol:
            break
    Theta = np.zeros((p, p))
    for j in range(p):
        o = np.arange(p) != j
        t22 = 1.0 / (S[j, j] - W[o, j] @ B[o, j])
        Theta[j, j] = t22
        Theta[o, j] = -B[o, j] * t22
    return (Theta + Theta.T) / 2.0


def make_pd_on_graph(Qhat, adj, delta=0.1):
    Q = np.where(adj, Qhat, 0.0)
    Q = (Q + Q.T) / 2.0
    np.fill_diagonal(Q, np.diag(Qhat))
    if np.linalg.eigvalsh(Q).min() > 0:
        return Q
    np.fill_diagonal(Q, 0.0)
    return unit_diag(Q + np.diag(np.abs(Q).sum(1) + delta))


def matched_simulation(Q, N, estimator, lam_max_fn, lam, n_rep=50, seed=0):
    """Draw data from Q (the stable network taken as truth), re-estimate at the
    same absolute lam, return mean (TPR, FPR, F1)."""
    np.random.seed(seed)            # sample_gaussian uses the global RNG
    truth = edges_from(Q)
    acc = np.zeros(3)
    for _ in range(n_rep):
        X = standardize(sample_gaussian(Q, N))
        est = estimate_at(estimator, lam_max_fn, X, lam)
        acc += tpr_fpr_f1(est, truth)
    return tuple(acc / n_rep)
