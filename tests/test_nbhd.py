import numpy as np
from sklearn.linear_model import Lasso
from ggm.generate import er_graph, precision_diag_dominant, sample_gaussian
from ggm.nbhd import lasso_cd, nbhd_path, lam_max_nbhd


def _X(p, N, seed=0):
    rng = np.random.default_rng(seed)
    Q = precision_diag_dominant(er_graph(p, 0.15, rng), rng)
    return sample_gaussian(Q, N, rng)


def test_lasso_cd_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 10))
    y = X[:, 0] * 2 - X[:, 3] + 0.1 * rng.standard_normal(100)
    b = lasso_cd(X, y, 0.1, tol=1e-12, max_iter=10000)
    ref = Lasso(alpha=0.1, fit_intercept=False, tol=1e-12, max_iter=100000).fit(X, y).coef_
    assert np.abs(b - ref).max() < 1e-4


def test_n_less_than_p_valid():
    X = _X(20, 10)
    lm = lam_max_nbhd(X)
    out = nbhd_path(X, lm * np.geomspace(1, 0.05, 8))
    assert len(out) == 8
    for a in out:
        assert a.dtype == bool and (a == a.T).all() and not a.diagonal().any()


def test_lam_max_empty_and_dense_at_small():
    X = _X(20, 200)
    lm = lam_max_nbhd(X)
    out = nbhd_path(X, [lm * 1.0001, lm * 1e-3])
    assert out[0].sum() == 0 and out[1].sum() > 0


def test_and_subset_of_or():
    X = _X(20, 100)
    lams = lam_max_nbhd(X) * np.geomspace(1, 0.05, 8)
    o, a = nbhd_path(X, lams, "or"), nbhd_path(X, lams, "and")
    assert all((ai <= oi).all() for ai, oi in zip(a, o))


def test_path_agrees_with_single_lassos():
    X = _X(12, 150)
    lam = 0.5 * lam_max_nbhd(X)
    Xs = (X - X.mean(0)) / X.std(0)
    A = nbhd_path(X, [lam], "and", tol=1e-12)[0]
    nz = np.zeros((12, 12), bool)
    for j in range(12):
        idx = [k for k in range(12) if k != j]
        b = lasso_cd(Xs[:, idx], Xs[:, j], lam, tol=1e-12, max_iter=10000)
        nz[j, idx] = b != 0
    assert (A == (nz & nz.T)).all()


def test_constant_column_gives_no_edges_and_no_nan():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 6)); X[:, 2] = 3.0
    for a in nbhd_path(X, lam_max_nbhd(X) * np.geomspace(1, 0.05, 6)):
        assert not a[2].any() and not a[:, 2].any()
