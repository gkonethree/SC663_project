import numpy as np
from sklearn.covariance import graphical_lasso
from ggm.generate import er_graph, precision_diag_dominant, sample_gaussian
from ggm.glasso import glasso_admm, glasso_path, lam_max_glasso


def _data(p, N, seed=0):
    rng = np.random.default_rng(seed)
    Q = precision_diag_dominant(er_graph(p, 0.1, rng), rng)
    X = sample_gaussian(Q, N, rng)
    return X.T @ X / N


def test_matches_sklearn():
    S = _data(20, 500)
    Theta, Z, _ = glasso_admm(S, 0.1, tol=1e-10, max_iter=20000)
    _, Prec = graphical_lasso(S, alpha=0.1, tol=1e-10, max_iter=1000)
    assert np.abs(Z - Prec).max() < 1e-3


def test_n_less_than_p():
    S = _data(20, 10)
    Theta, Z, _ = glasso_admm(S, 0.3)
    assert np.isfinite(Z).all() and np.allclose(Z, Z.T)
    assert np.linalg.eigvalsh(Theta).min() > 0


def test_lam_max_gives_empty():
    S = _data(20, 200)
    _, Z, _ = glasso_admm(S, lam_max_glasso(S) * 1.0001)
    off = Z - np.diag(np.diag(Z))
    assert (off == 0).all()


def test_unit_weights_equal_none():
    S = _data(15, 200)
    _, Z1, _ = glasso_admm(S, 0.1)
    _, Z2, _ = glasso_admm(S, 0.1, weights=np.ones((15, 15)))
    assert np.allclose(Z1, Z2)


def test_path_descending_support_grows_roughly():
    S = _data(15, 300)
    lm = lam_max_glasso(S)
    Zs = glasso_path(S, lm * np.geomspace(1, 0.05, 10))
    n = [int((np.abs(Z - np.diag(np.diag(Z))) > 0).sum()) for Z in Zs]
    assert n[0] == 0 and n[-1] > n[0]
