import numpy as np
import pytest
from ggm.generate import er_graph, precision_diag_dominant, sample_gaussian
from ggm.experiments import glasso_estimator, nbhd_estimator
from ggm.nbhd import lam_max_nbhd
from ggm.real import (standardize, make_pd_on_graph, stability_selection,
                      stable_network, moral_graph, skeleton, pick_lambda_by_sim)


def test_standardize():
    X = np.random.default_rng(0).normal(5, 3, (200, 4))
    Z = standardize(X)
    assert np.allclose(Z.mean(0), 0) and np.allclose(Z.std(0), 1)
    X[:, 2] = 7.0
    with pytest.raises(ValueError, match="column 2"):
        standardize(X)


def test_make_pd_on_graph_keeps_pattern():
    rng = np.random.default_rng(0)
    adj = er_graph(10, 0.3, rng)
    Qhat = rng.normal(size=(10, 10)); Qhat = Qhat + Qhat.T     # indefinite
    Q = make_pd_on_graph(Qhat, adj)
    assert np.linalg.eigvalsh(Q).min() > 0
    assert (((Q != 0) & ~np.eye(10, dtype=bool)) == (adj & (Qhat != 0))).all()


def test_moral_graph_marries_parents():
    nodes = ["a", "b", "c"]
    edges = [("a", "c"), ("b", "c")]
    assert not skeleton(nodes, edges)[0, 1]
    assert moral_graph(nodes, edges)[0, 1]


def test_stability_selection_separates_true_from_false():
    rng = np.random.default_rng(3)
    adj = er_graph(10, 0.25, rng)
    Q = precision_diag_dominant(adj, rng)
    X = sample_gaussian(Q, 600, rng)
    freq = stability_selection(X, nbhd_estimator, lam_max_nbhd, 0.3, n_halves=50, seed=0)
    iu = np.triu_indices(10, 1)
    t = adj[iu]; f = freq[iu]
    assert (f[t] > 0.9).mean() >= 0.7 and (f[~t] < 0.2).mean() >= 0.8
    assert np.allclose(freq, freq.T) and (np.diag(freq) == 0).all()
    assert stable_network(freq, 0.8).dtype == bool


def test_pick_lambda_returns_grid_value():
    ratios = np.geomspace(1.1, 0.01, 12)
    r = pick_lambda_by_sim(nbhd_estimator, 10, 300, ratios, n_graphs=2, n_rep=2, seed=0)
    assert r in ratios
