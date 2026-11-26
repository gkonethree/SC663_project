import numpy as np
import pytest
from ggm.generate import (er_graph, hub_graph, precision_diag_dominant,
                          precision_eig_shift, unit_diag, edge_strengths,
                          sample_gaussian)

P = 40
GRAPHS = [lambda rng: er_graph(P, 0.05, rng), lambda rng: hub_graph(P, 4, rng)]
METHODS = [precision_diag_dominant, precision_eig_shift]


@pytest.mark.parametrize("g", GRAPHS)
@pytest.mark.parametrize("m", METHODS)
def test_precision_valid(g, m):
    rng = np.random.default_rng(0)
    adj = g(rng)
    assert adj.shape == (P, P) and (adj == adj.T).all() and not adj.diagonal().any()
    Q = m(adj, rng)
    assert np.allclose(Q, Q.T)
    assert np.linalg.eigvalsh(Q).min() > 0
    off = ~np.eye(P, dtype=bool)
    assert ((Q != 0) & off == adj).all()          # zeros exactly off the network
    Qt = unit_diag(Q)
    assert np.allclose(np.diag(Qt), 1.0)
    s = edge_strengths(Q, adj)
    assert s.shape == (adj.sum() // 2,) and (s > 0).all() and (s < 1).all()


def test_sample_covariance():
    rng = np.random.default_rng(1)
    adj = er_graph(5, 0.5, rng)
    Q = precision_diag_dominant(adj, rng)
    X = sample_gaussian(Q, 200000, rng)
    assert np.abs(np.cov(X.T) - np.linalg.inv(Q)).max() < 0.05


def test_hub_graph_has_hubs():
    adj = hub_graph(40, 4, np.random.default_rng(0))
    deg = adj.sum(1)
    assert (deg >= 8).sum() >= 4 and adj.sum() > 0
