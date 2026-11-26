import numpy as np
from ggm.generate import er_graph, precision_diag_dominant
from ggm.experiments import (glasso_estimator, nbhd_estimator, run_roc,
                             tpr_at_fpr)


def test_run_roc_shape_and_endpoints():
    rng = np.random.default_rng(0)
    adj = er_graph(10, 0.2, rng)
    Q = precision_diag_dominant(adj, rng)
    ratios = np.geomspace(1.1, 0.01, 15)
    ests = {"glasso": glasso_estimator, "nbhd": nbhd_estimator}
    res = run_roc(ests, Q, adj, 100, ratios, n_rep=3, seed=0)
    assert set(res) == {"glasso", "nbhd"}
    for r in res.values():
        assert len(r["tpr"]) == len(ratios)
        assert r["tpr"][0] == 0 and r["fpr"][0] == 0     # largest lam: empty
        assert r["fpr"][-1] > 0.5                        # smallest lam: dense
        assert r["tpr"][-1] >= r["tpr"][0]


def test_tpr_at_fpr_interp():
    assert np.isclose(tpr_at_fpr(np.array([0, .5, 1]), np.array([0, .1, 1]), .05), .25)


def test_glasso_estimator_rejects_constant_column():
    import pytest
    X = np.random.default_rng(0).standard_normal((50, 5)); X[:, 1] = 2.0
    with pytest.raises(ValueError, match="constant"):
        glasso_estimator(X, [0.5])


def test_build_models_same_graph_for_both_q_methods():
    from ggm.experiments import build_models
    m = build_models(40, 2026)
    for net in ("ER", "Hub"):
        a1, Q1 = m[(net, "diag-dom")]
        a2, Q2 = m[(net, "eig-shift")]
        assert (a1 == a2).all()
        for Q in (Q1, Q2):
            assert ((Q != 0) & ~np.eye(40, dtype=bool) == a1).all()
            assert np.linalg.eigvalsh(Q).min() > 0
        assert not np.allclose(Q1, Q2)
