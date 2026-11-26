import numpy as np
from ggm.metrics import edges_from, tpr_fpr_f1


def _tri():
    a = np.zeros((4, 4), bool)
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        a[i, j] = a[j, i] = True
    return a


def test_counts():
    true = _tri()
    est = np.zeros((4, 4), bool)
    for i, j in [(0, 1), (1, 2), (2, 3)]:
        est[i, j] = est[j, i] = True
    tpr, fpr, f1 = tpr_fpr_f1(est, true)
    assert np.isclose(tpr, 2 / 3) and np.isclose(fpr, 1 / 3) and np.isclose(f1, 2 / 3)


def test_empty_and_full():
    true = _tri()
    assert tpr_fpr_f1(np.zeros((4, 4), bool), true) == (0.0, 0.0, 0.0)
    full = ~np.eye(4, dtype=bool)
    assert tpr_fpr_f1(full, true)[:2] == (1.0, 1.0)


def test_edges_from():
    M = np.array([[2.0, 0.0, 1.0], [0.0, 2.0, 0.0], [1.0, 0.0, 2.0]])
    e = edges_from(M)
    assert e[0, 2] and e[2, 0] and not e[0, 1] and not e.diagonal().any()
