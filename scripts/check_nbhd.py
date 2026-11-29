from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Lasso

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.exists():
    sys.path.insert(0, str(SRC_DIR))


from ggm.generate import er_graph, precision_diag_dominant, sample_gaussian
from ggm.nbhd import _cd_gram, _gram_standardized, lam_max_nbhd

def main():
    rng = np.random.default_rng(42)

    p = 20
    edge_probability = 0.15
    n_samples = 500

    adjacency = np.triu(rng.random((p, p)) < edge_probability, 1)
    adjacency = adjacency | adjacency.T
    Q = precision_diag_dominant(adjacency)

    np.random.seed(42)
    X = sample_gaussian(Q, n_samples)
    G = _gram_standardized(X)
    lam = 0.2 * lam_max_nbhd(X)

    B_cd = _cd_gram(G, G, lam, zero_diag=True, max_iter=10000, tol=1e-10)
    Xc = X - X.mean(axis=0)
    sd = Xc.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = Xc / sd

    B_sklearn = np.zeros((p, p))
    for j in range(p):
        predictors = np.arange(p) != j
        model = Lasso(
            alpha=lam,
            fit_intercept=False,
            max_iter=100000,
            tol=1e-12,
        )
        model.fit(Xs[:, predictors], Xs[:, j])
        B_sklearn[predictors, j] = model.coef_

    max_difference = np.max(np.abs(B_cd - B_sklearn))
    support_cd = np.abs(B_cd) > 1e-8
    support_sklearn = np.abs(B_sklearn) > 1e-8
    support_mismatches = np.count_nonzero(support_cd != support_sklearn)


    print(f"Nodes:                    {p}")
    print(f"True graph edges:         {np.count_nonzero(adjacency) // 2}")
    print(f"Samples:                  {n_samples}")
    print(f"Regularization lambda:    {lam:.8f}")
    print(f"Maximum coefficient diff: {max_difference:.3e}")
    print(f"Support mismatches:       {support_mismatches}")

    if max_difference < 1e-6 and support_mismatches == 0:
        print("\nPASS: coordinate descent agrees with sklearn Lasso.")
    else:
        print("\nFAIL: the two implementations do not agree")


if __name__ == "__main__":
    main()
