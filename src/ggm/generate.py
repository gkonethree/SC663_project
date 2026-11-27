import numpy as np

#Erdoy renyi graph
def er_graph(p, prob):
    adj_upper=(np.random.random((p, p)) < prob)
    a = np.triu(adj_upper, 1)
    return a | a.T
    
#hub graph
def hub_graph(p, n_hubs):
    perm = np.random.permutation(p)
    adj = np.zeros((p, p), bool)
    hubs, rest = perm[:n_hubs], perm[n_hubs:]
    for k, v in enumerate(rest):
        h = hubs[k % n_hubs]
        adj[h, v] = adj[v, h] = True
    return adj


#diagonal dominance code
def _offdiag(adj, lo, hi):
    p = adj.shape[0]
    mag = np.random.uniform(lo, hi, (p, p))
    M = np.triu(mag, 1) * np.triu(adj, 1)
    return M + M.T

def precision_diag_dominant(adj, lo=-1, hi=1, delta=0.1):
    M = _offdiag(adj, lo, hi)
    return unit_diag(M + np.diag(np.abs(M).sum(1) + delta))

#normalization via unit diagonal
def unit_diag(Q):
    d = 1.0 / np.sqrt(np.diag(Q))
    return Q * d * np.reshape(d, (-1, 1))

def sample_gaussian(Q, N):
    L = np.linalg.cholesky(Q)
    Z = np.random.standard_normal((Q.shape[0], N))
    return np.linalg.solve(L.T, Z).T

#projection algorithm code
def nearest_valid(Cbar, adj, eps=0.0, tol=1e-9, max_iter=100000):
    p = adj.shape[0]
    keep = adj | np.eye(p, dtype=bool)

    def P_A(X):
        Y = np.where(keep, X, 0.0)
        np.fill_diagonal(Y, 1.0)
        return Y

    def P_K(R):
        w, V = np.linalg.eigh((R + R.T) / 2.0)
        return (V * np.maximum(w, eps)) @ V.T

    Y, dS = P_A(Cbar), np.zeros((p, p))
    for _ in range(max_iter):
        R = Y - dS
        X = P_K(R)
        dS = X - R
        Y_new = P_A(X)
        gap = max(np.linalg.norm(Y_new - Y), np.linalg.norm(X - Y_new))
        Y = Y_new
        if gap < tol:
            return (Y + Y.T) / 2.0
    raise RuntimeError("projection did not converge")

def precision_projection(adj, eps=0.1):
    p = adj.shape[0]
    T = np.triu(np.random.uniform(-1.0, 1.0, (p, p)) * adj, 1)
    return unit_diag(nearest_valid(T + T.T + np.eye(p), adj, eps=eps))