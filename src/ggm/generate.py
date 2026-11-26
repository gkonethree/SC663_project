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
