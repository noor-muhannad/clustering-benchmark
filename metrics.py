"""
All evaluation metrics used in the teacher's list.

Each metric is f(ctx) -> float, where ctx is a dict with:
  X       data (n, d)
  pred    predicted labels (n,), noise = -1
  refs    list of ClustBench reference label vectors (0 = noise)
  k       true number of clusters (labels0)
  extra   algorithm-specific outputs (membership, model, linkage, graph ...)

External metrics follow the ClustBench methodology: reference noise points
(label 0) are ignored and the best score over all reference partitions with
the same k is kept.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, cdist
from scipy.cluster.hierarchy import cophenet
from sklearn import metrics as skm

# higher is better unless listed here
LOWER_IS_BETTER = {
    "DBI", "Xie-Beni", "BIC", "AIC", "Quantization Error", "Topographic Error",
    "Reconstruction Error", "Conductance", "Disagreement Cost", "Runtime", "Memory",
}


# ------------------------------------------------------------------ helpers
def _refs_same_k(ctx):
    refs = [r for r in ctx["refs"] if r.max() == ctx["k"]]
    return refs or ctx["refs"][:1]


def _external(ctx, fn):
    best = -np.inf
    for r in _refs_same_k(ctx):
        m = r > 0
        best = max(best, fn(r[m], ctx["pred"][m]))
    return float(best)


def _internal_mask(ctx):
    """Exclude predicted noise; need >=2 clusters and < n points per cluster."""
    p = ctx["pred"]
    m = p >= 0
    nc = len(np.unique(p[m]))
    if nc < 2 or nc >= m.sum():
        return None
    return m


def _hungarian_confusion(y, p):
    yu, yi = np.unique(y, return_inverse=True)
    pu, pi = np.unique(p, return_inverse=True)
    C = np.zeros((len(yu), len(pu)), dtype=np.int64)
    np.add.at(C, (yi, pi), 1)
    r, c = linear_sum_assignment(-C)
    return C, r, c


def _acc(y, p):
    C, r, c = _hungarian_confusion(y, p)
    return C[r, c].sum() / C.sum()


def _f1(y, p):
    """Macro F1 after optimal one-to-one matching of predicted to true clusters."""
    C, r, c = _hungarian_confusion(y, p)
    match = dict(zip(r, c))
    f1s = []
    for i in range(C.shape[0]):
        if i not in match:
            f1s.append(0.0)
            continue
        tp = C[i, match[i]]
        prec = tp / max(C[:, match[i]].sum(), 1)
        rec = tp / max(C[i].sum(), 1)
        f1s.append(0.0 if tp == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1s))


# ------------------------------------------------------------------ external
def ari(ctx): return _external(ctx, skm.adjusted_rand_score)
def nmi(ctx): return _external(ctx, skm.normalized_mutual_info_score)
def acc(ctx): return _external(ctx, _acc)
def f1(ctx): return _external(ctx, _f1)


# ------------------------------------------------------------------ internal
def silhouette(ctx):
    m = _internal_mask(ctx)
    if m is None:
        return np.nan
    X, p = ctx["X"][m], ctx["pred"][m]
    ss = 3000 if len(p) > 3000 else None
    return float(skm.silhouette_score(X, p, sample_size=ss, random_state=0))


def dbi(ctx):
    m = _internal_mask(ctx)
    if m is None:
        return np.nan
    return float(skm.davies_bouldin_score(ctx["X"][m], ctx["pred"][m]))


def dbcv(ctx):
    from hdbscan.validity import validity_index
    m = _internal_mask(ctx)
    if m is None:
        return np.nan
    X, p = ctx["X"][m], ctx["pred"][m]
    if len(p) > 3000:                       # O(n^2): evaluate on a fixed sample
        idx = np.random.RandomState(0).choice(len(p), 3000, replace=False)
        X, p = X[idx], p[idx]
        if len(np.unique(p)) < 2:
            return np.nan
    X = X + 1e-10 * np.random.RandomState(1).randn(*X.shape)  # duplicates -> inf
    v = validity_index(np.ascontiguousarray(X, dtype=np.float64), p)
    return float(v) if np.isfinite(v) else np.nan


# ------------------------------------------------------------------ fuzzy
def fpc(ctx):
    U = ctx["extra"]["U"]                    # (c, n)
    return float((U ** 2).sum() / U.shape[1])


def xie_beni(ctx):
    U, V, mexp = ctx["extra"]["U"], ctx["extra"]["centers"], ctx["extra"].get("m", 2.0)
    X = ctx["extra"].get("X_space", ctx["X"])
    d2 = cdist(V, X, "sqeuclidean")          # (c, n)
    num = ((U ** mexp) * d2).sum()
    vd = cdist(V, V, "sqeuclidean")
    vd[np.diag_indices_from(vd)] = np.inf
    return float(num / (X.shape[0] * vd.min()))


# ------------------------------------------------------------------ probabilistic
def _gmm_loglik_params(ctx):
    mdl, X = ctx["extra"]["model"], ctx["X"]
    n, d = X.shape
    k = mdl.n_components
    cov = {"full": k * d * (d + 1) / 2, "diag": k * d, "spherical": k, "tied": d * (d + 1) / 2}
    p = k * d + cov[mdl.covariance_type] + (k - 1)
    return mdl.score(X) * n, p, n


def bic(ctx):
    ll, p, n = _gmm_loglik_params(ctx)
    return float(-2 * ll + p * np.log(n))


def aic(ctx):
    ll, p, n = _gmm_loglik_params(ctx)
    return float(-2 * ll + 2 * p)


def elbo(ctx):
    return float(ctx["extra"]["model"].lower_bound_)


# ------------------------------------------------------------------ hierarchical
def cophenetic(ctx):
    Z = ctx["extra"]["Z"]
    c, _ = cophenet(Z, pdist(ctx["X"]))
    return float(c)


# ------------------------------------------------------------------ SOM
def quantization_error(ctx): return float(ctx["extra"]["qe"])
def topographic_error(ctx): return float(ctx["extra"]["te"])


# ------------------------------------------------------------------ graph
def _communities(ctx):
    p = ctx["pred"]
    return [set(np.where(p == c)[0].tolist()) for c in np.unique(p) if c >= 0]


def modularity(ctx):
    import networkx as nx
    G = ctx["extra"]["G"]
    comms = _communities(ctx)
    covered = set().union(*comms) if comms else set()
    rest = set(G.nodes()) - covered
    if rest:
        comms = comms + [rest]
    return float(nx.community.modularity(G, comms))


def conductance(ctx):
    import networkx as nx
    G = ctx["extra"]["G"]
    vals = []
    for S in _communities(ctx):
        if 0 < len(S) < G.number_of_nodes():
            try:
                vals.append(nx.conductance(G, S))
            except ZeroDivisionError:
                pass
    return float(np.mean(vals)) if vals else np.nan


# ------------------------------------------------------------------ NMF
def reconstruction_error(ctx): return float(ctx["extra"]["recon"])


# ------------------------------------------------------------------ registry
METRICS = {
    "ARI": ari, "NMI": nmi, "ACC": acc, "F1": f1,
    "Silhouette": silhouette, "DBI": dbi, "DBCV": dbcv,
    "FPC": fpc, "Xie-Beni": xie_beni,
    "BIC": bic, "AIC": aic, "ELBO": elbo,
    "Cophenetic Correlation": cophenetic,
    "Quantization Error": quantization_error, "Topographic Error": topographic_error,
    "Modularity": modularity, "Conductance": conductance,
    "Reconstruction Error": reconstruction_error,
    # "Runtime" and "Memory" are measured by the runner itself.
}
