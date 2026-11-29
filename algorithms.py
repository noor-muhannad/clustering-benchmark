"""
Algorithm registry — the teacher's list (part 1), duplicates removed.

Every entry:  name, family, metrics (exactly as in the teacher's list), and
either a runner function  f(X, k, seed) -> (labels, extra)  or a reason why
it is not run (no maintained library implementation / not applicable).

Policy (agreed with Noor): only algorithms with a ready library implementation
are run; nothing is written from scratch. k-free algorithms (DBSCAN, HDBSCAN,
OPTICS, Mean Shift, Affinity Propagation, graph methods ...) are NOT given the
true k. Hyper-parameters are library defaults or simple data-driven
heuristics — never tuned on the ground truth.
"""
import numpy as np

import config

# ============================================================== helpers

def _eps_heuristic(X, min_samples):
    """DBSCAN/ROCK radius: knee of the sorted k-distance curve (Ester et al. 1996),
    found as the point farthest from the chord joining the curve's ends."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
    d = np.sort(nn.kneighbors(X)[0][:, -1])
    x = np.linspace(0, 1, len(d))
    y = (d - d[0]) / max(d[-1] - d[0], 1e-12)
    knee = int(np.argmax(x - y))            # curve lies below the chord y = x
    return float(max(d[knee], 1e-9))


def _min_samples(X):
    return max(5, 2 * X.shape[1])


def _knn_graph(X, n_neighbors=10):
    """Symmetric unweighted k-NN graph used by all graph-based algorithms."""
    import networkx as nx
    from sklearn.neighbors import kneighbors_graph
    A = kneighbors_graph(X, n_neighbors=min(n_neighbors, len(X) - 1), include_self=False)
    A = ((A + A.T) > 0).astype(float)
    G = nx.from_scipy_sparse_array(A)
    return G, A


def _labels_from_communities(comms, n):
    lab = -np.ones(n, dtype=int)
    for i, c in enumerate(comms):
        lab[list(c)] = i
    return lab


def _pyclust_labels(clusters, n):
    lab = -np.ones(n, dtype=int)
    for i, c in enumerate(clusters):
        lab[c] = i
    return lab


def _scale01(X):
    from sklearn.preprocessing import MinMaxScaler
    return MinMaxScaler().fit_transform(X)


def _std(X):
    from sklearn.preprocessing import StandardScaler
    return StandardScaler().fit_transform(X)


# ============================================================== centroid / partitional

def kmeans_random(X, k, s):
    from sklearn.cluster import KMeans
    return KMeans(k, init="random", n_init=10, random_state=s).fit_predict(X), {}


def kmeans_pp(X, k, s):
    from sklearn.cluster import KMeans
    return KMeans(k, init="k-means++", n_init=10, random_state=s).fit_predict(X), {}


def minibatch_kmeans(X, k, s):
    from sklearn.cluster import MiniBatchKMeans
    return MiniBatchKMeans(k, n_init=10, random_state=s).fit_predict(X), {}


def bisecting_kmeans(X, k, s):
    from sklearn.cluster import BisectingKMeans
    return BisectingKMeans(k, random_state=s).fit_predict(X), {}


def elkan_kmeans(X, k, s):
    from sklearn.cluster import KMeans
    return KMeans(k, algorithm="elkan", n_init=10, random_state=s).fit_predict(X), {}


def kmedoids_pam(X, k, s):
    import kmedoids
    m = kmedoids.KMedoids(k, method="pam", metric="euclidean", random_state=s).fit(X)
    return np.asarray(m.labels_), {}


def clara(X, k, s):
    from sklearn_extra.cluster import CLARA
    return CLARA(n_clusters=k, random_state=s).fit_predict(X), {}


def clarans(X, k, s):
    from pyclustering.cluster.clarans import clarans as _cl
    import random
    random.seed(s)
    m = _cl(X.tolist(), k, numlocal=2, maxneighbor=max(10, int(0.0125 * k * (len(X) - k))))
    m.process()
    return _pyclust_labels(m.get_clusters(), len(X)), {}


# ============================================================== fuzzy

def fuzzy_cmeans(X, k, s):
    import skfuzzy as fuzz
    cntr, U, *_ = fuzz.cluster.cmeans(X.T, c=k, m=2.0, error=1e-5, maxiter=300, seed=s)
    return U.argmax(axis=0), {"U": U, "centers": cntr, "m": 2.0}


# ============================================================== mixture models

def gmm(X, k, s):
    from sklearn.mixture import GaussianMixture
    m = GaussianMixture(k, covariance_type="full", n_init=3, random_state=s, reg_covar=1e-5).fit(X)
    return m.predict(X), {"model": m}


def bayesian_gmm(X, k, s):
    from sklearn.mixture import BayesianGaussianMixture
    m = BayesianGaussianMixture(n_components=k, weight_concentration_prior_type="dirichlet_distribution",
                                max_iter=500, random_state=s, reg_covar=1e-5).fit(X)
    return m.predict(X), {"model": m}


def dp_gmm(X, k, s):
    from sklearn.mixture import BayesianGaussianMixture
    m = BayesianGaussianMixture(n_components=k, weight_concentration_prior_type="dirichlet_process",
                                max_iter=500, random_state=s, reg_covar=1e-5).fit(X)
    return m.predict(X), {"model": m}


def variational_gmm(X, k, s):
    # scikit-learn implements the variational GMM as BayesianGaussianMixture;
    # same class as "Bayesian GMM" (noted in the report).
    from sklearn.mixture import BayesianGaussianMixture
    m = BayesianGaussianMixture(n_components=k, weight_concentration_prior_type="dirichlet_distribution",
                                max_iter=500, random_state=s, reg_covar=1e-5).fit(X)
    return m.predict(X), {"model": m}


# ============================================================== density

def dbscan(X, k, s):
    from sklearn.cluster import DBSCAN
    ms = _min_samples(X)
    return DBSCAN(eps=_eps_heuristic(X, ms), min_samples=ms).fit_predict(X), {}


def hdbscan_(X, k, s):
    from sklearn.cluster import HDBSCAN
    return HDBSCAN().fit_predict(X), {}


def optics(X, k, s):
    from sklearn.cluster import OPTICS
    return OPTICS(min_samples=_min_samples(X)).fit_predict(X), {}


def mean_shift(X, k, s):
    from sklearn.cluster import MeanShift, estimate_bandwidth
    bw = estimate_bandwidth(X, quantile=0.2, n_samples=min(500, len(X)), random_state=s)
    return MeanShift(bandwidth=bw if bw > 0 else None, bin_seeding=True).fit_predict(X), {}


def dpc(X, k, s):
    """Density Peaks (Rodriguez & Laio 2014) via pydpc; the k points with the
    largest gamma = density * delta are taken as centres (standard rule)."""
    import pydpc
    from pydpc import core as _core
    c = pydpc.Cluster(np.ascontiguousarray(X), fraction=0.02, autoplot=False)
    gamma = c.density * c.delta
    centres = np.sort(np.argsort(-gamma)[:k]).astype(np.intc)
    memb = _core.get_membership(centres, c.order, c.neighbour)
    return np.asarray(memb, dtype=int), {}


# ============================================================== other classic

def birch(X, k, s):
    from sklearn.cluster import Birch
    return Birch(n_clusters=k).fit_predict(X), {}


def affinity_propagation(X, k, s):
    from sklearn.cluster import AffinityPropagation
    return AffinityPropagation(damping=0.9, max_iter=500, random_state=s).fit_predict(X), {}


def spectral(X, k, s):
    from sklearn.cluster import SpectralClustering
    m = SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                           assign_labels="cluster_qr", random_state=s)
    return m.fit_predict(X), {}


def agglomerative(X, k, s):
    from sklearn.cluster import AgglomerativeClustering
    return AgglomerativeClustering(k).fit_predict(X), {}


def divisive(X, k, s):
    from clustpy.hierarchical import Diana
    return np.asarray(Diana(n_clusters=k).fit(X).labels_, dtype=int), {}


def _linkage(method):
    def run(X, k, s):
        from scipy.cluster.hierarchy import linkage, fcluster
        Z = linkage(X, method=method, metric="euclidean")
        return fcluster(Z, k, criterion="maxclust") - 1, {"Z": Z}
    run.__name__ = f"linkage_{method}"
    return run


def finch_(X, k, s):
    from finch import FINCH
    c, num, req = FINCH(X, req_clust=k, distance="euclidean", verbose=False)
    return np.asarray(req, dtype=int), {}


# ============================================================== pyclustering classics

def rock(X, k, s):
    from pyclustering.cluster.rock import rock as _rock
    eps = _eps_heuristic(X, _min_samples(X))
    m = _rock(X.tolist(), eps, k, threshold=0.5, ccore=False)
    m.process()
    return _pyclust_labels(m.get_clusters(), len(X)), {}


def cure(X, k, s):
    from pyclustering.cluster.cure import cure as _cure
    try:
        m = _cure(X.tolist(), k, number_represent_points=5, compression=0.5, ccore=True)
        m.process()
    except Exception:
        m = _cure(X.tolist(), k, number_represent_points=5, compression=0.5, ccore=False)
        m.process()
    return _pyclust_labels(m.get_clusters(), len(X)), {}


def clique(X, k, s):
    from pyclustering.cluster.clique import clique as _clique
    if X.shape[1] > 8:
        raise RuntimeError("CLIQUE grid explodes beyond 8 dims (10^d cells) - skipped")
    m = _clique(_scale01(X).tolist(), 10, 0, ccore=False)
    m.process()
    return _pyclust_labels(m.get_clusters(), len(X)), {}


# ============================================================== SOM

def som(X, k, s):
    from minisom import MiniSom
    Xs = _std(X)
    sm = MiniSom(1, k, Xs.shape[1], sigma=max(0.5, k / 4), learning_rate=0.5, random_seed=s)
    sm.random_weights_init(Xs)
    sm.train_random(Xs, 2000 + 20 * len(Xs), verbose=False)
    win = np.array([sm.winner(x)[1] for x in Xs])
    return win, {"qe": sm.quantization_error(Xs), "te": sm.topographic_error(Xs)}


# ============================================================== deep (clustpy / spectralnet)

def _deep(cls_name):
    def run(X, k, s):
        import torch
        import clustpy.deep as D
        torch.manual_seed(s)
        cls = getattr(D, cls_name)
        kw = dict(n_clusters=k, pretrain_epochs=config.DEEP_PRETRAIN_EPOCHS,
                  clustering_epochs=config.DEEP_CLUSTER_EPOCHS, random_state=s)
        Xs = _scale01(X) if cls_name == "VaDE" else _std(X)   # VaDE uses BCE loss
        m = cls(**kw).fit(Xs.astype(np.float32))
        return np.asarray(m.labels_, dtype=int), {}
    run.__name__ = f"deep_{cls_name}"
    return run


def spectralnet(X, k, s):
    import torch
    from spectralnet import SpectralNet
    torch.manual_seed(s)
    Xt = torch.tensor(_std(X), dtype=torch.float32)
    m = SpectralNet(n_clusters=k, spectral_hiddens=[1024, 1024, 512, k], spectral_epochs=30)
    m.fit(Xt)
    return np.asarray(m.predict(Xt), dtype=int), {}


# ============================================================== graph-based (k-NN graph)

def louvain(X, k, s):
    import networkx as nx
    G, _ = _knn_graph(X)
    comms = nx.community.louvain_communities(G, seed=s)
    return _labels_from_communities(comms, len(X)), {"G": G}


def leiden(X, k, s):
    import igraph as ig, leidenalg as la
    G, A = _knn_graph(X)
    g = ig.Graph(n=len(X), edges=list(G.edges()))
    p = la.find_partition(g, la.ModularityVertexPartition, seed=s)
    return np.asarray(p.membership), {"G": G}


def mcl(X, k, s):
    import markov_clustering as mc
    G, A = _knn_graph(X)
    res = mc.run_mcl(A.tocsr(), inflation=2.0)
    comms = mc.get_clusters(res)
    lab = -np.ones(len(X), dtype=int)
    for i, c in enumerate(comms):          # overlapping attractors: first wins
        for j in c:
            if lab[j] < 0:
                lab[j] = i
    return lab, {"G": G}


def chinese_whispers_(X, k, s):
    from chinese_whispers import chinese_whispers, aggregate_clusters
    G, _ = _knn_graph(X)
    for u, v in G.edges():
        G[u][v]["weight"] = 1.0
    chinese_whispers(G, weighting="top", seed=s)
    lab = np.array([G.nodes[i]["label"] for i in range(len(X))])
    _, lab = np.unique(lab, return_inverse=True)
    return lab, {"G": G}


def label_propagation(X, k, s):
    import networkx as nx
    G, _ = _knn_graph(X)
    comms = nx.community.asyn_lpa_communities(G, seed=s)
    return _labels_from_communities(list(comms), len(X)), {"G": G}


def infomap_(X, k, s):
    from infomap import Infomap
    G, _ = _knn_graph(X)
    im = Infomap("--two-level --silent", seed=s)
    for u, v in G.edges():
        im.add_link(u, v)
    im.run()
    lab = -np.ones(len(X), dtype=int)
    for node, mod in im.get_modules().items():
        lab[node] = mod
    return lab, {"G": G}


def walktrap(X, k, s):
    import igraph as ig
    G, _ = _knn_graph(X)
    g = ig.Graph(n=len(X), edges=list(G.edges()))
    cl = g.community_walktrap(steps=4).as_clustering()
    return np.asarray(cl.membership), {"G": G}


# ============================================================== matrix factorisation

def _nmf_init(X, k):
    # NNDSVD needs k <= min(n, d); low-dimensional data (e.g. 2-D) falls back to random init
    return "nndsvda" if k <= min(X.shape) else "random"


def nmf(X, k, s):
    from sklearn.decomposition import NMF
    Xs = _scale01(X)
    m = NMF(n_components=k, init=_nmf_init(Xs, k), max_iter=1000, random_state=s)
    W = m.fit_transform(Xs)
    return W.argmax(axis=1), {"recon": m.reconstruction_err_}


def sparse_nmf(X, k, s):
    from sklearn.decomposition import NMF
    Xs = _scale01(X)
    m = NMF(n_components=k, init=_nmf_init(Xs, k), max_iter=1000, random_state=s,
            alpha_W=0.01, l1_ratio=1.0)          # L1 penalty on W -> sparse memberships
    W = m.fit_transform(Xs)
    return W.argmax(axis=1), {"recon": m.reconstruction_err_}


# ============================================================== kernel methods

def _gamma(X):
    return 1.0 / (X.shape[1] * X.var())


def kernel_kmeans(X, k, s):
    from tslearn.clustering import KernelKMeans
    m = KernelKMeans(n_clusters=k, kernel="rbf", kernel_params={"gamma": _gamma(X)},
                     n_init=5, random_state=s)
    return np.asarray(m.fit_predict(X[:, :, None])), {}


def kernel_pca_clustering(X, k, s):
    from sklearn.decomposition import KernelPCA
    from sklearn.cluster import KMeans
    Z = KernelPCA(n_components=max(2, k), kernel="rbf", gamma=_gamma(X),
                  random_state=s).fit_transform(X)
    return KMeans(k, n_init=10, random_state=s).fit_predict(Z), {}


# ============================================================== the list

NO_LIB = "No maintained Python library implementation"
IMG = "Image-only self-supervised method (needs CNN + augmentations); not applicable to tabular ClustBench data"
VAGUE = "Generic name, not one specific algorithm - needs clarification from the teacher"

S_A_N_D = ["Silhouette", "ARI", "NMI", "DBI"]
A_N_C = ["ARI", "NMI", "Cophenetic Correlation"]
N_A_ACC = ["NMI", "ARI", "ACC"]
MOD = ["Modularity", "NMI", "ARI"]
REC = ["Reconstruction Error", "NMI", "ARI"]
QT = ["Quantization Error", "Topographic Error"]

ALGORITHMS = [
    # name, family, metrics, runner or None, reason-if-None
    ("K-Means", "Centroid", S_A_N_D, kmeans_random, None),
    ("K-Means++", "Centroid", S_A_N_D, kmeans_pp, None),
    ("Mini-Batch K-Means", "Centroid", ["Silhouette", "ARI", "NMI", "Runtime"], minibatch_kmeans, None),
    ("E-Means", "Centroid", ["Silhouette", "ARI", "NMI", "Runtime"], None, NO_LIB),
    ("Bisecting K-Means", "Centroid", S_A_N_D, bisecting_kmeans, None),
    ("Elkan K-Means", "Centroid", ["Silhouette", "Runtime", "Memory"], elkan_kmeans, None),
    ("H-Means", "Centroid", ["Silhouette", "ARI", "NMI"], None, NO_LIB),
    ("K-Medoids (PAM)", "Centroid", S_A_N_D, kmedoids_pam, None),
    ("CLARA", "Centroid", ["Silhouette", "Runtime", "Memory"], clara, None),
    ("CLARANS", "Centroid", ["Silhouette", "ARI", "Runtime"], clarans, None),

    ("Fuzzy C-Means", "Fuzzy", ["FPC", "Silhouette", "Xie-Beni"], fuzzy_cmeans, None),
    ("Gustafson-Kessel", "Fuzzy", ["FPC", "Xie-Beni", "Silhouette"], None, NO_LIB),
    ("Gath-Geva", "Fuzzy", ["FPC", "Xie-Beni", "Silhouette"], None, NO_LIB),

    ("Gaussian Mixture Model", "Mixture", ["BIC", "AIC", "ARI", "NMI"], gmm, None),
    ("Bayesian Gaussian Mixture", "Mixture", ["BIC", "AIC", "ARI", "NMI"], bayesian_gmm, None),
    ("Dirichlet Process GMM", "Mixture", ["BIC", "NMI", "ARI"], dp_gmm, None),
    ("Variational GMM", "Mixture", ["ELBO", "BIC", "NMI"], variational_gmm, None),

    ("DBSCAN", "Density", ["ARI", "NMI", "Silhouette", "DBCV"], dbscan, None),
    ("HDBSCAN", "Density", ["DBCV", "ARI", "NMI", "Silhouette"], hdbscan_, None),
    ("OPTICS", "Density", ["ARI", "NMI", "Silhouette", "DBCV"], optics, None),
    ("DENCLUE", "Density", ["ARI", "NMI", "DBCV"], None, NO_LIB),
    ("Mean Shift", "Density", ["Silhouette", "ARI", "NMI"], mean_shift, None),

    ("BIRCH", "Hierarchical", ["Silhouette", "ARI", "Runtime", "Memory"], birch, None),
    ("Affinity Propagation", "Graph/Affinity", ["Silhouette", "ARI", "NMI"], affinity_propagation, None),
    ("Spectral Clustering", "Spectral", ["ARI", "NMI", "Silhouette"], spectral, None),
    ("Agglomerative Clustering", "Hierarchical", ["ARI", "NMI", "Silhouette"], agglomerative, None),
    ("Divisive Clustering", "Hierarchical", ["ARI", "NMI", "Silhouette"], divisive, None),
    ("Ward Clustering", "Hierarchical", ["Silhouette", "ARI", "DBI"], _linkage("ward"), None),
    ("Single Linkage", "Hierarchical", A_N_C, _linkage("single"), None),
    ("Complete Linkage", "Hierarchical", A_N_C, _linkage("complete"), None),
    ("Average Linkage", "Hierarchical", A_N_C, _linkage("average"), None),
    ("Weighted Linkage", "Hierarchical", A_N_C, _linkage("weighted"), None),
    ("Centroid Linkage", "Hierarchical", A_N_C, _linkage("centroid"), None),
    ("Median Linkage", "Hierarchical", A_N_C, _linkage("median"), None),

    ("SOM Clustering", "Neural/SOM", QT, som, None),
    ("Neural Gas", "Neural/SOM", QT, None, NO_LIB),
    ("Growing Neural Gas", "Neural/SOM", QT, None, NO_LIB),
    ("Growing Hierarchical SOM", "Neural/SOM", QT, None, NO_LIB),
    ("Self-Organizing Tree Algorithm", "Neural/SOM", ["Quantization Error", "Silhouette"], None, NO_LIB),
    ("Neural Network-Based Clustering", "Neural/SOM", ["ARI", "NMI", "Silhouette"], None, VAGUE),

    ("Deep Embedded Clustering (DEC)", "Deep", ["ARI", "NMI", "ACC"], _deep("DEC"), None),
    ("IDEC", "Deep", ["ARI", "NMI", "ACC"], _deep("IDEC"), None),
    ("DCEC", "Deep", ["ARI", "NMI", "ACC"], None, "Convolutional autoencoder for images; not applicable to tabular data"),
    ("DeepCluster", "Deep", ["ACC", "NMI", "ARI"], None, IMG),
    ("SwAV Clustering", "Deep", N_A_ACC, None, IMG),
    ("SCAN Clustering", "Deep", ["ACC", "NMI", "ARI"], None, IMG),
    ("VaDE", "Deep", N_A_ACC, _deep("VaDE"), None),
    ("ClusterGAN", "Deep", ["NMI", "ARI", "Silhouette"], None, NO_LIB),
    ("SpectralNet", "Deep", N_A_ACC, spectralnet, None),
    ("DKM", "Deep", N_A_ACC, _deep("DKM"), None),

    ("Louvain Clustering", "Graph", MOD, louvain, None),
    ("Leiden Clustering", "Graph", MOD, leiden, None),
    ("Markov Clustering (MCL)", "Graph", MOD, mcl, None),
    ("Chinese Whispers", "Graph", MOD, chinese_whispers_, None),
    ("Label Propagation Clustering", "Graph", MOD, label_propagation, None),
    ("Infomap", "Graph", ["Modularity", "NMI", "Conductance"], infomap_, None),
    ("Walktrap", "Graph", MOD, walktrap, None),
    ("SCAN Graph Clustering", "Graph", MOD, None, NO_LIB),
    ("Stochastic Block Model", "Graph", ["BIC", "Modularity", "ARI"], None, "Only in graph-tool (conda/C++ build, no pip package)"),

    ("Non-negative Matrix Factorization (NMF)", "Matrix Factorization", REC, nmf, None),
    ("Sparse NMF", "Matrix Factorization", REC, sparse_nmf, None),
    ("Orthogonal NMF", "Matrix Factorization", REC, None, NO_LIB),
    ("Symmetric NMF", "Matrix Factorization", REC, None, NO_LIB),

    ("Kernel K-Means", "Kernel", ["Silhouette", "ARI", "NMI"], kernel_kmeans, None),
    ("Kernel Fuzzy C-Means", "Kernel", ["FPC", "Xie-Beni", "Silhouette"], None, NO_LIB),
    ("Kernel Spectral Clustering", "Kernel", ["ARI", "NMI", "Silhouette"], None, NO_LIB),
    ("Kernel PCA Clustering", "Kernel", ["Silhouette", "ARI", "NMI"], kernel_pca_clustering, None),
    ("Affinity Matrix Clustering", "Kernel", ["Silhouette", "NMI", "ARI"], None, VAGUE),
    ("Correlation Clustering", "Other", ["Disagreement Cost", "ARI", "NMI"], None, NO_LIB),

    ("ROCK", "Hierarchical", ["ARI", "NMI", "Silhouette"], rock, None),
    ("CURE", "Hierarchical", ["ARI", "NMI", "Runtime"], cure, None),
    ("CHAMELEON", "Hierarchical", ["ARI", "NMI", "Silhouette"], None, NO_LIB),
    ("SNN Clustering", "Density", ["ARI", "NMI", "Silhouette"], None, NO_LIB),
    ("Jarvis-Patrick Clustering", "Density", ["ARI", "NMI", "Silhouette"], None, NO_LIB),

    ("SUBCLU", "Subspace", ["ARI", "NMI", "DBCV"], None, "Only in ELKI (Java); no Python library"),
    ("CLIQUE", "Subspace/Grid", ["ARI", "NMI", "F1"], clique, None),
    ("PROCLUS", "Subspace", ["ARI", "NMI", "Silhouette"], None, NO_LIB),
    ("ORCLUS", "Subspace", ["ARI", "NMI", "Silhouette"], None, NO_LIB),
    ("COSA", "Subspace", ["ARI", "NMI", "Silhouette"], None, NO_LIB),
    ("WaveCluster", "Grid", ["ARI", "NMI", "F1"], None, NO_LIB),
    ("OptiGrid", "Grid", ["ARI", "NMI", "F1"], None, NO_LIB),
    ("STING", "Grid", ["ARI", "NMI", "Runtime"], None, NO_LIB),

    ("Density Peaks Clustering (DPC)", "Density", ["ARI", "NMI", "Silhouette"], dpc, None),
    ("Fast Density Peaks Clustering", "Density", ["ARI", "NMI", "Runtime"], None, NO_LIB),
    ("FINCH", "Hierarchical", ["ARI", "NMI", "ACC"], finch_, None),
    ("ROCK++", "Hierarchical", ["ARI", "NMI", "Silhouette"], None, NO_LIB),
    ("Robust Continuous Clustering", "Other", ["ARI", "NMI", "Silhouette"], None, NO_LIB),
    ("Consensus Clustering", "Ensemble", ["ARI", "NMI", "Stability"], None, NO_LIB),
]

# Removed as duplicates of entries above (teacher's list):
DUPLICATES_REMOVED = {
    "Balanced Iterative Reducing and Clustering using Hierarchies": "BIRCH",
    "CLIQUE Grid Clustering": "CLIQUE",
    "Leidenalg": "Leiden Clustering",
}

BY_NAME = {a[0]: a for a in ALGORITHMS}
