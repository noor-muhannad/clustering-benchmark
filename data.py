"""
Download + load ClustBench datasets (Gagolewski, SoftwareX 2022).
"""
import io
import shutil
import subprocess
import urllib.request
import zipfile

import numpy as np
import clustbench

import config


def ensure_data():
    """Fetch the clustering-data-v1 repository once (git clone, zip fallback)."""
    if (config.DATA_DIR / "wut").exists():
        return
    config.DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    print("[data] downloading ClustBench datasets (one time only) ...")
    if shutil.which("git"):
        try:
            subprocess.run(
                ["git", "clone", "-q", "--depth", "1", "--branch", config.DATA_TAG,
                 config.DATA_REPO, str(config.DATA_DIR)],
                check=True,
            )
            return
        except subprocess.CalledProcessError:
            shutil.rmtree(config.DATA_DIR, ignore_errors=True)
    with urllib.request.urlopen(config.DATA_ZIP) as r:
        zf = zipfile.ZipFile(io.BytesIO(r.read()))
    tmp = config.DATA_DIR.parent / "_unzip"
    zf.extractall(tmp)
    inner = next(tmp.iterdir())
    shutil.move(str(inner), str(config.DATA_DIR))
    shutil.rmtree(tmp, ignore_errors=True)


def list_datasets():
    """Return [(battery, name)] that pass the config filters."""
    ensure_data()
    path = str(config.DATA_DIR)
    out = []
    for b in config.BATTERIES:
        for n in clustbench.get_dataset_names(b, path=path):
            key = f"{b}/{n}"
            if config.ONLY_DATASETS and key not in config.ONLY_DATASETS:
                continue
            out.append((b, n))
    return out


def load(battery, name):
    """Load one dataset. Returns X (float64), list of reference label vectors, k."""
    d = clustbench.load_dataset(battery, name, path=str(config.DATA_DIR))
    X = np.asarray(d.data, dtype=np.float64)
    # jitter-free de-duplication is not applied (ClustBench uses raw data);
    # only remove constant columns, which break several algorithms.
    keep = X.std(axis=0) > 0
    X = X[:, keep]
    labels = [np.asarray(l, dtype=int) for l in d.labels]
    k = int(d.n_clusters[0])       # primary reference partition (labels0)
    return X, labels, k
