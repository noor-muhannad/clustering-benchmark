"""
Benchmark configuration — edit this file to change what runs.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- data
DATA_DIR = ROOT / "data" / "clustering-data-v1"
DATA_REPO = "https://github.com/gagolews/clustering-data-v1.git"
DATA_ZIP = "https://github.com/gagolews/clustering-data-v1/archive/refs/tags/v1.1.0.zip"
DATA_TAG = "v1.1.0"

# ClustBench batteries to use. g2mg / h2mg (144 synthetic Gaussian sets) and
# mnist (70k points) are off by default because they multiply the run time.
BATTERIES = ["wut", "graves", "fcps", "sipu", "uci", "other"]

# Skip datasets larger than this (O(n^2) algorithms would never finish).
MAX_N = 5000

# Set to a list of "battery/dataset" names to run only those (e.g. for a quick test).
ONLY_DATASETS = None          # e.g. ["wut/x2", "graves/dense", "fcps/hepta"]

# ---------------------------------------------------------------- run
TIME_LIMIT_SEC = 300          # per (algorithm, dataset); killed after this
SEED = 42
RESULTS_CSV = ROOT / "results" / "results.csv"
DASHBOARD_HTML = ROOT / "results" / "dashboard.html"

# Deep models (DEC, IDEC, VaDE, DKM) — reduced epochs so a CPU run is feasible.
DEEP_PRETRAIN_EPOCHS = 50
DEEP_CLUSTER_EPOCHS = 50

# Common score added to every algorithm (besides the teacher's listed metrics),
# so all algorithms can be ranked on one scale. ClustBench methodology:
# noise points in the reference are ignored, max over reference partitions.
ADD_COMMON_SCORE = True

# Run only some algorithms (names as in algorithms.py), or None for all.
ONLY_ALGORITHMS = None

# --fast preset (set by run_benchmark.py --fast; read again in each worker process)
import os as _os
if _os.environ.get("BENCH_FAST") == "1":
    TIME_LIMIT_SEC, MAX_N = 120, 2500
    DEEP_PRETRAIN_EPOCHS = DEEP_CLUSTER_EPOCHS = 30
