"""
Run the clustering benchmark on ClustBench datasets.

    python run_benchmark.py            # full run (resumes automatically)
    python run_benchmark.py --quick    # 3 small datasets, to check everything works
    python run_benchmark.py --list     # show which algorithms run / are missing
    python run_benchmark.py --fast     # shorter time limit, smaller datasets, fewer epochs
    python run_benchmark.py --workers 6

Every (algorithm, dataset) pair runs in its own process with a time limit, and
its row is appended to results/results.csv straight away - if the run stops,
just start it again and it continues where it left off.
"""
import os
# one thread per worker process: workers run in parallel, and runtimes stay comparable
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
import warnings

import numpy as np

import config
import data
from algorithms import ALGORITHMS, BY_NAME, DUPLICATES_REMOVED
from metrics import METRICS

ALL_METRICS = list(METRICS.keys()) + ["Runtime", "Memory"]
BASE_COLS = ["battery", "dataset", "n", "d", "k_true", "algorithm", "family", "status",
             "k_pred", "n_noise", "ARI_common", "error"]
COLUMNS = BASE_COLS + ALL_METRICS


# ------------------------------------------------------------------ child process
def _warm_up(fn, X, k, seed):
    """Run once on a tiny subset so library imports / JIT are excluded from Runtime
    and Memory. Deep models only import their libraries (training twice is too slow)."""
    if fn.__name__.startswith("deep_") or fn.__name__ == "spectralnet":
        import torch  # noqa: F401
        try:
            import clustpy.deep, spectralnet  # noqa: F401
        except ImportError:
            pass
        return
    m = min(len(X), max(40, 4 * k))
    idx = np.random.RandomState(0).choice(len(X), m, replace=False)
    try:
        fn(X[idx], min(k, m - 1), seed)
    except ImportError:
        raise
    except Exception:
        pass


def _worker(alg_name, X, refs, k, seed, q):
    warnings.filterwarnings("ignore")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import tracemalloc
    from metrics import METRICS as M, ari

    name, family, metric_list, fn, _ = BY_NAME[alg_name]
    out = {}
    try:
        _warm_up(fn, X, k, seed)             # imports + first-call overhead not timed
        tracemalloc.start()
        t0 = time.perf_counter()
        labels, extra = fn(X, k, seed)
        out["Runtime"] = time.perf_counter() - t0
        out["Memory"] = tracemalloc.get_traced_memory()[1] / 2**20       # peak MB
        tracemalloc.stop()

        labels = np.asarray(labels, dtype=int).ravel()
        if len(labels) != len(X):
            raise RuntimeError(f"algorithm returned {len(labels)} labels for {len(X)} points")
        ctx = {"X": X, "pred": labels, "refs": refs, "k": k, "extra": extra}
        out["k_pred"] = int(len(np.unique(labels[labels >= 0])))
        out["n_noise"] = int((labels < 0).sum())
        if config.ADD_COMMON_SCORE:
            out["ARI_common"] = ari(ctx)
        for m in metric_list:
            if m in M:
                try:
                    out[m] = M[m](ctx)
                except Exception as e:                       # one metric failing
                    out[m] = np.nan                          # must not lose the run
                    out.setdefault("error", f"{m}: {type(e).__name__}: {e}"[:200])
        out["status"] = "ok"
    except ImportError as e:
        out = {"status": "library_missing", "error": str(e)[:200]}
    except Exception as e:
        out = {"status": "error", "error": f"{type(e).__name__}: {e}"[:300]}
        if os.environ.get("BENCH_DEBUG"):
            traceback.print_exc()
    q.put(out)


def start_job(job):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(job["alg"], job["X"], job["refs"], job["k"], config.SEED, q))
    p.start()
    job.update(proc=p, q=q, t0=time.time())
    return job


def poll_job(job):
    """Return the result dict if the job finished / timed out / crashed, else None."""
    try:
        return job["q"].get_nowait()
    except Exception:
        pass
    p = job["proc"]
    if time.time() - job["t0"] > config.TIME_LIMIT_SEC:
        p.terminate()
        return {"status": "timeout", "error": f"> {config.TIME_LIMIT_SEC}s"}
    if not p.is_alive():
        try:
            return job["q"].get(timeout=2)
        except Exception:
            return {"status": "crashed", "error": f"process exit code {p.exitcode}"}
    return None


# ------------------------------------------------------------------ main loop
def write_catalog():
    cat = {
        "algorithms": [
            {"name": n, "family": f, "metrics": m, "runnable": fn is not None, "reason": r}
            for n, f, m, fn, r in ALGORITHMS
        ],
        "duplicates_removed": DUPLICATES_REMOVED,
        "config": {"batteries": config.BATTERIES, "max_n": config.MAX_N,
                   "time_limit_sec": config.TIME_LIMIT_SEC, "seed": config.SEED},
    }
    path = config.RESULTS_CSV.parent / "catalog.json"
    path.write_text(json.dumps(cat, indent=2))


def done_pairs():
    if not config.RESULTS_CSV.exists():
        return set()
    with open(config.RESULTS_CSV, newline="") as f:
        return {(r["battery"] + "/" + r["dataset"], r["algorithm"]) for r in csv.DictReader(f)}


def append_row(row):
    new = not config.RESULTS_CSV.exists()
    with open(config.RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 small datasets only")
    ap.add_argument("--list", action="store_true", help="list algorithms and exit")
    ap.add_argument("--algorithms", nargs="*", help="run only these algorithm names")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2),
                    help="parallel runs (default: CPU cores - 2)")
    ap.add_argument("--shard", type=int, default=0, help="this shard's index (0-based)")
    ap.add_argument("--num-shards", type=int, default=1, help="total number of shards")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--time-limit", type=int, default=None, help="override TIME_LIMIT_SEC")
    ap.add_argument("--fast", action="store_true",
                    help="time limit 120 s, datasets up to 2500 points, 30 deep epochs")
    args = ap.parse_args()
    if args.time_limit:
        config.TIME_LIMIT_SEC = args.time_limit
    if args.fast:
        os.environ["BENCH_FAST"] = "1"          # inherited by worker processes
        config.TIME_LIMIT_SEC, config.MAX_N = 120, 2500
        config.DEEP_PRETRAIN_EPOCHS = config.DEEP_CLUSTER_EPOCHS = 30

    runnable = [a for a in ALGORITHMS if a[3] is not None]
    if args.list:
        print(f"{len(ALGORITHMS)} algorithms after removing {len(DUPLICATES_REMOVED)} duplicates")
        print(f"  run     : {len(runnable)}")
        print(f"  not run : {len(ALGORITHMS) - len(runnable)}\n")
        for n, f, m, fn, r in ALGORITHMS:
            print(f"  [{'RUN ' if fn else 'SKIP'}] {n:42s} {f:20s} {'' if fn else r}")
        return

    if args.quick:
        config.ONLY_DATASETS = ["wut/x2", "graves/dense", "fcps/hepta"]
    only = args.algorithms or config.ONLY_ALGORITHMS
    if only:
        runnable = [a for a in runnable if a[0] in only]

    config.RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_catalog()
    done = done_pairs()

    # build the job list (data loaded lazily, one dataset at a time in memory per job)
    jobs = []
    for battery, dname in data.list_datasets():
        X, refs, k = data.load(battery, dname)
        key = f"{battery}/{dname}"
        if len(X) > config.MAX_N:
            print(f"[skip] {key}: n={len(X)} > MAX_N={config.MAX_N}")
            continue
        for name, family, metric_list, fn, _ in runnable:
            if (key, name) not in done:
                jobs.append({"battery": battery, "dataset": dname, "key": key, "alg": name,
                             "family": family, "X": X, "refs": refs, "k": k})
    # slow algorithms first, so they do not all pile up at the end
    slow = {"CLARANS", "ROCK", "Kernel K-Means", "SpectralNet", "Affinity Propagation",
            "Deep Embedded Clustering (DEC)", "IDEC", "VaDE", "DKM", "Divisive Clustering"}
    jobs.sort(key=lambda j: (j["alg"] not in slow, -len(j["X"]), j["key"], j["alg"]))
    if args.num_shards > 1:                 # GitHub Actions: this machine does every Nth run
        jobs = jobs[args.shard::args.num_shards]   # slow runs end up spread over all shards

    workers = max(1, args.workers)
    total, finished, running = len(jobs), 0, []
    print(f"{total} runs to do · {workers} parallel workers · time limit {config.TIME_LIMIT_SEC}s per run")
    t_start = time.time()
    while jobs or running:
        while jobs and len(running) < workers:
            running.append(start_job(jobs.pop(0)))
        still = []
        for job in running:
            res = poll_job(job)
            if res is None:
                still.append(job)
                continue
            job["proc"].join(5)
            X = job["X"]
            row = {"battery": job["battery"], "dataset": job["dataset"], "n": len(X), "d": X.shape[1],
                   "k_true": job["k"], "algorithm": job["alg"], "family": job["family"], **res}
            append_row(row)
            finished += 1
            score = res.get("ARI_common")
            score = f"ARI={score:.3f}" if isinstance(score, float) and np.isfinite(score) else ""
            el = (time.time() - t_start) / 60
            eta = el / finished * (total - finished)
            print(f"[{finished}/{total}] {el:6.1f} min (~{eta:5.0f} min left)  {job['key']:22s} "
                  f"{job['alg']:40s} {res['status']:8s} {score}", flush=True)
        running = still
        time.sleep(0.2)

    print(f"\nDone. Results: {config.RESULTS_CSV}")
    if not args.no_dashboard:
        import make_dashboard
        make_dashboard.main()


if __name__ == "__main__":
    mp.freeze_support()
    main()
