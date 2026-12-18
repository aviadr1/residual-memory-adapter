"""Load two TabReD archives and tune LightGBM without using test outcomes."""

import hashlib
import io
import json
import os
import tarfile
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, process_time

THREADS = 6
os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import itertools

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
URL = "https://www.kaggle.com/api/v1/datasets/download/irubachev/tabred/preprocessed%2F"
TASKS = {
    "ecom-offers": (
        "de7f96400b9006eab4bfa4318993506aa667c0508da32a5e00b912b2bc702bc9",
        "2013-04-23",
    ),
    "homesite-insurance": (
        "9c94a9ba8a2dc68221c97d45273076714ad308b5e556ac59fd52117e1ea17d75",
        "2015-03-01",
    ),
}
GRID = [(15, 0.05, 100, 5), (31, 0.05, 50, 3), (63, 0.06, 50, 3), (127, 0.05, 100, 10)]
SEEDS = (0, 1, 2)


@contextmanager
def timed(report, key):
    wall, cpu = perf_counter(), process_time()
    yield
    report[key] = {"wall_s": perf_counter() - wall, "cpu_s": process_time() - cpu}


def load(name):
    checksum, cutoff = TASKS[name]
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (name + ".tabred")
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(URL + path.name, timeout=180) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Archive checksum mismatch for {name}")
    if not path.exists():
        path.write_bytes(data)
    # Read arrays directly, never extract archive members to disk.
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:

        def array(key):
            f = tar.extractfile(f"{name}/{key}.npy")
            return np.load(io.BytesIO(f.read()), allow_pickle=False)

        tr, val, test = (array("splits/default/" + k) for k in ("train", "val", "test"))
        meta, y = array("x_meta"), array("y")
        parts = [array("x_num"), array("x_bin")]
        cats = []
        if name == "homesite-insurance":
            first = sum(a.shape[1] for a in parts)
            parts.append(array("x_cat"))
            cats = list(range(first, first + parts[-1].shape[1]))
            days = meta[:, 0].astype("datetime64[us]").astype("datetime64[D]")
        else:
            days = meta[:, 0].astype("datetime64[D]")
            if len(np.unique(meta[:, 1])) != len(y):
                raise ValueError("Repeated retail identifier")
    tune, cal = (
        val[days[val] < np.datetime64(cutoff)],
        val[days[val] >= np.datetime64(cutoff)],
    )
    splits = tr, tune, cal, test
    if (
        not np.array_equal(np.concatenate(splits), np.arange(len(y)))
        or np.any(days[:-1] > days[1:])
        or any(days[a[-1]] >= days[b[0]] for a, b in itertools.pairwise(splits))
    ):
        raise ValueError(
            "Expected disjoint chronological date ranges covering all rows"
        )
    return np.column_stack(parts).astype("f4"), y, days, cats, splits


def train(x, y, cats, rows, candidate, seed, rounds, tune=None):
    leaves, rate, minimum, l2 = GRID[candidate]
    params = {
        "objective": "binary",
        "metric": "auc",
        "num_threads": THREADS,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
        "seed": seed,
        "num_leaves": leaves,
        "learning_rate": rate,
        "min_data_in_leaf": minimum,
        "lambda_l2": l2,
        "feature_fraction": 0.8,
    }
    data = lgb.Dataset(x[rows], y[rows], categorical_feature=cats)
    options = {}
    if tune is not None:
        options = {
            "valid_sets": [data.create_valid(x[tune], label=y[tune])],
            "callbacks": [lgb.early_stopping(80, verbose=False)],
        }
    return lgb.train(params, data, num_boost_round=rounds, **options)


def fit(name):
    x, y, _, cats, (tr, tune, cal, _) = load(name)
    trials = []
    best = None
    for i in range(len(GRID)):
        trial = {"candidate": i}
        with timed(trial, "fit"):
            model = train(x, y, cats, tr, i, 0, 1200, tune)
        trial.update(auc=model.best_score["valid_0"]["auc"], trees=model.best_iteration)
        trials.append(trial)
        print(name, trial, flush=True)
        if best is None or trial["auc"] > best["auc"]:
            best = trial
            model.save_model(str(CACHE / f"{name}-base-0.txt"))
    runs = []
    for seed in SEEDS:
        run = {"seed": seed}
        for kind, rows in (("base", tr), ("refit", np.concatenate((tr, tune, cal)))):
            if seed == 0 and kind == "base":
                run[kind] = best["fit"]
                continue
            with timed(run, kind):
                model = train(x, y, cats, rows, best["candidate"], seed, best["trees"])
            model.save_model(str(CACHE / f"{name}-{kind}-{seed}.txt"))
        runs.append(run)
        print(name, run, flush=True)
    report = {"trials": trials, "winner": best["candidate"], "runs": runs}
    (CACHE / f"{name}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    for task in TASKS:
        fit(task)
