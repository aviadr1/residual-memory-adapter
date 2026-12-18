"""Fit a compact and larger CatBoost on the two TabReD duration datasets."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from time import perf_counter, process_time
import urllib.request

from catboost import CatBoostRegressor
import numpy as np

DIGESTS = {
    "cooking-time": "ff7fb7f5be7101019164ec190831766997c28b00aefb4b902050099948435d95",
    "delivery-eta": "097b1272e45de3a723f66d7b0d5c0a397b53a773cd5a781b8f094bfb753d5362",
}
BUDGETS = {"compact": (400, 0.10), "larger": (1600, 0.035)}
SEEDS = (0, 1, 2)


def fetch(cache, name):
    archive = cache / f"{name}.tabred"
    if not archive.exists():
        url = "https://www.kaggle.com/api/v1/datasets/download/irubachev/tabred/preprocessed%2F"
        with urllib.request.urlopen(url + archive.name, timeout=180) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != DIGESTS[name]:
            raise ValueError(f"Unexpected TabReD download for {name}")
        archive.write_bytes(payload)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected archive checksum for {name}")
    with tarfile.open(archive) as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(".npy"):
                tar.extract(member, cache, filter="data")


def load(root):
    def read(key):
        return np.load(root / f"{key}.npy", allow_pickle=False)

    train, val, test = [read("splits/default/" + key) for key in ("train", "val", "test")]
    rows = np.concatenate((train, val, test))
    times = read("x_meta")[rows, 0].astype("datetime64[us]")
    if not np.array_equal(rows, np.arange(len(rows))) or np.any(times[1:] < times[:-1]):
        raise ValueError("Expected a chronological prefix of the archive")
    x = np.column_stack([read(k)[rows] for k in ("x_num", "x_bin", "x_cat")]).astype("f4")
    for col in x.T:
        missing = np.isnan(col)
        if missing.any():
            observed = col[train][~missing[train]]
            col[missing] = np.median(observed) if len(observed) else 0
    return x, read("y")[rows].astype(float), times, train, val, test


def fit(root, size, seed, x, y):
    stem = root / f"{size}-{seed}"
    iterations, rate = BUDGETS[size]
    model = CatBoostRegressor(iterations=iterations, depth=8, learning_rate=rate,
                              random_seed=seed, thread_count=8, allow_writing_files=False,
                              verbose=False)
    start, cpu = perf_counter(), process_time()
    model.fit(x, y)
    stats = dict(seconds=perf_counter() - start, cpu_seconds=process_time() - cpu,
                 trees=model.tree_count_)
    model.save_model(str(stem.with_suffix(".cbm")))
    stats["model_bytes"] = stem.with_suffix(".cbm").stat().st_size
    stem.with_suffix(".json").write_text(json.dumps(stats))
    print(root.name, size, seed, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    for name in DIGESTS:
        fetch(args.cache, name)
    for seed in SEEDS:
        for name in DIGESTS:
            x, y, _, train, _, _ = load(args.cache / name)
            for size in BUDGETS:
                fit(args.cache / name, size, seed, x[train], y[train])
