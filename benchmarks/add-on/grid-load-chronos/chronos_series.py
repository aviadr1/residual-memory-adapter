"""Exploratory comparison with the previous eight development streams."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from chronos_replay import replay

# The eight series, their features and their saved losses belong to a sibling study.
EIGHT = Path(__file__).resolve().parents[1] / "eight-series"
sys.path.insert(0, str(EIGHT))

from forecast import SEEDS, SOURCES, design, fit, load  # noqa: E402
from report import ARMS  # noqa: E402


def prepare(cache):
    contexts = {}
    for name, spec in SOURCES.items():
        h = spec["batch"]
        series = load(name, cache)
        x, y = design(series, h)
        initial = len(y) // (2 * h) * h
        width = min(1024, initial + 56)
        history = np.lib.stride_tricks.sliding_window_view(series.to_numpy(), width)
        contexts[f"{name}_{h}"] = history[56+initial-width:56+len(y)-width:h, None, :].astype("f4")
    np.savez_compressed(cache / "series-contexts.npz", **contexts)


def evaluate(cache):
    old = pd.read_csv(EIGHT / "results/losses.csv.gz")
    records = []
    with np.load(cache / "series-base.npz") as forecasts:
        for name, spec in SOURCES.items():
            h = spec["batch"]
            x, y = design(load(name, cache), h)
            initial = len(y) // (2 * h) * h
            actual = y[initial:].reshape(-1, h)
            base = forecasts[f"{name}_{h}"].astype(float)
            for seed in SEEDS:
                tree = []
                for i, start in enumerate(range(initial, len(y), h)):
                    if i % 10 == 0:
                        model = fit(x[:start], y[:start], seed)
                    tree.append(model.predict(x[start:start+h], num_threads=1))
                group = old[(old.stream == name) & (old.seed == seed)].sort_values("origin")
                np.testing.assert_allclose(group.all_history, np.mean((tree - actual)**2, axis=1),
                                           rtol=1e-9, atol=1e-9)
                preds = {k: np.stack([p[-1] for p, _ in replay(b, actual)])
                         for k, b in [("tree_plus", np.stack(tree)), ("chronos_plus", base)]}
                for i, date in enumerate(group.origin):
                    scores = {k: float(np.mean((v[i] - actual[i])**2))
                              for k, v in dict(chronos=base, **preds).items()}
                    records.append(dict(stream=name, seed=seed, origin=date, **scores))
    return pd.DataFrame(records)


def report(losses):
    old = pd.read_csv(EIGHT / "results/losses.csv.gz")
    frame = old.merge(losses, on=["stream", "seed", "origin"], validate="1:1")
    if len(frame) != len(old) or len(frame) != len(losses):
        raise ValueError("Incomplete pairs")
    rmse = np.sqrt(frame.groupby("stream").mean(numeric_only=True).drop(columns="seed"))
    rmse["best_old_control"] = rmse[sorted(ARMS - {"small", "full"})].min(axis=1)
    return rmse[["best_old_control", "all_history", "tree_plus", "chronos", "chronos_plus"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    if args.prepare:
        prepare(args.cache)
    else:
        with threadpool_limits(limits=1):
            frame = evaluate(args.cache)
        scores = report(frame)
        args.out.mkdir(exist_ok=True, parents=True)
        frame.to_csv(args.out / "chronos-series-losses.csv.gz", index=False)
        (args.out / "chronos-series-results.json").write_text(
            json.dumps(scores.to_dict("index"), indent=2, allow_nan=False) + "\n")
        print(scores.to_string())
