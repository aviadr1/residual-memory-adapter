"""Exploratory transfer of the same local correction to logistic classifiers."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from encode import MODELS, data
from kernel_check import local_correction, scale
from run import SEEDS, support
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


def score(train, y, query, fit, folds, seed, name, truth):
    start = perf_counter()
    target = np.eye(y.max() + 1)[y]
    oof = np.zeros_like(target)
    for keep, hold in folds:
        oof[hold] = fit(keep)(train[hold])
    a = scale(oof, y)
    residual = target - softmax(a * oof, axis=1)
    head = fit(np.arange(len(y)))
    ready = perf_counter()
    logits = a * head(query)
    base = softmax(logits, axis=1)
    predicted = perf_counter()
    local = local_correction(query, train, residual, logits)[0]
    done = perf_counter()
    counts = np.bincount(truth)
    frame = pd.DataFrame(
        {"model": name, "seed": seed, "label": np.arange(len(counts)), "n": counts}
    )
    for arm, p in (("base", base), ("local", local)):
        frame[arm] = np.bincount(
            truth[p.argmax(axis=1) == truth], minlength=len(counts)
        )
        nll = -np.log(p[np.arange(len(truth)), truth].clip(1e-15))
        frame[arm + "_nll"] = np.bincount(truth, weights=nll)
    print(name, seed, frame.base.sum(), frame.local.sum(), flush=True)
    return frame, {
        "model": name,
        "seed": seed,
        "scale": a,
        "setup": ready - start,
        "predict": predicted - ready,
        "correction": done - predicted,
    }


def banking(cache, model):
    labels, train, test = data(cache)
    with np.load(cache / f"{model}.npz") as d:
        _, pool, query = np.split(
            d["features"].astype(float), [len(labels), len(labels) + len(train)]
        )
    truth = np.array([labels.index(k) for k in test.category])
    y = np.tile(np.arange(len(labels)), 10)
    for seed in SEEDS:
        x = pool[support(labels, train, seed)].reshape(len(y), -1)

        def fit(rows, x=x):
            model = LogisticRegression(C=10, max_iter=1000)
            return model.fit(x[rows], y[rows]).decision_function

        folds = StratifiedKFold(5).split(x, y)
        yield score(x, y, query, fit, folds, seed, model, truth)


def vision(path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision_transfer"))
    from score import fit as vision_fit

    with np.load(path) as d:
        info = json.loads(d["info"].item())
        x, z, y = d["features"].astype(float), d["logits"].astype(float), d["y"]
        order = np.random.default_rng(42).permutation(len(y))
        train, y, query = x[order], y[order], x[len(order) :]

        def fit(rows):
            predict, _ = vision_fit(
                "logistic", train[rows], z[order[rows]], y[rows], info["scale"]
            )
            return lambda u: np.log(predict(u, None).clip(1e-15))

        folds = StratifiedKFold(5).split(train, y)
        return score(train, y, query, fit, folds, 42, "siglip", d["test_y"])


def summarize(frame):
    result = {}
    for name, group in frame.groupby("model"):
        seeds, k = ([42], 19) if name == "siglip" else (list(SEEDS), 77)
        expected = pd.MultiIndex.from_product([seeds, range(k)])
        table = group.set_index(["seed", "label"])
        if not table.index.is_unique or not table.index.sort_values().equals(expected):
            raise ValueError("Incomplete logistic scores")
        means = group.groupby("label").mean(numeric_only=True)
        n = means.n.sum()
        draws = np.random.default_rng(42).integers(k, size=(10000, k))
        delta = (means.local - means.base).to_numpy()
        gains = 100 * delta[draws].sum(axis=1) / means.n.to_numpy()[draws].sum(axis=1)
        result[name] = {
            "base_pct": 100 * means.base.sum() / n,
            "local_pct": 100 * means.local.sum() / n,
            "base_nll": means.base_nll.sum() / n,
            "local_nll": means.local_nll.sum() / n,
            "gain_pp": 100 * delta.sum() / n,
            "ci95_pp": np.quantile(gains, [0.025, 0.975]).tolist(),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("vision", type=Path)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        records = [vision(args.vision)]
        for name in MODELS:
            records.extend(banking(args.cache, name))
    rows, times = zip(*records)
    frame = pd.concat(rows)
    frame.to_csv(args.out / "logistic-losses.csv.gz", index=False)
    pd.DataFrame(times).to_csv(args.out / "logistic-timing.csv", index=False)
    output = json.dumps(summarize(frame), indent=2, allow_nan=False)
    (args.out / "logistic-results.json").write_text(output + "\n")
    print(output)
