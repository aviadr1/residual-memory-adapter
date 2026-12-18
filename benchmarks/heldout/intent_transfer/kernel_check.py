"""Exploratory follow-up after seeing the stronger direct kernel baseline."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from encode import MODELS, data
from run import SEEDS, kernel, ridge, support
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from residual_memory_adapter import RepresentationAdapter


def fold_logits(x):
    """Leave one shot from each class out together. No self-predictions."""
    n, c, dim = x.shape
    target = np.tile(np.eye(c), (n - 1, 1))
    folds = []
    for i, hold in enumerate(x):
        rest = np.delete(x, i, axis=0).reshape(-1, dim)
        folds.append(kernel(hold, rest) @ ridge(rest, target))
    return np.vstack(folds)


def scale(scores, labels):
    def loss(a):
        return np.mean(
            logsumexp(a * scores, axis=1) - a * scores[np.arange(len(labels)), labels]
        )

    return minimize_scalar(loss, bounds=(0.1, 100.0), method="bounded").x


def local_correction(query, train, residuals, scores):
    """Return corrected probabilities and the same weights for a voting control."""
    w = 25 * (query @ train.T)
    w = np.exp(w - w.max(axis=1, keepdims=True))
    den = 1 + w.sum(axis=1, keepdims=True)
    return softmax(scores + 5 * ((w @ residuals) / den), axis=1), w, den


def evaluate(cache, name):
    labels, train, test = data(cache)
    with np.load(cache / f"{name}.npz") as encoded:
        titles, pool, query = np.split(
            encoded["features"].astype(float), [len(labels), len(train) + len(labels)]
        )
    truth = np.array([labels.index(k) for k in test.category])
    records, times = [], []
    c = len(titles)
    for seed in SEEDS:
        x = pool[support(labels, train, seed)]
        y = np.tile(np.arange(c), len(x))
        flat = x.reshape(len(y), -1)
        one_hot = np.eye(c)[y]
        start = perf_counter()
        weights = ridge(flat, one_hot)
        oof = fold_logits(x)
        a = scale(oof, y)
        oof *= a
        mid = perf_counter()
        scores = a * (kernel(query, flat) @ weights)
        predictions = {"calibrated": softmax(scores, axis=1)}
        costs = {"calibrated": (mid - start, perf_counter() - mid)}

        # Cheap approximation: predict a local correction from a weighted
        # average of out-of-fold errors with one unit of prior mass.
        start = perf_counter()
        residual = one_hot - softmax(oof, axis=1)
        mid = perf_counter()
        predictions["local"] = local_correction(query, flat, residual, scores)[0]
        costs["local"] = (mid - start, perf_counter() - mid)

        start = perf_counter()
        model = RepresentationAdapter(
            task="multiclass", n_classes=c, window_size=len(y)
        )
        model.update(flat, oof, y, t=0.0, update_meta=False)
        mid = perf_counter()
        predictions["kernel_rma"] = np.vstack(
            [
                model.predict_proba(query[i : i + 128], scores[i : i + 128], t=0.0)
                for i in range(0, len(query), 128)
            ]
        )
        costs["kernel_rma"] = (mid - start, perf_counter() - mid)

        for arm, p in predictions.items():
            hits = p.argmax(axis=1) == truth
            nll = -np.log(p[np.arange(len(truth)), truth].clip(1e-15))
            for i in range(c):
                mask = truth == i
                records.append(
                    {
                        "model": name,
                        "seed": seed,
                        "arm": arm,
                        "intent": i,
                        "n": mask.sum(),
                        "hits": hits[mask].sum(),
                        "nll": nll[mask].sum(),
                    }
                )
            times.append(
                {
                    "model": name,
                    "seed": seed,
                    "arm": arm,
                    "setup": costs[arm][0],
                    "inference": costs[arm][1],
                    "scale": a,
                }
            )
            print(
                name, seed, arm, round(hits.mean(), 4), round(nll.mean(), 3), flush=True
            )
    return pd.DataFrame(records), pd.DataFrame(times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        for model in MODELS:
            losses, timing = evaluate(args.cache, model)
            losses.to_csv(args.out / f"{model}-check.csv.gz", index=False)
            timing.to_csv(args.out / f"{model}-check-timing.csv", index=False)
