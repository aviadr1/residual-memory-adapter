"""Few-shot support routing with frozen embeddings. See protocol.md."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from encode import MODELS, data
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from residual_memory_adapter import RepresentationAdapter

SEEDS = range(42, 47)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def support(labels, train, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(train.category.values == label) for label in labels]
    return np.stack([rng.choice(rows, 10, replace=False) for rows in groups], axis=1)


def prototypes(x, names):
    """x has (shots, classes, features), in fixed class order."""
    center = x.mean(axis=(0, 1))
    means = unit(x.mean(axis=0) - center)
    titles = unit(names - center)
    return center, means, titles


def logits(params, query):
    center, means, titles = params
    z = unit(query - center)
    base = 30 * (z @ means.T)
    title = 30 * (z @ titles.T)
    return {"base": base, "names": title, "mixed": 0.75 * base + 0.25 * title}


def crossfit(x, names):
    rows = [
        logits(prototypes(np.delete(x, i, axis=0), names), fold)
        for i, fold in enumerate(x)
    ]
    return {k: np.concatenate([r[k] for r in rows]) for k in ("base", "mixed")}


def kernel(a, b):
    cos = a @ b.T
    return cos + cos**2


def ridge(x, targets):
    k = kernel(x, x)
    k.flat[:: len(x) + 1] += 0.5
    return solve(k, targets, assume_a="pos")


def predict(x, names, test):
    """No test labels available here. Times for corrections are incremental."""
    n, c, dim = x.shape
    labels = np.tile(np.arange(c), n)
    targets = np.eye(c)[labels]
    train = x.reshape(-1, dim)
    t = perf_counter()
    params = prototypes(x, names)
    mid = perf_counter()
    scores = logits(params, test)
    probs = {name: softmax(pred, axis=1) for name, pred in scores.items()}
    stop = perf_counter()
    for name, p in probs.items():
        yield name, p, mid - t, stop - mid

    t = perf_counter()
    nearest = (test @ train.T).reshape(len(test), n, c).max(axis=1)
    p = softmax(30 * nearest, axis=1)
    yield "nearest", p, 0.0, perf_counter() - t

    t = perf_counter()
    logistic = LogisticRegression(C=10, max_iter=1000).fit(train, labels)
    mid = perf_counter()
    p = logistic.predict_proba(test)
    yield "logistic", p, mid - t, perf_counter() - mid

    t = perf_counter()
    beta = ridge(train, targets)
    mid = perf_counter()
    p = softmax(5 * (kernel(test, train) @ beta), axis=1)
    yield "kernel", p, mid - t, perf_counter() - mid

    t = perf_counter()
    oof = crossfit(x, names)
    cost = perf_counter() - t
    for key in ("base", "mixed"):
        t = perf_counter()
        beta = ridge(train, targets - softmax(oof[key], axis=1))
        mid = perf_counter()
        p = softmax(scores[key] + 5 * (kernel(test, train) @ beta), axis=1)
        yield key + "_residual", p, cost + mid - t, perf_counter() - mid

        t = perf_counter()
        adapter = RepresentationAdapter(
            task="multiclass", n_classes=c, window_size=len(train)
        )
        adapter.update(train, oof[key], labels, t=0.0, update_meta=False)
        mid = perf_counter()
        p = np.vstack(
            [
                adapter.predict_proba(
                    test[i : i + 128], scores[key][i : i + 128], t=0.0
                )
                for i in range(0, len(test), 128)
            ]
        )
        yield key + "_rma", p, cost + mid - t, perf_counter() - mid


def evaluate(cache, model, seeds):
    labels, train, test = data(cache)
    if set(train.text.str.casefold()) & set(test.text.str.casefold()):
        raise ValueError("Duplicate request across splits")
    with np.load(cache / f"{model}.npz") as encoded:
        features = encoded["features"].astype(float)
        seconds = float(encoded["seconds"])
    names, pool, queries = np.split(features, [len(labels), len(labels) + len(train)])
    truth = np.array([labels.index(k) for k in test.category])
    records, costs = [], []
    for seed in seeds:
        x = pool[support(labels, train, seed)]
        for arm, probs, setup, inference in predict(x, names, queries):
            assert probs.shape == (len(test), len(labels)) and (probs >= 0).all()
            np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
            ok = probs.argmax(axis=1) == truth
            nll = -np.log(probs[np.arange(len(test)), truth].clip(1e-15))
            for idx in range(len(labels)):
                mask = truth == idx
                records.append(
                    {
                        "model": model,
                        "seed": seed,
                        "arm": arm,
                        "intent": idx,
                        "n": mask.sum(),
                        "hits": ok[mask].sum(),
                        "nll": nll[mask].sum(),
                    }
                )
            costs.append(
                {
                    "model": model,
                    "seed": seed,
                    "arm": arm,
                    "setup": setup,
                    "inference": inference,
                    "encoding": seconds,
                }
            )
            print(
                model, seed, arm, round(ok.mean(), 4), round(inference, 3), flush=True
            )
    return pd.DataFrame(records), pd.DataFrame(costs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        for model in args.models:
            records, costs = evaluate(args.cache, model, args.seeds)
            records.to_csv(args.out / f"{model}-losses.csv.gz", index=False)
            costs.to_csv(args.out / f"{model}-timing.csv", index=False)
