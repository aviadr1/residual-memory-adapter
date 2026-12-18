"""Second intent dataset. Compare residuals with voting under identical weights."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from encode import MODELS, clinc
from kernel_check import fold_logits, local_correction, scale
from run import SEEDS, kernel, ridge, support
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits


def classify(x, query):
    start = perf_counter()
    shots, classes, dim = x.shape
    train = x.reshape(-1, dim)
    y = np.tile(np.arange(classes), shots)
    one_hot = np.eye(classes)[y]
    oof = fold_logits(x)
    a = scale(oof, y)
    beta = ridge(train, one_hot)
    residuals = one_hot - softmax(a * oof, axis=1)
    fitted = perf_counter()
    scores = a * (kernel(query, train) @ beta)
    base = softmax(scores, axis=1)
    predicted = perf_counter()
    local, w, den = local_correction(query, train, residuals, scores)
    corrected = perf_counter()
    vote = (w @ one_hot + base) / den
    return {"base": base, "local": local, "vote": vote}, {
        "train": fitted - start,
        "predict": predicted - fitted,
        "correction": corrected - predicted,
    }


def evaluate(cache, model):
    labels, train, test = clinc(cache)
    with np.load(cache / f"clinc-{model}.npz") as d:
        _, pool, query = np.split(
            d["features"].astype(float), [len(labels), len(labels) + len(train)]
        )
        seconds = float(d["seconds"])
    assert len(pool) == 14998 and len(query) == 5500
    y = np.array([labels.index(k) if k != "oos" else -1 for k in test.category])
    assert (y < 0).sum() == 1000 and len(labels) == 150
    rows, times = [], []
    for seed in SEEDS:
        predictions, cost = classify(pool[support(labels, train, seed)], query)
        times.append(dict(model=model, seed=seed, encoding=seconds, **cost))
        for arm, p in predictions.items():
            np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-8)
            auc = roc_auc_score(y >= 0, p.max(axis=1))
            correct = p.argmax(axis=1) == y
            for i in range(len(labels)):
                m = y == i
                rows.append(
                    {
                        "model": model,
                        "seed": seed,
                        "arm": arm,
                        "intent": i,
                        "n": m.sum(),
                        "hits": correct[m].sum(),
                        "nll": -np.log(p[m, i].clip(1e-15)).sum(),
                        "in_scope_auc": auc,
                    }
                )
        print(model, seed, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(times)


def summarize(frame):
    expected = pd.MultiIndex.from_product(
        [MODELS, SEEDS, ["base", "local", "vote"], range(150)],
        names=["model", "seed", "arm", "intent"],
    )
    table = frame.set_index(["model", "seed", "arm", "intent"])
    if len(table) != len(expected) or not table.index.is_unique:
        raise ValueError("Incomplete CLINC panel")
    table = table.reindex(expected)
    if not (
        table.n.eq(30)
        & table.hits.between(0, 30)
        & table.in_scope_auc.between(0, 1)
        & np.isfinite(table.nll)
    ).all():
        raise ValueError("Invalid scores")
    rng = np.random.default_rng(42)
    index = rng.integers(0, 150, size=(10000, 150))
    results = {}
    for name in MODELS:
        group = table.loc[name]
        means = group.groupby(level="arm").mean()
        acc = group.hits.groupby(level=["intent", "arm"]).mean().unstack() * (100 / 30)
        contrasts = {}
        for key in ("base", "vote"):
            diff = (acc.local - acc[key]).values
            contrasts[key] = {
                "gain_pp": float(diff.mean()),
                "ci95_pp": np.quantile(
                    diff[index].mean(axis=1), [0.025, 0.975]
                ).tolist(),
            }
        results[name] = {
            "acc_pct": acc.mean().to_dict(),
            "nll": (means.nll / 30).to_dict(),
            "in_scope_auc": means.in_scope_auc.to_dict(),
            "local_vs": contrasts,
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        rows, times = zip(*(evaluate(args.cache, name) for name in MODELS))
    frame = pd.concat(rows)
    frame.to_csv(args.out / "transfer-losses.csv.gz", index=False)
    pd.concat(times).to_csv(args.out / "transfer-timing.csv", index=False)
    result = summarize(frame)
    output = json.dumps(result, indent=2, allow_nan=False)
    (args.out / "transfer-results.json").write_text(output + "\n")
    print(output)
