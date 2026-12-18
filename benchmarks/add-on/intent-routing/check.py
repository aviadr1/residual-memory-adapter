"""Recompute aggregate scores offline and check cross-fitting and control identities."""

import json
from pathlib import Path

import logistic_check
import numpy as np
import pandas as pd
import summarize
import transfer
from kernel_check import fold_logits, local_correction
from run import crossfit, unit
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def check(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for name, value in actual.items():
            check(value, saved[name])
    else:
        np.testing.assert_allclose(actual, saved, rtol=1e-10, atol=1e-12)


def verify():
    logged = json.loads((RESULTS / "results.json").read_text())
    logistic = pd.read_csv(RESULTS / "logistic-losses.csv.gz")
    for model in ("qwen", "bge"):
        scores, costs = summarize.read(model)
        check(summarize.summarize(model, scores, costs), logged[model])
        actual = logistic[logistic.model == model].sort_values(["seed", "label"])
        baseline = scores[scores.arm == "logistic"].sort_values(["seed", "intent"])
        np.testing.assert_array_equal(actual.base, baseline.hits)
    vision = json.loads((HERE.parent / "aerial-imagery/results/results.json").read_text())
    stats = logistic_check.summarize(logistic)
    check(stats["siglip"]["base_pct"], vision["results"]["logistic"]["accuracy_pct"])
    check(stats, json.loads((RESULTS / "logistic-results.json").read_text()))
    clinc = pd.read_csv(RESULTS / "transfer-losses.csv.gz")
    check(
        transfer.summarize(clinc),
        json.loads((RESULTS / "transfer-results.json").read_text()),
    )

    rng = np.random.default_rng(44)
    x = unit(rng.normal(size=(12, 8))).reshape(3, 4, 8)
    names = unit(rng.normal(size=(4, 8)))
    changed = x.copy()
    changed[0, 0] *= -1
    # Other predictions in the held-out fold must not depend on its first row.
    for key in ("base", "mixed"):
        check(crossfit(x, names)[key][1:4], crossfit(changed, names)[key][1:4])
    check(fold_logits(x)[1:4], fold_logits(changed)[1:4])
    logits = rng.normal(size=(4, 4))
    train = x.reshape(-1, 8)
    p, w, den = local_correction(names, train, np.zeros((12, 4)), logits)
    check(p, softmax(logits, axis=1))
    check(w.max(axis=1), np.ones(4))
    check(den.ravel(), 1 + w.sum(axis=1))
    print(
        "Saved aggregates, logistic controls, cross-fitting and zero residuals passed."
    )


if __name__ == "__main__":
    verify()
