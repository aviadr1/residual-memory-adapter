"""Fit on UC Merced, freeze, then score once on RESISC45."""

import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from residual_memory_adapter import RepresentationAdapter


def fit(method, x, logits, y, scale):
    """Return a predictor accepting only embeddings and frozen logits."""
    n, dim = x.shape
    k = logits.shape[1]
    rows = np.arange(n)
    if method == "bare":
        return lambda u, z: softmax(z, axis=1), {}
    if method == "temperature":

        def objective(t):
            return -log_softmax(logits / t, axis=1)[rows, y].mean()

        result = minimize_scalar(objective, bounds=(0.05, 20), method="bounded")
        assert result.success
        return lambda u, z: softmax(z / result.x, axis=1), {"T": result.x}
    if method == "prototype":
        means = np.stack([x[y == j].mean(axis=0) for j in range(k)])
        weights = (means / np.linalg.norm(means, axis=1, keepdims=True)).T
        return lambda u, z: softmax(scale * (u @ weights), axis=1), {}
    if method in ("logistic", "additive"):

        def linear(u, z, w):
            offset = z if method == "additive" else 0
            return u @ w.reshape(dim, k) + offset

        def objective(w):
            logp = log_softmax(linear(x, logits, w), axis=1)
            loss = -logp[rows, y].sum() + 0.5 * (w @ w)
            error = np.exp(logp)
            error[rows, y] -= 1
            return loss, (x.T @ error).ravel() + w

        result = minimize(objective, np.zeros(dim * k), jac=True, method="L-BFGS-B")
        if not result.success:
            raise RuntimeError(result.message)
        return (
            lambda u, z: softmax(linear(u, z, result.x), axis=1),
            {"iterations": result.nit},
        )
    if method == "adapter":
        model = RepresentationAdapter(n_classes=k)
        for i in range(0, n, 64):
            sl = slice(i, i + 64)
            model.update(x[sl], logits[sl], y[sl])
        assert model.n_stored == n

        def predict(u, z):
            return np.vstack(
                [
                    model.predict_proba(u[i : i + 64], z[i : i + 64], t=n)
                    for i in range(0, len(u), 64)
                ]
            )

        return predict, {"expert_weights": model.report_weights()}
    raise ValueError(method)


def benchmark(method, train, test):
    times = []
    for _ in range(4):
        start = perf_counter()
        predict, details = fit(method, *train)
        fitted = perf_counter()
        p = predict(*test)
        end = perf_counter()
        times.append(((fitted - start) * 1000, (end - fitted) * 1000))
        del predict
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
    details.update(
        fit_ms=median(t[0] for t in times[1:]),
        predict_ms=median(t[1] for t in times[1:]),
    )
    return p, details


def summarize(predictions, y, results):
    # Resample classes together across heads, retaining each class's image count.
    k = len(np.unique(y))
    counts = np.bincount(y)
    draws = np.random.default_rng(42).integers(k, size=(5000, k))
    totals = counts[draws].sum(axis=1)
    for metric in ("accuracy_pct", "nll"):
        by_class = {}
        for name, p in predictions.items():
            if metric == "accuracy_pct":
                values = 100.0 * (p.argmax(axis=1) == y)
            else:
                values = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-300))
            results[name][metric] = values.mean()
            by_class[name] = np.bincount(y, weights=values)
        for name, sums in by_class.items():
            if name == "adapter":
                continue
            difference = by_class["adapter"] - sums
            boot = difference[draws].sum(axis=1) / totals
            results[name]["adapter_minus_" + metric] = {
                "estimate": difference.sum() / len(y),
                "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            }


def main(cache, output):
    with np.load(cache, allow_pickle=False) as data:
        info = json.loads(data["info"].item())
        x, z = data["features"].astype(float), data["logits"].astype(float)
        y = data["y"]
        n = len(y)
        order = np.random.default_rng(42).permutation(n)
        train = x[order], z[order], y[order], info["scale"]
        test = x[n:], z[n:]
        results, predictions = {}, {}
        for name in (
            "bare",
            "temperature",
            "prototype",
            "logistic",
            "additive",
            "adapter",
        ):
            predictions[name], results[name] = benchmark(name, train, test)
            print(name, "finished", flush=True)
        summarize(predictions, data["test_y"], results)
    report = json.dumps(
        {"encoding": info, "results": results}, indent=2, allow_nan=False
    )
    output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
