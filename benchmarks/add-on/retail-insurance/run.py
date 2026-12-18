"""Evaluate frozen test predictions with matched day-level bootstrap samples."""

import hashlib
import json
import platform
import sys
from importlib.metadata import version

from fit import CACHE, ROOT, SEEDS, TASKS, THREADS, lgb, load, np, timed
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(ROOT.parents[2] / "src"))
from residual_memory_adapter import DEFAULT_EXPERTS, ResidualMemoryAdapter

METRICS = ("auc", "log_loss", "brier", "accuracy")


def audit(x, y, days, splits):
    # Hash model inputs only, excluding date, ID, and label.
    prior, summary = set(), {}
    for name, rows in zip(("train", "tune", "calibration", "test"), splits):
        hashes = [
            hashlib.blake2b(x[i].tobytes(), digest_size=16).digest() for i in rows
        ]
        summary[name] = {
            "rows": len(rows),
            "positives": int(y[rows].sum()),
            "start": str(days[rows[0]]),
            "end": str(days[rows[-1]]),
            "dates": len(np.unique(days[rows])),
            "matching_earlier_rows": sum(h in prior for h in hashes),
        }
        prior.update(hashes)
    return summary


def covariates(z, method):
    if method == "isotonic":
        return z
    if method == "platt":
        return z[:, None]
    # log(p), -log(1-p) without overflow.
    return np.column_stack((-np.logaddexp(0, -z), np.logaddexp(0, z)))


def predict(name, seed, x, y, cats, splits):
    tr, _, cal, test = splits
    report, preds = {}, {}
    for arm in ("base", "refit"):
        tree = lgb.Booster(model_file=str(CACHE / f"{name}-{arm}-{seed}.txt"))
        if arm == "base":
            base = tree
        report[arm] = {}
        with timed(report[arm], "predict"):
            preds[arm] = tree.predict(x[test], num_threads=THREADS)
    for arm in ("platt", "beta", "isotonic"):
        report[arm] = {}
        with timed(report[arm], "calibrate"):
            model = (
                IsotonicRegression(out_of_bounds="clip")
                if arm == "isotonic"
                else LogisticRegression(tol=1e-9, max_iter=500)
            )
            z = base.predict(x[cal], raw_score=True, num_threads=THREADS)
            model.fit(covariates(z, arm), y[cal])
        with timed(report[arm], "predict"):
            z = base.predict(x[test], raw_score=True, num_threads=THREADS)
            features = covariates(z, arm)
            preds[arm] = (
                model.predict(features)
                if arm == "isotonic"
                else model.predict_proba(features)[:, 1]
            )
    # Exploratory follow-up. LightGBM omits the training init_score from
    # its predictions, so add the base log odds back exactly once.
    report["correction"] = {}
    with timed(report["correction"], "calibrate"):
        z = base.predict(x[cal], raw_score=True, num_threads=THREADS)
        data = lgb.Dataset(x[cal], y[cal], init_score=z, categorical_feature=cats)
        params = {
            "objective": "binary",
            "num_threads": THREADS,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
            "num_leaves": 7,
            "learning_rate": 0.05,
            "min_data_in_leaf": 100,
            "lambda_l2": 5,
        }
        correction = lgb.train(params, data, num_boost_round=80)
    with timed(report["correction"], "predict"):
        z = base.predict(x[test], raw_score=True, num_threads=THREADS)
        preds["correction"] = expit(
            z + correction.predict(x[test], raw_score=True, num_threads=THREADS)
        )
    global_experts = tuple(e for e in DEFAULT_EXPERTS if e.kind in ("global", "frozen"))
    for arm, experts in (("global", global_experts), ("rma", DEFAULT_EXPERTS)):
        report[arm] = {}
        with timed(report[arm], "calibrate"):
            adapter = ResidualMemoryAdapter(
                base,
                x[tr[-8192:]],
                cat_features=cats,
                window_size=2048,
                experts=experts,
            )
            for offset in range(0, len(cal), 256):
                rows = cal[offset : offset + 256]
                adapter.update(x[rows], y[rows])
        with timed(report[arm], "predict"):
            result = [
                adapter.predict_with_diagnostics(x[test[i : i + 512]], t=len(cal))
                for i in range(0, len(test), 512)
            ]
            preds[arm] = np.concatenate([p for p, _ in result])
        raw = np.concatenate([d["m0"] for _, d in result])
        np.testing.assert_allclose(expit(raw), preds["base"], atol=1e-12)
        report[arm]["weights"] = adapter.report_weights()
    return preds, report


def metrics(y, p, day, counts):
    """Rows in counts are bootstrap draws with integer multiplicities per date."""
    n_days = counts.shape[1]
    pos, neg = day[y == 1], day[y == 0]
    # AUC counts cross-date pairs too. Precompute concordance for each
    # (positive date, negative date), counting ties with half weight.
    pairs = np.empty((n_days, n_days))
    for j in range(n_days):
        ref = np.sort(p[(day == j) & (y == 0)])
        wins = np.searchsorted(ref, p[y == 1], side="left")
        inclusive = np.searchsorted(ref, p[y == 1], side="right")
        pairs[:, j] = np.bincount(
            pos, weights=0.5 * (wins + inclusive), minlength=n_days
        )
    n_pos = counts @ np.bincount(pos, minlength=n_days)
    n_neg = counts @ np.bincount(neg, minlength=n_days)
    auc = ((counts @ pairs) * counts).sum(axis=1) / (n_pos * n_neg)
    np.testing.assert_allclose(auc[0], roc_auc_score(y, p), atol=1e-12)
    np.testing.assert_allclose(
        auc[1], roc_auc_score(y, p, sample_weight=counts[1, day]), atol=1e-12
    )

    def avg(values):
        return (counts @ np.bincount(day, weights=values)) / (n_pos + n_neg)

    loss = -np.log(np.where(y, p, 1 - p).clip(1e-6, 1 - 1e-6))
    return np.column_stack((auc, avg(loss), avg((p - y) ** 2), avg((p >= 0.5) == y)))


def evaluate(name):
    x, y, days, cats, splits = load(name)
    test = splits[-1]
    dates, day = np.unique(days[test], return_inverse=True)
    k = len(dates)
    draws = np.random.default_rng(42).multinomial(k, np.full(k, 1 / k), size=10000)
    counts = np.vstack((np.ones(k), draws))
    fit = json.loads((CACHE / f"{name}.json").read_text())
    per_arm = {}
    for run in fit["runs"]:
        predictions, run["costs"] = predict(name, run["seed"], x, y, cats, splits)
        run["metrics"] = {}
        for arm, p in predictions.items():
            scores = metrics(y[test], p, day, counts)
            per_arm.setdefault(arm, []).append(scores)
            run["metrics"][arm] = dict(zip(METRICS, scores[0]))
        print(name, run["seed"], json.dumps(run["metrics"]), flush=True)
    averages = {a: np.mean(v, axis=0) for a, v in per_arm.items()}
    fit["mean"] = {a: dict(zip(METRICS, v[0])) for a, v in averages.items()}
    fit["splits"] = audit(x, y, days, splits)
    fit["features"] = x.shape[1]
    fit["unique_metadata_ids"] = len(x) if name == "ecom-offers" else None
    fit["rma_gains"] = {}
    for arm, scores in averages.items():
        if arm == "rma":
            continue
        gains = (averages["rma"] - scores) * [1, -1, -1, 1]
        lo, hi = np.quantile(gains[1:], [0.025, 0.975], axis=0)
        fit["rma_gains"][arm] = {
            key: {"mean": m, "lo": l, "hi": h}
            for key, m, l, h in zip(METRICS, gains[0], lo, hi)
        }
    fit["costs"] = {}
    for unit in ("wall_s", "cpu_s"):
        search = sum(t["fit"][unit] for t in fit["trials"])
        cost = fit["costs"][unit] = {"search": search}
        for arm in averages:
            runs = fit["runs"]
            kind = "refit" if arm == "refit" else "base"
            train = sum(r[kind][unit] for r in runs)
            # Search already paid for seed 0 of the selected base.
            reused = runs[0]["base"][unit] if kind == "base" else 0
            cal = sum(r["costs"][arm].get("calibrate", {}).get(unit, 0) for r in runs)
            pred = sum(r["costs"][arm]["predict"][unit] for r in runs)
            cost[arm] = {
                "mean_fit": train / len(SEEDS),
                "mean_calibrate": cal / len(SEEDS),
                "mean_predict": pred / len(SEEDS),
                "all_seeds_with_search": search + train - reused + cal + pred,
            }
    return fit


if __name__ == "__main__":
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "threads": THREADS,
        "packages": {
            k: version(k) for k in ("lightgbm", "scikit-learn", "numpy", "scipy")
        },
    }
    for task in TASKS:
        report[task] = evaluate(task)
    (ROOT / "results/results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
