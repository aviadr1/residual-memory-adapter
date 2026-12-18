"""Score frozen point predictions with past-only corrections and paired controls."""
import argparse
from collections import deque
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from chronos_inputs import REGIONS, START, TEST, grid
from residual_memory_adapter import ForecastAdapter

ARMS = ["base", "scalar", "profile", "raw", "adapted"]


def replay(base, actual, period=7):
    model = ForecastAdapter(base.shape[1], period=period)
    recent = deque(maxlen=7)
    for p, y in zip(base, actual, strict=True):
        mean, profile = 0., np.zeros_like(p)
        if recent:
            errors = np.stack(recent)
            n = np.isfinite(errors).sum(axis=0)
            sums = np.nansum(errors, axis=0)
            mean = sums.sum() / max(n.sum(), 1)
            profile = sums / np.maximum(n, 1)
        raw = model.predict(p, shrink=False)
        start = perf_counter()
        pred = model.predict(p)
        model.update(p, y)
        elapsed = perf_counter() - start
        recent.append(y - p)
        yield np.stack([p, p + mean, p + profile, raw, pred]), elapsed


def evaluate(cache):
    days, actual, official = grid(cache)
    actual = actual[days >= START]
    official = official[days >= START]
    days = days[days >= START]
    records = []
    timings = {}
    with np.load(cache / "grid-base.npz") as data:
        np.testing.assert_array_equal(days, data["dates"])
        base = data["base"]
        timings["inference"] = float(data["seconds"])
    if base.shape != actual.shape or not np.isfinite(base).all():
        raise ValueError("Incomplete Chronos panel")
    for name, forecasts in [("chronos", base), ("operator", official)]:
        timings[name] = 0.
        for j, region in enumerate(REGIONS):
            p, y = forecasts[:, j].astype(float), actual[:, j]
            for i, (preds, elapsed) in enumerate(replay(p, y)):
                timings[name] += elapsed
                if days[i] < TEST:
                    continue
                valid = np.isfinite(p[i]) & np.isfinite(y[i])
                for arm, pred in zip(ARMS, preds, strict=True):
                    e = pred[valid] - y[i, valid]
                    records.append(dict(model=name, region=region, date=str(days[i]),
                                        arm=arm, n=len(e), sse=e @ e, sae=abs(e).sum()))
    return pd.DataFrame(records), timings


def summarize(losses, *, start="2026-01-01", length=180, models=("chronos", "operator"),
              arms=ARMS):
    results = {}
    days = pd.date_range(start, periods=length).strftime("%Y-%m-%d")
    index = pd.MultiIndex.from_product([models, REGIONS, days, arms])
    table = losses.set_index(["model", "region", "date", "arm"])
    if not table.index.is_unique or len(table) != len(index):
        raise ValueError("Duplicated or incomplete forecast panel")
    table = table.reindex(index)
    if not np.isfinite(table.values).all() or (table.values < 0).any():
        raise ValueError("Invalid daily scores")
    counts = table.n.to_numpy().reshape(-1, len(arms))
    if np.any(counts > 24) or np.any(counts != counts[:, :1]):
        raise ValueError("Mismatched target counts")
    # The same blocks for all models, controls and authorities.
    starts = np.random.default_rng(42).integers(len(days), size=(10000, (length + 6) // 7))
    draws = (starts[:, :, None] + np.arange(7)).reshape(10000, -1)[:, :len(days)] % len(days)
    freq = np.stack([np.bincount(d, minlength=len(days)) for d in draws])
    for name in models:
        data = table.loc[name].to_numpy().reshape(len(REGIONS), len(days), len(arms), 3)
        n, sse, sae = data.transpose(3, 0, 1, 2)
        totals = n.sum(axis=1)
        rmse = np.sqrt(sse.sum(axis=1) / totals)
        mae = sae.sum(axis=1) / totals
        resampled = freq @ sse
        controls = {}
        for i, arm in enumerate(arms[:-1]):
            gain = 100 * (1 - rmse[:, -1] / rmse[:, i])
            boot = 100 * (1 - np.sqrt(resampled[:, :, -1] / resampled[:, :, i]))
            controls[arm] = dict(
                wins=int((gain > 0).sum()), median_gain_pct=np.median(gain),
                ci95_pct=np.quantile(np.median(boot, axis=0), [.025, .975]).tolist(),
                median_mae_gain_pct=np.median(100 * (1 - mae[:, -1] / mae[:, i])))
        best = rmse[:, :3].min(axis=1)
        passed = (controls["base"]["ci95_pct"][0] > 0 and
                  all(controls[k]["median_gain_pct"] > 0 for k in arms[1:3]))
        results[name] = dict(
            passed=bool(passed), hours=int(totals[:, 0].sum()), vs=controls,
            wins_vs_best=int((rmse[:, -1] < best).sum()),
            median_vs_best_pct=np.median(100 * (1 - rmse[:, -1] / best)),
            regions={r: dict(hours=int(totals[j, 0]), rmse=dict(zip(arms, rmse[j])),
                             mae=dict(zip(arms, mae[j]))) for j, r in enumerate(REGIONS)})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        losses, timings = evaluate(args.cache)
        scores = summarize(losses)
    args.out.mkdir(exist_ok=True, parents=True)
    losses.to_csv(args.out / "chronos-losses.csv.gz", index=False)
    output = json.dumps(dict(seconds=timings, scores=scores), indent=2, allow_nan=False)
    (args.out / "chronos-results.json").write_text(output + "\n")
    print(timings)
    for key, result in scores.items():
        print(key, {k: v for k, v in result.items() if k != "regions"})
