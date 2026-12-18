"""Test a single linear combination of recent zone errors on 2026 vintages."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from nyiso import archives, cutoff, features, fit, summarize

START = datetime(2026, 1, 1)


def memory_features(x, y, rows, release, day):
    # Align day profiles by local hour, averaging a repeated hour during fall-back.
    history = sorted(k for k in rows if release[k] < cutoff(day))[-91:]
    profiles = np.full((len(history), 24, 11), np.nan)
    for i, k in enumerate(history):
        idx = rows[k]
        hour = x[idx[::11], 1].astype(int)
        observed = y[idx].reshape(-1, 11)
        profiles[i, hour] = observed
        if len(hour) == 25:
            profiles[i, 1] = observed[hour == 1].mean(axis=0)
    idx = rows[day]
    zone, hour = x[idx, :2].astype(int).T
    columns = [x[idx, 5]]
    for window in (7, 28, 91):
        profile = profiles[-window:]
        for reducer in (np.nanmean, np.nanmedian):
            columns.append(reducer(profile, axis=(0, 1))[zone])
            columns.append(reducer(profile, axis=0)[hour, zone])
    return np.column_stack(columns)


def weights(z, y):
    def objective(w):
        residual = z @ w - y
        smooth = np.hypot(residual, 1.)
        return smooth.mean(), (residual / smooth) @ z / len(y)
    result = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def run(x, y, rows, release, peaks):
    test = [d for d in sorted(rows) if d >= START]
    training = [d for d in sorted(rows) if d.year == 2025 and release[d] < cutoff(START)]
    predictions = {}
    costs = {}
    t = process_time()
    w = weights(np.vstack([memory_features(x, y, rows, release, d) for d in training]),
                np.concatenate([y[rows[d]] for d in training]))
    predictions["memory"] = {d: memory_features(x, y, rows, release, d) @ w for d in test}
    costs["memory"] = process_time() - t
    for arm in ("frozen", "monthly"):
        t = process_time()
        pred = {}
        for d in test:
            if d == START or (arm == "monthly" and d.day == 1):
                idx = np.concatenate([rows[k] for k in rows if release[k] < cutoff(d)])
                model = fit(x[idx], y[idx], threads=1)
            pred[d] = model.predict(x[rows[d]], num_threads=1)
        predictions[arm] = pred
        costs[arm] = process_time() - t
    predictions["operator"] = {d: np.zeros(len(rows[d])) for d in test}
    predictions["bias"] = {d: x[rows[d], -1] for d in test}
    records = []
    for arm, pred in predictions.items():
        for d in test:
            err = pred[d] - y[rows[d]]
            records.append(dict(date=d.date().isoformat(), arm=arm, n=len(err),
                                sae=abs(err).sum(), peak_bias=err.reshape(-1, 11)[peaks[d]].mean()))
    return pd.DataFrame(records), costs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--delay-days", type=int, choices=(0, 1), default=0,
                        help="Extra time before a completed day's readings are usable")
    parser.add_argument("--out", type=Path, default=Path("nyiso-2026-losses.csv.gz"))
    args = parser.parse_args()
    *inputs, fallback = features(*archives(args.cache, extend=True),
                                 extra_delay=timedelta(days=args.delay_days))
    with threadpool_limits(limits=1):
        losses, costs = run(*inputs)
    losses.to_csv(args.out, index=False)
    print(json.dumps(dict(fallback_dates=fallback, cpu_seconds=costs,
                          **summarize(losses, "memory")), indent=2, allow_nan=False))
