"""Run the fixed forecasting comparison in protocol.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import urllib.request

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from residual_memory_adapter import ResidualMemoryAdapter
from residual_memory_adapter.online import DEFAULT_EXPERTS

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text())
SEEDS = (42, 43, 44)
BANKS = {
    "full": DEFAULT_EXPERTS,
    "global": tuple(e for e in DEFAULT_EXPERTS if e.kind in {"frozen", "global"}),
    "small": tuple(e for e in DEFAULT_EXPERTS
                   if e.name in {"frozen_base", "global_fast", "local_fast_tree"}),
}


def load(name, cache):
    spec = SOURCES[name]
    path = cache / spec["url"].split("/")[-1]
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(spec["url"], timeout=90) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected source bytes for {name} at {path}")
    if not path.exists():
        path.write_bytes(data)
    frame = pd.read_csv(io.BytesIO(data), index_col=0)
    y = frame[spec["target"]].astype(float)
    y.index = pd.to_datetime(y.index)
    y = y.sort_index()
    if y.index.has_duplicates or y.index.hasnans:
        raise ValueError(f"Invalid timestamps for {name}")
    if name in {"spain", "zurich"}:
        daily = y.resample("D")
        y = daily.mean()[daily.count() == (24 if name == "spain" else 96)]
    if not np.isfinite(y).all():
        raise ValueError(f"Nonfinite observations for {name}")
    return y


def design(series, batch):
    """Lags count observed rows. All horizons share the same information cutoff."""
    n = (len(series) - 56) // batch * batch
    dates = series.index[56:56+n]
    y = series.to_numpy()
    row = np.arange(n)
    horizon = row % batch
    origin = 56 + row - horizon
    angle = 2 * np.pi * dates.day_of_year / 365.25
    features = [y[origin - 1], y[origin - batch + horizon], horizon,
                dates.day_of_week, np.sin(angle), np.cos(angle)]
    for width in (batch, 4 * batch, 56):
        history = y[origin[:, None] - np.arange(1, width + 1)]
        features.extend([history.mean(axis=1), history.std(axis=1)])
    return np.column_stack(features), y[56:56+n]


def fit(x, y, seed):
    params = dict(objective="regression", learning_rate=0.05, num_leaves=15,
                  feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1,
                  seed=seed, num_threads=1, deterministic=True, force_col_wise=True,
                  verbosity=-1)
    return lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=100)


def predict(x, y, batch, seed):
    """Yield a whole batch before ingesting its outcomes."""
    models = {}
    times = np.arange(len(y), dtype=float)
    initial = len(y) // (2 * batch) * batch
    for b, start in enumerate(range(initial, len(y), batch)):
        if b % 10 == 0:
            cut = int(0.85 * start)
            base = fit(x[:cut], y[:cut], seed)
            all_history = fit(x[:start], y[:start], seed)
            tail = slice(cut, start)
            for key, bank in BANKS.items():
                if key in models:
                    models[key].rebase(base, x[:start], keep_weights=True)
                else:
                    models[key] = ResidualMemoryAdapter(
                        base, x[:start], task="regression", window_size=4000,
                        experts=bank, seed=seed)
                models[key].update(x[tail], y[tail], t=times[tail], update_meta=False)

        rows = slice(start, start + batch)
        query = x[rows]
        scaler = StandardScaler().fit(x[:start])
        ridge = Ridge(alpha=1).fit(scaler.transform(x[:start]), y[:start])
        forecasts = dict(persistence=query[:, 0], repeat=query[:, 1],
                         ridge=ridge.predict(scaler.transform(query)),
                         all_history=all_history.predict(query, num_threads=1))
        issued = {}
        for key, model in models.items():
            forecasts[key], diag = model.predict_with_diagnostics(query, t=times[rows])
            issued[key] = diag["expert_preds"]
        # The primary control must issue exactly the same three expert forecasts.
        # The small bank's local tree has a different candidate pool (no hybrid).
        for key in ("global", "small"):
            for i, expert in enumerate(BANKS[key]):
                if expert.kind in {"frozen", "global"}:
                    np.testing.assert_array_equal(
                        issued[key][i], issued["full"][DEFAULT_EXPERTS.index(expert)])
        for expert, values in zip(BANKS["global"], issued["global"], strict=True):
            forecasts[expert.name] = values
        yield rows, forecasts
        for key, model in models.items():
            model.update(query, y[rows], t=times[rows], expert_preds=issued[key])


def run(name, cache):
    series = load(name, cache)
    batch = SOURCES[name]["batch"]
    x, y = design(series, batch)
    losses = []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for rows, preds in predict(x, y, batch, seed):
                mse = {k: np.mean((p - y[rows]) ** 2) for k, p in preds.items()}
                if not np.isfinite(list(mse.values())).all():
                    raise ValueError(f"Invalid loss on {name}, {seed}, {rows}")
                losses.append(dict(stream=name, seed=seed,
                                   origin=series.index[56 + rows.start].date(), **mse))
    print(f"{name}: {len(losses)} seed-batches", flush=True)
    return pd.DataFrame(losses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/rma-forecast")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("losses.csv"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run, SOURCES, [args.cache] * len(SOURCES)))
    pd.concat(results).to_csv(args.out, index=False, lineterminator="\n")
