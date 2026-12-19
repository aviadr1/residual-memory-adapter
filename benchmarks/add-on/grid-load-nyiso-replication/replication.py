"""Replay the published NYISO corrections under the multiyear protocol."""

import csv
import hashlib
import io
import json
import sys
import time
from bisect import bisect_left
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "grid-load-nyiso")]

from nyiso import cutoff, features, fit  # noqa: E402, RUF100 - E402 annotation required by protocol.
from nyiso_transfer import memory_features, weights  # noqa: E402, RUF100 - Same path setup.
from scoring import ARMS  # noqa: E402, RUF100 - Same path setup.

YEARS = (2022, 2023, 2024, 2025, 2026)


def load_archives(cache, manifest=None, expect_days=2891):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if manifest is None:
        manifest = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    forecasts, actuals = {}, {}
    products = {"isolf": forecasts, "palIntegrated": actuals}
    for name, digest in manifest.items():
        product = name[8:].split("_")[0]
        if product not in products or Path(name).name != name:
            raise ValueError(f"Unexpected archive name {name}")
        path = cache / name
        cached = path.exists()
        if cached:
            data = path.read_bytes()
        else:
            url = f"https://mis.nyiso.com/public/csv/{product}/{name}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected source checksum for {name}")
        if not cached:
            path.write_bytes(data)
        target = products[product]
        with ZipFile(io.BytesIO(data)) as archive:
            for member in archive.infolist():
                day = datetime.strptime(member.filename, f"%Y%m%d{product}.csv")
                if day in target:
                    raise ValueError(f"Duplicate {product} day {day.date()}")
                with archive.open(member) as file:
                    rows = list(csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig")))
                target[day] = datetime(*member.date_time), rows

    days = sorted(actuals)
    if (forecasts.keys() != actuals.keys()
            or (days and len(days) != (days[-1] - days[0]).days + 1)
            or (expect_days is not None and len(days) != expect_days)):
        raise ValueError("Expected contiguous matched daily archives")
    return forecasts, actuals


def prepare(forecasts, actuals, delay_days=0):
    return features(forecasts, actuals, timedelta(days=delay_days))


def fit_tree(x, y, rounds=100):
    if rounds == 100:
        return fit(x, y, threads=1)
    return lgb.train({"objective": "regression_l1", "learning_rate": 0.05,
                      "num_leaves": 31, "num_threads": 1, "deterministic": True,
                      "force_col_wise": True, "verbosity": -1, "seed": 42},
                     lgb.Dataset(x, label=y, categorical_feature=[0]), num_boost_round=rounds)


def _tree_predictions(x, y, rows, release, year, test, rounds, *, monthly=False, memory=False):
    if not test:
        return {}
    start = datetime(year, 1, 1)
    window = datetime(year - 2, 1, 1)
    candidates = [day for day in rows if day >= window]
    if memory:
        augmented = np.empty((len(x), x.shape[1] + 13), dtype=np.float32)
        built = set()

        def inputs(days, idx):
            for day in days:
                if day not in built:
                    day_idx = rows[day]
                    augmented[day_idx, :x.shape[1]] = x[day_idx]
                    augmented[day_idx, x.shape[1]:] = memory_features(x, y, rows, release, day)
                    built.add(day)
            return augmented[idx]
    else:
        def inputs(days, idx):
            return x[idx]

    def fit_on(day):
        limit = cutoff(day)
        train = [k for k in candidates if release[k] < limit]
        idx = np.concatenate([rows[k] for k in train])
        return fit_tree(inputs(train, idx), y[idx], rounds=rounds)

    model = fit_on(start)
    predictions = {}
    for day in test:
        if monthly and day != start and day.day == 1:
            model = fit_on(day)
        predictions[day] = model.predict(inputs([day], rows[day]), num_threads=1)
    return predictions


def _linear_predictions(x, values, rows, release, train, test):
    if not test:
        return {}
    z = np.vstack([memory_features(x, values, rows, release, day) for day in train])
    if not np.isfinite(z).all():
        raise ValueError("Non-finite memory feature in linear fit")
    w = weights(z, np.concatenate([values[rows[day]] for day in train]))
    return {day: memory_features(x, values, rows, release, day) @ w for day in test}


def _addon_predictions(x, y, rows, release, train, previous, test, base):
    if not test:
        return {}
    history = {day: rows[day] for day in previous + test}
    residuals = np.empty_like(y)
    for day, idx in history.items():
        residuals[idx] = y[idx] - base[day]
    # Restrict the reference's history and keep its original global row indices.
    previous_releases = sorted(release[day] for day in previous)
    fit_days = [day for day in train if bisect_left(previous_releases, cutoff(day)) >= 91]
    corrections = _linear_predictions(x, residuals, history, release, fit_days, test)
    return {day: base[day] + correction for day, correction in corrections.items()}


def predict_arms(x, y, rows, release, years=YEARS, rounds=100):
    predictions = {arm: {} for arm in ARMS}
    cpu_components = {}
    requested = set(years)
    if not requested:
        return predictions, cpu_components
    if not rows or min(rows) > datetime(min(requested) - 3, 1, 1):
        raise ValueError("Expected data starting by January 1 three years before the first test year")

    rows = dict(sorted(rows.items()))
    by_year = {}
    for day in rows:
        by_year.setdefault(day.year, []).append(day)
    bases = {"frozen_tree": {}, "monthly_tree": {}}
    base_years = requested | {year - 1 for year in requested}

    def timed(costs, name, run, *args, **kwargs):
        start = time.process_time()
        result = run(*args, **kwargs)
        costs[name] = time.process_time() - start
        return result

    with threadpool_limits(limits=1):
        for year in sorted(base_years):
            test = by_year.get(year, [])
            costs = cpu_components[str(year)] = {}
            for arm, base in bases.items():
                issued = timed(costs, arm, _tree_predictions, x, y, rows, release, year, test,
                               rounds, monthly=arm == "monthly_tree")
                base.update(issued)
                if year in requested:
                    predictions[arm].update(issued)
            if year not in requested:
                continue

            previous = by_year.get(year - 1, [])
            start_cutoff = cutoff(datetime(year, 1, 1))
            train = [day for day in previous if release[day] < start_cutoff]
            control = "monthly_tree_with_13_features"
            predictions[control].update(timed(costs, control, _tree_predictions, x, y, rows,
                                               release, year, test, rounds, monthly=True, memory=True))
            predictions["linear_13"].update(timed(costs, "linear_13", _linear_predictions, x, y,
                                                  rows, release, train, test))
            for arm, base in bases.items():
                predictions[f"{arm}_plus_13"].update(timed(
                    costs, f"addon_on_{arm}", _addon_predictions,
                    x, y, rows, release, train, previous, test, base))
            for day in test:
                idx = rows[day]
                predictions["operator"][day] = np.zeros(len(idx))
                predictions["bias_7d"][day] = x[idx, 9].astype(np.float64)
    return predictions, cpu_components


def score(predictions, y, rows, peaks, delay_days=0):
    records = []
    for day in sorted(predictions[ARMS[0]]):
        target = y[rows[day]]
        for arm in ARMS:
            error = predictions[arm][day] - target
            peak = error.reshape(-1, 11)[peaks[day]]
            records.append((delay_days, day.date().isoformat(), arm, len(target),
                            np.abs(error).sum(), peak.mean()))
    return pd.DataFrame.from_records(records, columns=["delay_days", "date", "arm", "n", "sae", "peak_bias"])


def replay(forecasts, actuals, delay_days=0, years=YEARS, rounds=100):
    x, y, rows, release, peaks, fallback = prepare(forecasts, actuals, delay_days)
    predictions, cpu_components = predict_arms(x, y, rows, release, years, rounds)
    return score(predictions, y, rows, peaks, delay_days), cpu_components, fallback
