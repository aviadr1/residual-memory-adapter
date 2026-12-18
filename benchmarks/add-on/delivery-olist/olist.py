"""Delayed checkout-to-delivery replay. See protocol.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys
import urllib.request
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
import xgboost as xgb

from residual_memory_adapter import ResidualMemoryAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from replay import BANKS, SEEDS, fit  # noqa: E402

URL = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"
SHA256 = "967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784"
START = pd.Timestamp("2017-10-01")
STOP = pd.Timestamp("2018-08-01")
DAY = pd.Timedelta(days=1)


def ensure_archive(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected Olist download. Check the dataset version.")
        path.write_bytes(data)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected Olist archive checksum")


def source(path):
    with ZipFile(path) as archive:
        def read(table):
            with archive.open(f"olist_{table}_dataset.csv") as f:
                return pd.read_csv(f)

        orders = read("orders").merge(read("customers"), how="left", on="customer_id", validate="1:1")
        items = read("order_items").merge(read("sellers"), how="left", on="seller_id", validate="m:1")
    basket = items.groupby("order_id").agg(
        price=("price", "sum"), freight=("freight_value", "sum"),
        quantity=("order_item_id", "size"), sellers=("seller_id", "nunique"),
        seller_zip=("seller_zip_code_prefix", "mean"))
    return orders.join(basket, on="order_id", validate="1:1")


def prepare(orders, stop=STOP):
    frame = orders.sort_values(["order_purchase_timestamp", "order_id"])
    bought = pd.to_datetime(frame.order_purchase_timestamp)
    frame = frame[(bought >= "2017-01-01") & (bought < stop)]
    bought = bought.loc[frame.index]
    quoted = (pd.to_datetime(frame.order_estimated_delivery_date) - bought) / DAY
    features = frame[["customer_zip_code_prefix", "price", "freight", "quantity",
                      "sellers", "seller_zip"]].fillna(-1).copy()
    features["zip_gap"] = abs(features.customer_zip_code_prefix - features.seller_zip)
    features["quote"] = quoted
    features["hour"] = bought.dt.hour
    features["weekday"] = bought.dt.day_of_week
    features["month"] = bought.dt.month
    mature = bought + 30 * DAY
    delivered = pd.to_datetime(frame.order_delivered_customer_date)
    receipt = delivered.where((delivered >= bought) & (delivered < mature), mature)
    return (features.to_numpy(dtype=float), pd.DatetimeIndex(bought),
            pd.DatetimeIndex(receipt), ((receipt - bought) / DAY).to_numpy(),
            quoted.to_numpy())


def releases(available, first, last, start=START, stop=STOP):
    """Group eligible observations by the first midnight strictly after release."""
    groups = {}
    for i in np.argsort(available, kind="stable"):
        if first <= i < last:
            day = max(start, available[i].normalize() + DAY)
            if day < stop:
                groups.setdefault(day, []).append(i)
    return groups


def aft_bounds(bought, receipt, day):
    """An outstanding order gives a lower bound on time to receipt."""
    age = np.minimum((day - bought) / DAY, 30.)
    observed = (receipt < day) & (receipt < bought + 30 * DAY)
    lower = np.where(observed, (receipt - bought) / DAY, age)
    if np.any(lower <= 0):
        raise ValueError("AFT requires strictly positive duration or censoring time")
    return lower, np.where(observed, lower, np.inf)


def capped_mean(margin):
    """E[min(T, 30)] for log(T) ~ Normal(margin, 1)."""
    m = np.asarray(margin, dtype=float)
    z = np.log(30.) - m
    return np.exp(m + 0.5) * ndtr(z - 1) + 30 * ndtr(-z)


def fit_aft(x, bought, receipt, day, seed):
    lower, upper = aft_bounds(bought, receipt, day)
    train = xgb.DMatrix(x, nthread=1, label_lower_bound=lower, label_upper_bound=upper)
    params = dict(objective="survival:aft", aft_loss_distribution="normal",
                  aft_loss_distribution_scale=1., max_depth=4, learning_rate=0.05,
                  subsample=0.85, colsample_bytree=0.85, tree_method="hist",
                  nthread=1, seed=seed)
    return xgb.train(params, train, num_boost_round=100)


def replay(data, seed, start=START, stop=STOP):
    x, bought, receipt, y, quote = data
    cut = bought.searchsorted("2017-08-01")
    launch = bought.searchsorted(start)
    ranks = np.arange(len(y), dtype=float)
    frozen = fit(x[:cut], y[:cut], seed)
    models, schedules, issued = {}, {}, {}
    for clock, available in (("receipt", receipt), ("mature", bought + 30 * DAY)):
        schedules[clock] = releases(available, cut, len(y), start, stop)
        for arm in ("global", "full", "refit_global", "refit_full"):
            key = (clock, arm)
            bank = BANKS[arm.removeprefix("refit_")]
            models[key] = ResidualMemoryAdapter(
                frozen, x[:cut], task="regression", window_size=1000,
                experts=bank, seed=seed)
            issued[key] = np.full((len(bank), len(y)), np.nan)

    for day in pd.date_range(start, stop, inclusive="left"):
        s, e = bought.searchsorted([day, day + DAY])
        refit = day == start or day.day == 1
        if refit:
            end = bought.searchsorted(day - 30 * DAY)
            monthly = fit(x[:end], y[:end], seed)
            aft = {name: fit_aft(x[:n], bought[:n], receipt[:n], day, seed)
                   for name, n in (("aft_mature", end), ("aft_pending", s))}
        rows = slice(s, e)
        preds = {}
        for key, model in models.items():
            clock, arm = key
            due = np.asarray(schedules[clock].get(day, []), dtype=int)
            # Prelaunch orders have no issued forecasts. Keep settlement order
            # when late historical receipts interleave with scored orders.
            for idx in np.split(due, np.flatnonzero(np.diff(due >= launch)) + 1):
                if not len(idx):
                    continue
                past = idx[0] < launch
                saved = None if past else issued[key][:, idx]
                if not past and not np.isfinite(saved).all():
                    raise ValueError("Settling an order before prediction")
                model.update(x[idx], y[idx], t=ranks[idx], expert_preds=saved,
                             update_meta=not past)
            if refit and arm.startswith("refit_"):
                # Secondary control. Settle old forecasts before swapping trees.
                # Refill only from released orders outside the new training set.
                available = receipt if clock == "receipt" else bought + 30 * DAY
                observed = np.flatnonzero(available[end:s] < day) + end
                idx = observed[np.argsort(available[observed], kind="stable")][-1000:]
                model.rebase(monthly, x[:end], x[idx], y[idx], ranks[idx], keep_weights=True)
            if s < e:
                p, diag = model.predict_with_diagnostics(x[rows], t=ranks[rows])
                issued[key][:, rows] = diag["expert_preds"]
                preds[f"{clock}_{arm}"] = p
        if s == e:
            continue
        # RMA converts queries to float32. Use the identical input at split
        # thresholds in the stand-alone LightGBM predictions, too.
        query = x[rows].astype(np.float32)
        for name, booster in aft.items():
            preds[name] = capped_mean(booster.inplace_predict(query, predict_type="margin"))
        preds.update(quote=quote[rows], frozen=frozen.predict(query, num_threads=1),
                     monthly=monthly.predict(query, num_threads=1))
        for clock in schedules:
            for prefix, baseline in (("", "frozen"), ("refit_", "monthly")):
                shared = issued[clock, prefix + "global"][:, rows]
                np.testing.assert_array_equal(shared, issued[clock, prefix + "full"][:3, rows])
                np.testing.assert_array_equal(shared[0], preds[baseline])
        yield day, rows, {k: np.clip(p, 0, 30) for k, p in preds.items()}


def run(path, seed):
    data = prepare(source(path))
    records = []
    with threadpool_limits(limits=1):
        for day, rows, preds in replay(data, seed):
            for arm, p in preds.items():
                error = p - data[3][rows]
                if not np.isfinite(error).all():
                    raise ValueError(f"Invalid forecast on {day}, {arm}")
                records.append(dict(date=day.date(), seed=seed, arm=arm, n=len(p),
                                    sse=error @ error, sae=abs(error).sum(), bias=error.sum()))
    print(f"Completed seed {seed}", flush=True)
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / ".cache/rma-forecast/olist.zip")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("olist-losses.csv.gz"))
    args = parser.parse_args()
    ensure_archive(args.archive)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run, [args.archive] * len(SEEDS), SEEDS))
    pd.concat(results).to_csv(args.out, index=False, lineterminator="\n")
