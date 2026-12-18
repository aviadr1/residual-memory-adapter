"""Replay archived operator forecasts, respecting forecast and actual file clocks."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
from pathlib import Path
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from residual_memory_adapter import ResidualMemoryAdapter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

from replay import BANKS, paired_interval  # noqa: E402

DAY = timedelta(days=1)
BEGIN = datetime(2024, 12, 1)
TEST = datetime(2025, 2, 1)


def archives(cache, extend=False):
    cache.mkdir(exist_ok=True, parents=True)
    forecasts, actuals = {}, {}
    sources = json.loads((HERE / "nyiso-sources.json").read_text())
    if extend:
        sources.update(json.loads((HERE / "nyiso-2026-sources.json").read_text()))
    for filename, digest in sources.items():
        product = filename[8:].split("_")[0]
        path = cache / filename
        if not path.exists():
            with urlopen(f"https://mis.nyiso.com/public/csv/{product}/{filename}", timeout=60) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Source revision for {filename}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source checksum for {filename}")
        with ZipFile(path) as z:
            for member in z.infolist():
                day = datetime.strptime(member.filename, "%Y%m%d" + product + ".csv")
                with z.open(member) as f:
                    rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))
                target = forecasts if product == "isolf" else actuals
                target[day] = datetime(*member.date_time), rows
    if forecasts.keys() != actuals.keys() or len(actuals) != (1065 if extend else 731):
        raise ValueError("Expected contiguous matched daily archives")
    return forecasts, actuals


def cutoff(day):
    return day - timedelta(hours=14)


def vintages(day, forecasts):
    eligible = []
    for lag in range(7):
        key = day - lag * DAY
        if key not in forecasts or forecasts[key][0] >= cutoff(day):
            continue
        rows = [r for r in forecasts[key][1] if r["Time Stamp"].startswith(day.strftime("%m/%d/%Y"))]
        if rows:
            eligible.append((key, rows))
        if len(eligible) == 2:
            break
    if not eligible:
        raise ValueError(f"No eligible forecast for {day}")
    return eligible[0], eligible[-1]


def align(day, latest, prior, actual, zones):
    """Use occurrence within zone to preserve both fall-back observations."""
    obs = {}
    for row in actual:
        stamp = datetime.strptime(row["Time Stamp"], "%m/%d/%Y %H:%M:%S")
        obs.setdefault((stamp, row["Name"]), []).append(row)
    if [r["Time Stamp"] for r in latest] != [r["Time Stamp"] for r in prior]:
        raise ValueError(f"Unmatched vintages on {day}")
    data, count = [], Counter()
    for cur, prev in zip(latest, prior, strict=True):
        stamp = datetime.strptime(cur["Time Stamp"], "%m/%d/%Y %H:%M")
        for i, zone in enumerate(zones):
            key = (stamp, zone.upper())
            matches = obs[key]
            if len(matches) > 1 and [r["Time Zone"] for r in matches] != ["EDT", "EST"]:
                raise ValueError(f"Unexpected repeated hour on {day}")
            row = matches[count[key]]
            count[key] += 1
            data.append([i, stamp.hour, day.weekday(), day.month, float(cur[zone]),
                         float(cur[zone]) - float(prev[zone]), float(cur["NYISO"]),
                         float(row["Integrated Load"])])
    if len(data) != len(actual) or len(latest) not in (23, 24, 25):
        raise ValueError(f"Unmatched timestamps on {day}")
    return np.asarray(data, dtype=float).T


def features(forecasts, actuals, extra_delay=timedelta(0)):
    days = sorted(actuals)
    zones = sorted(set(forecasts[days[0]][1][0]) - {"Time Stamp", "NYISO"})
    if len(zones) != 11:
        raise ValueError("Expected 11 zones")
    release = {d: max(d + DAY, actuals[d][0]) + extra_delay for d in days}
    frames, errors, by_zone, rows, fallback, peaks = [], [], {}, {}, [], {}
    n = 0
    for d in days:
        (key, cur), (_, prev) = vintages(d, forecasts)
        if key != d:
            fallback.append(d.date().isoformat())
        raw = align(d, cur, prev, actuals[d][1], zones)
        zone = raw[0].astype(int)
        forecast = raw[4].reshape(-1, 11)
        history = [by_zone[k] for k in by_zone if release[k] < cutoff(d)][-7:]
        bias = np.mean(history, axis=0) if history else np.zeros(11)
        frames.append(np.column_stack([raw[:-1].T, forecast.mean(axis=0)[zone],
                                       forecast.max(axis=0)[zone], bias[zone]]))
        errors.append(raw[-1] - raw[4])
        by_zone[d] = errors[-1].reshape(-1, 11).mean(axis=0)
        peaks[d] = int(raw[6][::11].argmax())
        rows[d] = np.arange(n, n + len(zone))
        n += len(zone)
    return np.vstack(frames).astype("f4"), np.concatenate(errors), rows, release, peaks, fallback


def fit(x, y, threads=2):
    return lgb.train(dict(objective="regression_l1", learning_rate=0.05,
                          num_leaves=31, num_threads=threads, deterministic=True,
                          force_col_wise=True, verbosity=-1, seed=42),
                     lgb.Dataset(x, label=y, categorical_feature=[0]), num_boost_round=100)


def replay(x, y, rows, release, peaks):
    days = sorted(rows)
    train = np.concatenate([rows[d] for d in days if d < BEGIN and release[d] < cutoff(BEGIN)])
    frozen = fit(x[train], y[train])
    models = {name: ResidualMemoryAdapter(
        frozen, x[train[-4096:]], task="regression", cat_features=[0],
        experts=BANKS[name], window_size=4000, seed=42) for name in ("global", "full")}
    pending = {}
    records = []
    for day in days:
        if day < BEGIN:
            continue
        # Training days are never ingested as out-of-sample residuals.
        for past in sorted(list(pending), key=lambda d: (release[d], d)):
            if release[past] >= cutoff(day):
                break
            idx, issued = rows[past], pending.pop(past)
            for name, model in models.items():
                model.update(x[idx], y[idx], t=idx, expert_preds=issued[name])
        if day.day == 1:
            idx = np.concatenate([rows[d] for d in days if release[d] < cutoff(day)])
            monthly = fit(x[idx], y[idx])
        idx = rows[day]
        q = x[idx]
        preds = dict(operator=np.zeros(len(q)), bias=q[:, -1],
                     frozen=frozen.predict(q), monthly=monthly.predict(q))
        issued = {}
        for name, model in models.items():
            preds[name], diag = model.predict_with_diagnostics(q, t=idx)
            issued[name] = diag["expert_preds"]
            np.testing.assert_array_equal(diag["base_pred"], preds["frozen"])
        np.testing.assert_array_equal(issued["global"], issued["full"][:3])
        pending[day] = issued
        if day >= TEST:
            for name, prediction in preds.items():
                err = prediction - y[idx]
                peak = err.reshape(-1, 11)[peaks[day]]
                records.append(dict(date=day.date().isoformat(), arm=name, n=len(idx),
                                    sae=abs(err).sum(), peak_bias=peak.mean()))
    return pd.DataFrame(records)


def summarize(frame, candidate="full"):
    daily = frame.pivot(index="date", columns="arm", values="sae").sort_index()
    if len(daily) != 334 or not np.isfinite(daily.values).all():
        raise ValueError("Incomplete evaluation")
    totals = frame.groupby("arm").sum(numeric_only=True)
    if not totals.n.eq(334 * 24 * 11).all():
        raise ValueError("Unequal zone-hour counts")
    mae = totals.sae / totals.n
    comparisons = {
        arm: dict(gain_pct=100 * (1 - mae[candidate] / mae[arm]),
                  ci95_pct=paired_interval(daily[arm].values, daily[candidate].values,
                                           block=7, squared=False))
        for arm in daily if arm != candidate
    }
    return {"zone_hours": int(totals.n.iloc[0]), "mae_mw": mae.to_dict(),
            "peak_bias_mw": frame.groupby("arm").peak_bias.mean().to_dict(),
            f"{candidate}_vs": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=Path("nyiso-losses.csv.gz"))
    args = parser.parse_args()
    *inputs, fallback = features(*archives(args.cache))
    with threadpool_limits(limits=1, user_api="blas"):
        losses = replay(*inputs)
    losses.to_csv(args.out, index=False)
    print(json.dumps(dict(fallback_dates=fallback, **summarize(losses)), indent=2, allow_nan=False))
