"""Independent as-of simulation auditing the multi-year NYISO replication study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import urllib.request
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ZONES = (
    "Capitl",
    "Centrl",
    "Dunwod",
    "Genese",
    "Hud Vl",
    "Longil",
    "Mhk Vl",
    "Millwd",
    "N.Y.C.",
    "North",
    "West",
)
ZONE_UPPER = tuple(z.upper() for z in ZONES)

ARMS = (
    "operator",
    "bias_7d",
    "frozen_tree",
    "monthly_tree",
    "linear_13",
    "monthly_tree_plus_13",
    "monthly_tree_with_13_features",
    "frozen_tree_plus_13",
)
PRIMARY_YEARS = (2022, 2023, 2024)
SCORED_YEARS = (2022, 2023, 2024, 2025, 2026)
WINDOWS = (7, 28, 91)

CONTRASTS = (
    ("linear_13", "operator"),
    ("linear_13", "bias_7d"),
    ("linear_13", "frozen_tree"),
    ("linear_13", "monthly_tree"),
    ("frozen_tree_plus_13", "frozen_tree"),
    ("frozen_tree_plus_13", "monthly_tree"),
    ("frozen_tree_plus_13", "linear_13"),
    ("monthly_tree_plus_13", "monthly_tree"),
    ("monthly_tree_plus_13", "monthly_tree_with_13_features"),
    ("monthly_tree_with_13_features", "monthly_tree"),
    ("monthly_tree", "frozen_tree"),
    ("monthly_tree_plus_13", "linear_13"),
)

NYISO_BASE_URL = "https://mis.nyiso.com/public/csv"


def expected_archive_names() -> list[str]:
    names: list[str] = []
    for year in range(2019, 2027):
        last_month = 11 if year == 2026 else 12
        for month in range(1, last_month + 1):
            ym = f"{year:04d}{month:02d}01"
            names.append(f"{ym}isolf_csv.zip")
            names.append(f"{ym}palIntegrated_csv.zip")
    return names


def fetch_archives(cache: Path, names: list[str] | None = None) -> dict[str, str]:
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    archive_list = expected_archive_names() if names is None else list(names)
    digests: dict[str, str] = {}
    for name in archive_list:
        path = cache / name
        if not path.exists():
            product = name[8:].split("_", 1)[0]
            url = f"{NYISO_BASE_URL}/{product}/{name}"
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        else:
            data = path.read_bytes()
        digests[name] = hashlib.sha256(data).hexdigest()
    return digests


def load_archives(
    cache: Path,
    names: list[str] | None = None,
    expect_days: int | None = 2891,
) -> tuple[
    dict[datetime, tuple[datetime, list[dict[str, str]]]],
    dict[datetime, tuple[datetime, list[dict[str, str]]]],
    dict[str, str],
]:
    cache = Path(cache)
    digests = fetch_archives(cache, names=names)
    forecasts: dict[datetime, tuple[datetime, list[dict[str, str]]]] = {}
    actuals: dict[datetime, tuple[datetime, list[dict[str, str]]]] = {}

    for name in sorted(digests):
        is_forecast = "isolf" in name
        target = forecasts if is_forecast else actuals
        with zipfile.ZipFile(cache / name, "r") as zf:
            for info in zf.infolist():
                if not info.filename.endswith(".csv"):
                    continue
                day = datetime.strptime(Path(info.filename).name[:8], "%Y%m%d")
                mtime = datetime(*info.date_time)
                with zf.open(info, "r") as fh:
                    rows = list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig")))
                target[day] = (mtime, rows)

    if set(forecasts) != set(actuals):
        raise ValueError("Forecast and actual archives cover different dates")
    days = sorted(forecasts)
    if not days:
        raise ValueError("Archives contain no days")
    for prev, curr in itertools.pairwise(days):
        if curr - prev != timedelta(days=1):
            raise ValueError(f"Non-contiguous days between {prev.date()} and {curr.date()}")
    if expect_days is not None and len(days) != expect_days:
        raise ValueError(f"Expected {expect_days} days, found {len(days)}")
    return forecasts, actuals, digests


def cutoff(day: datetime) -> datetime:
    return day - timedelta(hours=14)


def as_of(
    forecast_times: dict[datetime, datetime],
    actual_times: dict[datetime, datetime],
    day: datetime,
    delay_days: int = 0,
) -> tuple[set[datetime], set[datetime]]:
    cut = cutoff(day)
    delay = timedelta(days=delay_days)
    vis_forecasts = {k for k, t in forecast_times.items() if t < cut}
    vis_actuals = {
        k for k, t in actual_times.items() if max(k + timedelta(days=1), t) + delay < cut
    }
    return vis_forecasts, vis_actuals


def _select_vintages(
    day: datetime,
    vis_forecasts: set[datetime],
    forecasts: dict[datetime, tuple[datetime, list[dict[str, str]]]],
) -> tuple[datetime, list[dict[str, str]], list[dict[str, str]], bool]:
    prefix = day.strftime("%m/%d/%Y")
    found: list[tuple[datetime, list[dict[str, str]]]] = []
    for offset in range(7):
        start_day = day - timedelta(days=offset)
        if start_day not in vis_forecasts:
            continue
        _, rows = forecasts[start_day]
        day_rows = [r for r in rows if r["Time Stamp"].startswith(prefix)]
        if day_rows:
            found.append((start_day, day_rows))
            if len(found) == 2:
                break
    if not found:
        raise ValueError(f"No visible forecast vintage for {day.date()}")
    latest_day, latest_rows = found[0]
    _, prior_rows = found[1] if len(found) == 2 else found[0]
    if len(latest_rows) != len(prior_rows):
        raise ValueError(f"Mismatched vintage row counts for {day.date()}")
    if [r["Time Stamp"] for r in latest_rows] != [r["Time Stamp"] for r in prior_rows]:
        raise ValueError(f"Mismatched vintage timestamps for {day.date()}")
    if len(latest_rows) not in (23, 24, 25):
        raise ValueError(f"Unexpected hour count {len(latest_rows)} for {day.date()}")
    return latest_day, latest_rows, prior_rows, latest_day != day


def _build_day_features(
    day: datetime,
    latest_rows: list[dict[str, str]],
    prior_rows: list[dict[str, str]],
    bias_7d: np.ndarray,
) -> tuple[np.ndarray, list[int], np.ndarray, int]:
    n_hours = len(latest_rows)
    hours = [int(r["Time Stamp"][11:13]) for r in latest_rows]
    latest_mw = np.empty((n_hours, len(ZONES)), dtype=np.float64)
    prior_mw = np.empty((n_hours, len(ZONES)), dtype=np.float64)
    nyiso_mw = np.empty(n_hours, dtype=np.float64)
    for h_pos, (l_row, p_row) in enumerate(zip(latest_rows, prior_rows)):
        nyiso_mw[h_pos] = float(l_row["NYISO"])
        for z_idx, zone in enumerate(ZONES):
            latest_mw[h_pos, z_idx] = float(l_row[zone])
            prior_mw[h_pos, z_idx] = float(p_row[zone])

    peak_pos = int(np.argmax(nyiso_mw))
    zone_mean = latest_mw.mean(axis=0)
    zone_max = latest_mw.max(axis=0)
    diff_mw = latest_mw - prior_mw

    x = np.empty((n_hours * len(ZONES), 10), dtype=np.float32)
    weekday = float(day.weekday())
    month = float(day.month)
    idx = 0
    for h_pos, hour in enumerate(hours):
        statewide = nyiso_mw[h_pos]
        for z_idx in range(len(ZONES)):
            x[idx, 0] = z_idx
            x[idx, 1] = hour
            x[idx, 2] = weekday
            x[idx, 3] = month
            x[idx, 4] = latest_mw[h_pos, z_idx]
            x[idx, 5] = diff_mw[h_pos, z_idx]
            x[idx, 6] = statewide
            x[idx, 7] = zone_mean[z_idx]
            x[idx, 8] = zone_max[z_idx]
            x[idx, 9] = bias_7d[z_idx]
            idx += 1
    return x, hours, latest_mw.reshape(-1), peak_pos


def _align_actuals(
    day: datetime,
    hours: list[int],
    actual_rows: list[dict[str, str]],
) -> np.ndarray:
    grouped: dict[tuple[int, str], list[tuple[str, float]]] = {}
    for row in actual_rows:
        hour = int(row["Time Stamp"][11:13])
        key = (hour, row["Name"])
        grouped.setdefault(key, []).append((row["Time Zone"], float(row["Integrated Load"])))

    out = np.empty(len(hours) * len(ZONES), dtype=np.float64)
    seen_hour: dict[int, int] = {}
    used = 0
    idx = 0
    for hour in hours:
        occ = seen_hour.get(hour, 0)
        seen_hour[hour] = occ + 1
        for z_upper in ZONE_UPPER:
            entries = grouped.get((hour, z_upper))
            if entries is None or occ >= len(entries):
                raise ValueError(f"Missing actual for {day.date()} hour {hour} zone {z_upper}")
            if len(entries) == 2 and (entries[0][0] != "EDT" or entries[1][0] != "EST"):
                raise ValueError(f"Unexpected repeated-hour TZ order on {day.date()}: {entries}")
            out[idx] = entries[occ][1]
            idx += 1
            used += 1
    if used != len(actual_rows):
        raise ValueError(
            f"Actual row count mismatch on {day.date()}: used {used} of {len(actual_rows)}"
        )
    return out


def _day_profile(hours: list[int], values: np.ndarray) -> np.ndarray:
    grid = values.reshape(len(hours), len(ZONES))
    profile = np.full((24, len(ZONES)), np.nan, dtype=np.float64)
    counts = np.zeros(24, dtype=np.int64)
    sums = np.zeros((24, len(ZONES)), dtype=np.float64)
    for h_pos, hour in enumerate(hours):
        sums[hour] += grid[h_pos]
        counts[hour] += 1
    present = counts > 0
    profile[present] = sums[present] / counts[present, None]
    return profile


def _memory_features(
    hours: list[int],
    col5: np.ndarray,
    hist_profiles: list[np.ndarray],
) -> np.ndarray:
    n_hours = len(hours)
    n_zones = len(ZONES)
    z = np.zeros((n_hours * n_zones, 13), dtype=np.float64)
    z[:, 0] = col5
    if not hist_profiles:
        return z

    stack = np.stack(hist_profiles[-91:], axis=0)
    hour_idx = np.asarray(hours, dtype=np.int64)
    col = 1
    for w in WINDOWS:
        sub = stack[-w:]
        z_mean = np.nanmean(sub, axis=(0, 1))
        h_mean = np.nanmean(sub, axis=0)
        z_med = np.nanmedian(sub, axis=(0, 1))
        h_med = np.nanmedian(sub, axis=0)
        z[:, col] = np.tile(z_mean, n_hours)
        z[:, col + 1] = h_mean[hour_idx].reshape(-1)
        z[:, col + 2] = np.tile(z_med, n_hours)
        z[:, col + 3] = h_med[hour_idx].reshape(-1)
        col += 4
    return z


def fit_smooth_l1(z: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Minimize mean(sqrt((z @ w - t)^2 + 1)) from w=0 via damped Newton."""
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(t))):
        raise ValueError("Non-finite input to smooth absolute loss fit")
    n_rows, n_cols = z.shape
    w = np.zeros(n_cols, dtype=np.float64)
    eye = np.eye(n_cols, dtype=np.float64)

    for _ in range(200):
        e = z @ w - t
        s = np.hypot(e, 1.0)
        obj = float(np.mean(s))
        grad = (z.T @ (e / s)) / n_rows
        if float(np.max(np.abs(grad))) < 1e-10:
            break
        inv_s3 = 1.0 / (s * s * s)
        hess = (z.T * inv_s3) @ z / n_rows

        step = None
        for damp in (0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1.0):
            try:
                cand = np.linalg.solve(hess + damp * eye, -grad)
            except np.linalg.LinAlgError:
                continue
            if float(grad @ cand) < 0.0:
                step = cand
                break
        if step is None:
            step = -grad

        slope = float(grad @ step)
        alpha = 1.0
        while alpha > 1e-12:
            w_try = w + alpha * step
            obj_try = float(np.mean(np.hypot(z @ w_try - t, 1.0)))
            if obj_try <= obj + 1e-4 * alpha * slope:
                w = w_try
                break
            alpha *= 0.5
        else:
            break

    e_final = z @ w - t
    s_final = np.hypot(e_final, 1.0)
    grad_norm = float(np.max(np.abs((z.T @ (e_final / s_final)) / n_rows)))
    if not np.all(np.isfinite(w)) or grad_norm > 1e-6:
        raise RuntimeError(f"Smooth L1 fit failed to converge (grad_inf={grad_norm:.3e})")
    return w


def fit_tree(x: np.ndarray, y: np.ndarray, rounds: int = 100) -> lgb.Booster:
    params = {
        "objective": "regression_l1",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "num_threads": 1,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
        "seed": 42,
    }
    ds = lgb.Dataset(x, label=y, categorical_feature=[0])
    return lgb.train(params, ds, num_boost_round=rounds)


def block_interval(control: np.ndarray | list[float], candidate: np.ndarray | list[float]) -> list[float]:
    ctrl = np.asarray(control, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    n = len(ctrl)
    if n == 0 or len(cand) != n:
        raise ValueError("control and candidate must be non-empty arrays of equal length")
    blocks = math.ceil(n / 7)
    rng = np.random.default_rng(42)
    starts = rng.integers(n, size=(10000, blocks))
    idx = (starts[:, :, None] + np.arange(7)).reshape(10000, -1)[:, :n] % n
    stat = 100.0 * (1.0 - cand[idx].sum(axis=1) / ctrl[idx].sum(axis=1))
    lo, hi = np.quantile(stat, [0.025, 0.975])
    return [float(lo), float(hi)]


def simulate_delay(
    forecasts: dict[datetime, tuple[datetime, list[dict[str, str]]]],
    actuals: dict[datetime, tuple[datetime, list[dict[str, str]]]],
    delay_days: int = 0,
    scored_years: tuple[int, ...] = SCORED_YEARS,
    rounds: int = 100,
    end_day: datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[datetime, np.ndarray]], list[str]]:
    forecast_times = {d: t for d, (t, _) in forecasts.items()}
    actual_times = {d: t for d, (t, _) in actuals.items()}
    all_days = sorted(d for d in forecasts if end_day is None or d <= end_day)

    scored_set = set(scored_years)
    run_years = scored_set | {min(scored_years) - 1}

    # Fixed per-day records stored once issued; future days access only keys in vis_actuals.
    day_x: dict[datetime, np.ndarray] = {}
    day_z: dict[datetime, np.ndarray] = {}
    day_y: dict[datetime, np.ndarray] = {}
    day_y_zmean: dict[datetime, np.ndarray] = {}
    day_y_prof: dict[datetime, np.ndarray] = {}
    day_vis_in_year: dict[datetime, int] = {}

    res_monthly: dict[datetime, np.ndarray] = {}
    res_monthly_prof: dict[datetime, np.ndarray] = {}
    res_monthly_rfit: dict[datetime, np.ndarray] = {}
    res_frozen: dict[datetime, np.ndarray] = {}
    res_frozen_prof: dict[datetime, np.ndarray] = {}
    res_frozen_rfit: dict[datetime, np.ndarray] = {}

    frozen_model: lgb.Booster | None = None
    monthly_model: lgb.Booster | None = None
    monthly_13_model: lgb.Booster | None = None
    linear_13_w: np.ndarray | None = None
    monthly_addon_w: np.ndarray | None = None
    frozen_addon_w: np.ndarray | None = None

    predictions: dict[str, dict[datetime, np.ndarray]] = {arm: {} for arm in ARMS}
    loss_rows: list[dict[str, object]] = []
    fallback_dates: list[str] = []

    for day in all_days:
        vis_f, vis_a = as_of(forecast_times, actual_times, day, delay_days=delay_days)
        vis_a_sorted = sorted(k for k in vis_a if k in day_y)

        _, latest_rows, prior_rows, is_fallback = _select_vintages(day, vis_f, forecasts)
        if is_fallback:
            fallback_dates.append(day.strftime("%Y-%m-%d"))

        if vis_a_sorted:
            bias_7d = np.mean([day_y_zmean[k] for k in vis_a_sorted[-7:]], axis=0)
        else:
            bias_7d = np.zeros(len(ZONES), dtype=np.float64)

        x_d, hours, latest_flat, peak_pos = _build_day_features(
            day, latest_rows, prior_rows, bias_7d
        )
        col5 = x_d[:, 5].astype(np.float64)
        z_d = _memory_features(hours, col5, [day_y_prof[k] for k in vis_a_sorted[-91:]])

        day_x[day] = x_d
        day_z[day] = z_d
        same_year_vis = [k for k in vis_a_sorted if k.year == day.year]
        day_vis_in_year[day] = len(same_year_vis)

        preds_day: dict[str, np.ndarray] | None = None
        b_frozen: np.ndarray | None = None
        b_monthly: np.ndarray | None = None

        if day.year in run_years:
            year = day.year
            win_start = datetime(year - 2, 1, 1)
            jan1 = datetime(year, 1, 1)
            tree_days = [k for k in vis_a_sorted if k >= win_start]

            if day == jan1:
                x_tr = np.vstack([day_x[k] for k in tree_days])
                y_tr = np.concatenate([day_y[k] for k in tree_days])
                frozen_model = fit_tree(x_tr, y_tr, rounds=rounds)

            if day.day == 1:
                x_tr = np.vstack([day_x[k] for k in tree_days])
                y_tr = np.concatenate([day_y[k] for k in tree_days])
                monthly_model = fit_tree(x_tr, y_tr, rounds=rounds)

            assert frozen_model is not None and monthly_model is not None
            b_frozen = np.asarray(frozen_model.predict(x_d, num_threads=1), dtype=np.float64)
            b_monthly = np.asarray(monthly_model.predict(x_d, num_threads=1), dtype=np.float64)

            if len(same_year_vis) >= 91:
                res_monthly_rfit[day] = _memory_features(
                    hours, col5, [res_monthly_prof[k] for k in same_year_vis[-91:]]
                )
                res_frozen_rfit[day] = _memory_features(
                    hours, col5, [res_frozen_prof[k] for k in same_year_vis[-91:]]
                )

            if year in scored_set:
                if day.day == 1:
                    x13_tr = np.vstack(
                        [np.hstack([day_x[k], day_z[k].astype(np.float32)]) for k in tree_days]
                    )
                    y_tr = np.concatenate([day_y[k] for k in tree_days])
                    monthly_13_model = fit_tree(x13_tr, y_tr, rounds=rounds)

                if day == jan1:
                    prev_days = [k for k in vis_a_sorted if k.year == year - 1]
                    linear_13_w = fit_smooth_l1(
                        np.vstack([day_z[k] for k in prev_days]),
                        np.concatenate([day_y[k] for k in prev_days]),
                    )
                    addon_days = [k for k in prev_days if day_vis_in_year[k] >= 91]
                    monthly_addon_w = fit_smooth_l1(
                        np.vstack([res_monthly_rfit[k] for k in addon_days]),
                        np.concatenate([res_monthly[k] for k in addon_days]),
                    )
                    frozen_addon_w = fit_smooth_l1(
                        np.vstack([res_frozen_rfit[k] for k in addon_days]),
                        np.concatenate([res_frozen[k] for k in addon_days]),
                    )

                assert monthly_13_model is not None
                assert linear_13_w is not None
                assert monthly_addon_w is not None
                assert frozen_addon_w is not None

                pair_vis = [k for k in vis_a_sorted if k.year in (year - 1, year)]
                r_monthly_d = _memory_features(
                    hours, col5, [res_monthly_prof[k] for k in pair_vis[-91:]]
                )
                r_frozen_d = _memory_features(
                    hours, col5, [res_frozen_prof[k] for k in pair_vis[-91:]]
                )
                x13_d = np.hstack([x_d, z_d.astype(np.float32)])

                preds_day = {
                    "operator": np.zeros(len(x_d), dtype=np.float64),
                    "bias_7d": x_d[:, 9].astype(np.float64),
                    "frozen_tree": b_frozen,
                    "monthly_tree": b_monthly,
                    "linear_13": z_d @ linear_13_w,
                    "monthly_tree_plus_13": b_monthly + r_monthly_d @ monthly_addon_w,
                    "monthly_tree_with_13_features": np.asarray(
                        monthly_13_model.predict(x13_d, num_threads=1), dtype=np.float64
                    ),
                    "frozen_tree_plus_13": b_frozen + r_frozen_d @ frozen_addon_w,
                }
                for arm, pred in preds_day.items():
                    predictions[arm][day] = pred

        # Actuals for `day` are read strictly after all predictions for `day` are issued.
        _, actual_rows = actuals[day]
        actual_flat = _align_actuals(day, hours, actual_rows)
        y_d = actual_flat - latest_flat
        day_y[day] = y_d
        day_y_zmean[day] = y_d.reshape(len(hours), len(ZONES)).mean(axis=0)
        day_y_prof[day] = _day_profile(hours, y_d)

        if b_monthly is not None and b_frozen is not None:
            rm = y_d - b_monthly
            rf = y_d - b_frozen
            res_monthly[day] = rm
            res_monthly_prof[day] = _day_profile(hours, rm)
            res_frozen[day] = rf
            res_frozen_prof[day] = _day_profile(hours, rf)

        if preds_day is not None:
            date_str = day.strftime("%Y-%m-%d")
            n_rows = len(y_d)
            p_start = peak_pos * len(ZONES)
            p_end = p_start + len(ZONES)
            y_peak = y_d[p_start:p_end]
            for arm in ARMS:
                c = preds_day[arm]
                err = c - y_d
                loss_rows.append(
                    {
                        "delay_days": delay_days,
                        "date": date_str,
                        "arm": arm,
                        "n": n_rows,
                        "sae": float(np.sum(np.abs(err))),
                        "peak_bias": float(np.mean(c[p_start:p_end] - y_peak)),
                    }
                )

    frame = pd.DataFrame(
        loss_rows, columns=["delay_days", "date", "arm", "n", "sae", "peak_bias"]
    )
    return frame, predictions, fallback_dates


def summarize_scope(frame: pd.DataFrame) -> dict[str, object]:
    by_arm: dict[str, pd.DataFrame] = {}
    for arm in ARMS:
        sub = frame[frame["arm"] == arm].sort_values("date")
        by_arm[arm] = sub
    days = len(by_arm[ARMS[0]])
    zone_hours = int(by_arm[ARMS[0]]["n"].sum())
    mae_mw = {arm: float(by_arm[arm]["sae"].sum() / zone_hours) for arm in ARMS}

    contrasts: dict[str, dict[str, dict[str, object]]] = {}
    for cand, ctrl in CONTRASTS:
        gain = 100.0 * (1.0 - mae_mw[cand] / mae_mw[ctrl])
        ci = block_interval(
            by_arm[ctrl]["sae"].to_numpy(dtype=np.float64),
            by_arm[cand]["sae"].to_numpy(dtype=np.float64),
        )
        contrasts.setdefault(cand, {})[ctrl] = {"gain_pct": float(gain), "ci95_pct": ci}

    return {
        "days": days,
        "zone_hours": zone_hours,
        "mae_mw": mae_mw,
        "contrasts": contrasts,
    }


def summarize_delay(frame: pd.DataFrame) -> dict[str, object]:
    years: dict[str, dict[str, object]] = {}
    for year in SCORED_YEARS:
        prefix = f"{year:04d}-"
        years[str(year)] = summarize_scope(frame[frame["date"].str.startswith(prefix)])
    pooled_mask = frame["date"].str[:4].isin({str(y) for y in PRIMARY_YEARS})
    pooled = summarize_scope(frame[pooled_mask])
    return {"years": years, "pooled_2022_2024": pooled}


def accuracy_verdicts(delay_summary: dict[str, object]) -> dict[str, dict[str, bool]]:
    pooled_c = delay_summary["pooled_2022_2024"]["contrasts"]
    years_s = delay_summary["years"]

    def _claim1(cand: str) -> dict[str, bool]:
        lo_m = pooled_c[cand]["monthly_tree"]["ci95_pct"][0]
        lo_f = pooled_c[cand]["frozen_tree"]["ci95_pct"][0]
        consistent = all(
            years_s[str(y)]["contrasts"][cand]["monthly_tree"]["gain_pct"] >= -0.5
            and years_s[str(y)]["contrasts"][cand]["frozen_tree"]["gain_pct"] > 0.0
            for y in PRIMARY_YEARS
        )
        return {
            "noninferior_to_monthly_tree": bool(lo_m >= -0.5),
            "superior_to_monthly_tree": bool(lo_m > 0.0),
            "beats_frozen_tree": bool(lo_f > 0.0),
            "consistent_across_years": bool(consistent),
        }

    lo_add_m = pooled_c["monthly_tree_plus_13"]["monthly_tree"]["ci95_pct"][0]
    lo_add_fc = pooled_c["monthly_tree_plus_13"]["monthly_tree_with_13_features"]["ci95_pct"][0]
    lo_fc_m = pooled_c["monthly_tree_with_13_features"]["monthly_tree"]["ci95_pct"][0]
    add_consistent = all(
        years_s[str(y)]["contrasts"]["monthly_tree_plus_13"]["monthly_tree"]["gain_pct"] > 0.0
        for y in PRIMARY_YEARS
    )
    claim2 = {
        "beats_monthly_tree": bool(lo_add_m > 0.0),
        "consistent_across_years": bool(add_consistent),
        "beats_feature_control": bool(lo_add_fc > 0.0),
        "feature_control_beats_monthly_tree": bool(lo_fc_m > 0.0),
    }

    return {
        "claim_1": _claim1("linear_13"),
        "claim_1_tree_variant": _claim1("frozen_tree_plus_13"),
        "claim_2": claim2,
    }


def run_audit(cache: Path, output_dir: Path, rounds: int = 100) -> dict[str, object]:
    forecasts, actuals, digests = load_archives(cache)
    losses_0, _, _ = simulate_delay(forecasts, actuals, delay_days=0, rounds=rounds)
    losses_1, _, _ = simulate_delay(forecasts, actuals, delay_days=1, rounds=rounds)

    summary_0 = summarize_delay(losses_0)
    summary_1 = summarize_delay(losses_1)
    result: dict[str, object] = {
        "archive_sha256": digests,
        "delay_0": summary_0,
        "delay_1": summary_1,
        "verdicts": {
            "delay_0": accuracy_verdicts(summary_0),
            "delay_1": accuracy_verdicts(summary_1),
        },
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    losses = pd.concat([losses_0, losses_1], ignore_index=True)
    losses.to_csv(
        output_dir / "nyiso-multiyear-audit-losses.csv.gz",
        index=False,
        compression="gzip",
    )
    (output_dir / "nyiso-multiyear-audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run independent NYISO multi-year audit.")
    parser.add_argument("--cache", type=Path, required=True, help="Archive cache directory.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Output directory for audit result files.",
    )
    args = parser.parse_args(argv)
    run_audit(args.cache.expanduser(), args.output.expanduser())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
