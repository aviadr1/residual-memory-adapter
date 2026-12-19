"""Online Martingale Hazard Calibration (OMHC) for delayed delivery forecasting.

Exploratory experimental track under benchmarks/add-on/delivery-pending-orders/.
Uses outstanding orders to estimate changes in delivery rates. This is a
plug-in approximation. Unbiased martingale increments are not guaranteed.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from residual_memory_adapter import PendingOrderAdapter

# The Olist loader and the shared LightGBM fit live in sibling folders.
STUDIES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIES / "common"), str(STUDIES / "delivery-olist")]

import olist  # noqa: E402
import replay  # noqa: E402

DAY = olist.DAY
N_REGIONS = 10  # First digit of Brazilian 5-digit ZIP prefix (0..9)


def zip_region(x: np.ndarray) -> np.ndarray:
    """Map customer_zip_code_prefix (column 0) to Brazil's 10 postal regions."""
    z = np.asarray(x[:, 0], dtype=float)
    r = np.floor(np.clip(z, 0.0, 99999.0) / 10000.0).astype(int)
    return np.clip(r, 0, N_REGIONS - 1)


def run_arm(data, seed, monthly, calibrated, start=olist.START, stop=olist.STOP,
            half_life=7., prior_global=50., prior_region=60., warmup_days=30, regional=True,
            fit_model=replay.fit, paired=False, *,
            regions=None, n_regions=N_REGIONS, frozen_end="2017-08-01", lag_days=0):
    """Replay one method end to end, including the same daily tree queries.

    With lag_days=L every closing time the forecaster learns from is L days old.
    """
    if isinstance(lag_days, bool) or not isinstance(lag_days, (int, np.integer)) or lag_days < 0:
        raise ValueError('lag_days must be an integer >= 0')
    lag = lag_days * DAY
    if paired and not calibrated:
        raise ValueError('Paired comparisons require calibration')
    x, bought, receipt, y, _ = data
    x32 = x.astype(np.float32)
    if calibrated:
        b = bought.to_numpy(dtype="datetime64[ns]")
        r = receipt.to_numpy(dtype="datetime64[ns]")
        regions = zip_region(x) if regions is None else np.asarray(regions)
        cache = np.full(len(y), np.nan)

    def update(d):
        active = slice(*bought.searchsorted([d - 31 * DAY, d]))
        adapter.update_day(d, b[active], r[active], cache[active], regions=regions[active])

    def predict(rows):
        return np.clip(model.predict(x32[rows], num_threads=1), 0., 30.)

    for day in pd.date_range(start, stop, inclusive="left"):
        s, e = bought.searchsorted([day, day + DAY])
        if day == start or (monthly and day.day == 1):
            end = bought.searchsorted(day - 30 * DAY - lag if monthly else frozen_end)
            model = fit_model(x[:end], y[:end], seed)
            if calibrated:
                adapter = PendingOrderAdapter(
                    predict(slice(0, end)), y[:end], r[:end], n_regions=n_regions,
                    half_life=half_life, prior_global=prior_global, prior_region=prior_region)
                # Reconstruct exposure under this model, using past orders only.
                first = day - lag - warmup_days * DAY
                past = slice(bought.searchsorted(first - 31 * DAY), s)
                cache[past] = predict(past)
                for d in pd.date_range(first, day - lag, inclusive="left"):
                    update(d)

        if calibrated:
            update(day - lag)
        if s == e:
            continue
        rows = slice(s, e)
        base = predict(rows)
        if calibrated:
            cache[rows] = base
            p = adapter.predict(base, regions=regions[rows] if regional else None)
        else:
            p = base
        if paired:
            global_pred = adapter.predict(base)
            yield day, rows, dict(bare=base, regional=p, global_only=global_pred)
        else:
            yield day, rows, p


def replay_omhc(data, seed, start, stop):
    """Run the matched arms for the cutoff and control tests."""
    records = {}
    for name, monthly in (("frozen", False), ("monthly", True)):
        for calibrated in (False, True):
            arm = f"omhc_{name}" if calibrated else f"{name}_check"
            for day, rows, p in run_arm(data, seed, monthly, calibrated, start, stop):
                records.setdefault(day, (day, rows, {}))[2][arm] = p
    return list(records.values())
