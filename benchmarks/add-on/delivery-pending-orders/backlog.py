"""Causal waiting counts: how many requests are open, closing and arriving at each filing midnight.

Shared by the Olist control and the city runs. Pure numpy, no data and no network.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ("open_all", "closed7_all", "filed7_all", "open_region", "closed7_region", "filed7_region")
_DAY = 86_400 * 10**9  # nanoseconds


def _counts(b, r, closed, day):
    """Open, closed-in-7-days and filed-in-7-days at each midnight in `day` over the given rows."""
    r_sorted, c_sorted = np.sort(r), np.sort(r[closed])
    week = day - 7 * _DAY
    return np.column_stack([
        np.searchsorted(b, day) - np.searchsorted(r_sorted, day),  # receipt >= bought, so r < D implies b < D
        np.searchsorted(c_sorted, day) - np.searchsorted(c_sorted, week),
        np.searchsorted(b, day) - np.searchsorted(b, week)])


def waiting_counts(bought, receipt, regions, n_regions) -> np.ndarray:
    """Return an (n, 6) float64 array, columns `COLUMNS`, counted at midnight of each row's filing day."""
    b, r = pd.DatetimeIndex(bought), pd.DatetimeIndex(receipt)
    ids = np.asarray(regions)
    if not len(b) == len(r) == len(ids):
        raise ValueError("bought, receipt and regions must have the same length")
    if b.isna().any() or r.isna().any():
        raise ValueError("bought and receipt must not contain NaT")
    b, r = b.as_unit("ns").asi8, r.as_unit("ns").asi8
    if np.any(np.diff(b) < 0):
        raise ValueError("bought must be non-decreasing")
    if np.any(r < b) or np.any(r > b + 30 * _DAY):
        raise ValueError("receipt must lie in [bought, bought + 30 days]")
    if len(ids) and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= n_regions):
        raise ValueError("regions must be integers in [0, n_regions)")
    out = np.zeros((len(b), 6))
    if not len(b):
        return out
    day = b - b % _DAY
    closed = r < b + 30 * _DAY  # a timeout is not a closure
    # Each count is a difference of searchsorted positions in sorted arrays, once per distinct day.
    days, back = np.unique(day, return_inverse=True)
    out[:, :3] = _counts(b, r, closed, days)[back]
    for g in np.unique(ids):
        rows = np.flatnonzero(ids == g)
        days, back = np.unique(day[rows], return_inverse=True)
        out[rows, 3:] = _counts(b[rows], r[rows], closed[rows], days)[back]
    return out


def with_counts(data, regions, n_regions) -> tuple:
    """`data` with the six waiting-count columns appended last to x."""
    x, bought, receipt, y, quote = data
    return np.column_stack([x, waiting_counts(bought, receipt, regions, n_regions)]), bought, receipt, y, quote
