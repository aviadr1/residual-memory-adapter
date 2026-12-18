"""Offline tests for backlog.waiting_counts: brute force, errors, leak property, with_counts."""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]

import backlog  # noqa: E402

DAY = pd.Timedelta(days=1)


def stream(n, seed, days=45, n_regions=3, step_hours=False):
    """Random filings with same-day rows, timeouts at exactly bought + 30d and closures at midnights."""
    rng = np.random.default_rng(seed)
    hours = rng.integers(0, 24 * days if not step_hours else days, n)
    bought = pd.Timestamp("2021-03-01") + pd.to_timedelta(np.sort(hours) * (1 if not step_hours else 24), unit="h")
    # Closing delay in whole hours: 0 and exactly 30 days (timeouts and real closures at 30d) are common.
    delay = rng.choice([0, 1, 24, 7 * 24, 29 * 24, 30 * 24], n) + rng.integers(0, 3, n) * rng.integers(0, 12, n)
    delay = np.minimum(delay, 30 * 24)
    receipt = bought + pd.to_timedelta(delay, unit="h")
    return bought, receipt, rng.integers(0, n_regions, n), n_regions


def brute(bought, receipt, regions):
    out = np.zeros((len(bought), 6))
    for i in range(len(bought)):
        d = bought[i].normalize()
        for k, same in enumerate([np.ones(len(bought), bool), regions == regions[i]]):
            for j in np.flatnonzero(same):
                out[i, 3 * k] += bought[j] < d <= receipt[j]
                out[i, 3 * k + 1] += d - 7 * DAY <= receipt[j] < d and receipt[j] < bought[j] + 30 * DAY
                out[i, 3 * k + 2] += d - 7 * DAY <= bought[j] < d
    return out


@pytest.mark.parametrize("seed", range(8))
def test_matches_brute_force(seed):
    bought, receipt, regions, k = stream(120, seed, step_hours=seed % 2 == 1)
    got = backlog.waiting_counts(bought, receipt, regions, k)
    assert got.shape == (120, 6) and got.dtype == np.float64
    np.testing.assert_array_equal(got, brute(bought, receipt, regions))


def test_same_day_region_rows_equal_and_timeouts_not_closures():
    bought = pd.DatetimeIndex(["2021-01-01 01:00", "2021-01-01 23:00", "2021-01-02 05:00", "2021-02-01 00:00"])
    receipt = pd.DatetimeIndex(["2021-01-31 01:00", "2021-01-01 23:00", "2021-01-02 06:00", "2021-02-01 00:00"])
    got = backlog.waiting_counts(bought, receipt, np.array([0, 0, 0, 0]), 1)
    np.testing.assert_array_equal(got[0], got[1])
    # Feb 1: row 0 timed out at exactly bought + 30d (a timeout, not a closure) and is no longer open.
    assert list(got[3]) == [0, 0, 0] * 2  # row 0's timeout on Jan 31 is inside the week but not a closure
    assert list(got[2]) == [1, 1, 2] * 2  # D = Jan 2: row 0 open; row 1 closed; two filed on Jan 1
    assert backlog.COLUMNS == ("open_all", "closed7_all", "filed7_all", "open_region", "closed7_region", "filed7_region")


def test_regions_are_counted_apart():
    bought = pd.DatetimeIndex(["2021-01-01", "2021-01-01", "2021-01-02"])
    receipt = bought + pd.to_timedelta([10, 10, 10], unit="D")
    got = backlog.waiting_counts(bought, receipt, np.array([0, 1, 1]), 2)
    assert list(got[2]) == [2, 0, 2, 1, 0, 1]


def test_empty_input():
    empty = pd.DatetimeIndex([])
    got = backlog.waiting_counts(empty, empty, np.array([], dtype=int), 3)
    assert got.shape == (0, 6) and got.dtype == np.float64


def test_errors():
    bought, receipt, regions, k = stream(20, 0)
    good = (bought, receipt, regions, k)
    backlog.waiting_counts(*good)
    nat = receipt.to_series().reset_index(drop=True)
    nat[3] = pd.NaT
    bad = {
        "length": (bought, receipt[:-1], regions, k),
        "length regions": (bought, receipt, regions[:-1], k),
        "order": (bought[::-1], receipt, regions, k),
        "NaT receipt": (bought, pd.DatetimeIndex(nat), regions, k),
        "NaT bought": (pd.DatetimeIndex(bought.to_series().where(np.arange(20) != 0)), receipt, regions, k),
        "before": (bought, bought - pd.Timedelta(hours=1), regions, k),
        "after": (bought, bought + 30 * DAY + pd.Timedelta(seconds=1), regions, k),
        "negative region": (bought, receipt, regions - 1, k),
        "region too big": (bought, receipt, regions + k, k),
        "float region": (bought, receipt, regions.astype(float), k),
    }
    for name, args in bad.items():
        with pytest.raises(ValueError):
            backlog.waiting_counts(*args)
        print("rejected", name)


def test_receipts_from_cutoff_do_not_change_earlier_rows():
    bought, receipt, regions, k = stream(300, 5)
    cutoff = pd.Timestamp("2021-03-20")
    rng = np.random.default_rng(1)
    later = np.flatnonzero(receipt >= cutoff)
    other = receipt.to_numpy().copy()
    # Any new value >= cutoff that stays in [bought, bought + 30d].
    low, high = bought[later].where(bought[later] > cutoff, cutoff), bought[later] + 30 * DAY
    other[later] = (low + (high - low) * rng.random(len(later))).floor("s").to_numpy()
    other = pd.DatetimeIndex(other)
    assert (other[later] != receipt[later]).any()
    a, b = backlog.waiting_counts(bought, receipt, regions, k), backlog.waiting_counts(bought, other, regions, k)
    seen = bought.normalize() <= cutoff
    assert seen.any() and (~seen).any() and (a[seen] == b[seen]).all() and (a[~seen] != b[~seen]).any()


def test_with_counts_appends_six_columns_last():
    bought, receipt, regions, k = stream(50, 2)
    x = np.arange(100.).reshape(50, 2)
    y = (receipt - bought) / DAY
    out = backlog.with_counts((x, bought, receipt, y, np.full(50, np.nan)), regions, k)
    assert out[0].shape == (50, 8) and (out[0][:, :2] == x).all()
    np.testing.assert_array_equal(out[0][:, 2:], backlog.waiting_counts(bought, receipt, regions, k))
    assert out[1] is bought and out[2] is receipt and out[3] is y


def test_a_few_million_rows_take_seconds():
    n = 2_500_000
    rng = np.random.default_rng(0)
    bought = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 1461 * 86_400, n)), unit="s")
    receipt = bought + pd.to_timedelta(rng.integers(0, 30 * 86_400, n), unit="s")
    t = time.perf_counter()
    got = backlog.waiting_counts(bought, receipt, rng.integers(0, 77, n), 77)
    assert got.shape == (n, 6) and time.perf_counter() - t < 60
