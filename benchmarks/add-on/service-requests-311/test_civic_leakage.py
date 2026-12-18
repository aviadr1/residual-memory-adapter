"""Leakage gate every real 311 stream passes before any city score is computed.

`check_stream` reruns the arms on altered copies of a stream and demands bit-identical forecasts
wherever the alteration must not be visible. `python test_civic_leakage.py [--cache DIR]` runs it
on the three real streams; pytest runs it on `civic.synthetic()` with no network and no cache.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
sys.path[:0] = [str(path) for path in (HERE, STUDIES / "delivery-pending-orders",
                                      STUDIES / "common", STUDIES / "delivery-olist")]

import arms  # noqa: E402
import backlog  # noqa: E402
import civic  # noqa: E402

# Real-stream defaults: all before the first scored day, so the gate never sees a score.
START, STOP = pd.Timestamp("2021-12-05"), pd.Timestamp("2021-12-15")
CUTOFF, FROZEN_END = pd.Timestamp("2021-12-10"), pd.Timestamp("2021-11-05")
LAGGED = ("arm1_plain", "arm4_regional")  # the only arms run with delayed closures
ADAPTER = ("arm0_frozen_regional", "arm3_global", "arm4_regional", "arm6_strong_regional")
DAY_NS = 86_400 * 10**9


def _label(arm, lag):
    return arm + (f"_lag{lag}" if lag else "")


def _forecasts(data, stream, seed, arm, lag, start, stop, frozen_end, until=None):
    """{day: (first row, last row, pred bytes)} for days < stop, or up to and including `until`."""
    out = {}
    for day, rows, pred in arms.run_arm(data, seed, arm, regions=stream.regions, n_regions=stream.n_regions,
                                        start=start, stop=stop, frozen_end=frozen_end, lag_days=lag):
        if until is not None and day > until:
            break
        p = np.asarray(pred)
        out[day] = (rows.start, rows.stop, p.dtype.str, p.tobytes())
    return out


def _late_closures(data, cutoff):
    """Receipts >= cutoff: half moved just after max(cutoff, filing), half to the 30-day timeout."""
    x, bought, receipt, y, quote = data
    b = bought.as_unit("ns").asi8
    r = receipt.as_unit("ns").asi8.copy()
    late = np.flatnonzero(r >= cutoff.value)
    early, timeout = late[::2], late[1::2]
    r[early] = np.minimum(np.where(b[early] > cutoff.value, b[early], cutoff.value) + 10**9, b[early] + 30 * DAY_NS)
    r[timeout] = b[timeout] + 30 * DAY_NS
    y2 = y.copy()
    y2[late] = (r[late] - b[late]) / DAY_NS
    receipt2 = pd.DatetimeIndex(r.view("datetime64[ns]")).as_unit(receipt.unit)
    return (x, bought, receipt2, y2, quote), len(late)


def check_stream(stream, *, start=None, stop=None, cutoff=None, frozen_end=None, seed=42, lags=(0, 1, 3)) -> dict:
    """Run the three leak checks on one stream; AssertionError naming arm and day on any leak."""
    start = START if start is None else pd.Timestamp(start)
    stop = STOP if stop is None else pd.Timestamp(stop)
    cutoff = CUTOFF if cutoff is None else pd.Timestamp(cutoff)
    frozen_end = FROZEN_END if frozen_end is None else pd.Timestamp(frozen_end)
    if not start < cutoff < stop - pd.Timedelta(days=1):
        raise ValueError("need start < cutoff and at least one day after it before stop")
    combos = [(arm, 0) for arm in arms.ARMS if 0 in lags] + [(arm, lag) for lag in lags if lag for arm in LAGGED]
    data = stream.data
    bought = data[1]
    if not bought.searchsorted(start) < bought.searchsorted(start + pd.Timedelta(days=1)):
        raise ValueError(f"{stream.name}: no filings on start {start.date()}")
    moved, n_moved = _late_closures(data, cutoff)
    if not n_moved:
        raise ValueError(f"{stream.name}: no receipts at or after the cutoff, check 1 would test nothing")
    checked, reacted = set(), []

    # Check 1, counts part: the six waiting counts of rows filed on days <= cutoff ignore later closures.
    filed = bought.normalize() <= cutoff
    counts = [backlog.waiting_counts(d[1], d[2], stream.regions, stream.n_regions)[filed] for d in (data, moved)]
    if counts[0].tobytes() != counts[1].tobytes():
        bad = np.flatnonzero((counts[0] != counts[1]).any(axis=1))[0]
        raise AssertionError(f"{stream.name}: waiting counts of the row filed {bought[filed][bad]} "
                             "change when closures after the cutoff change")

    for arm, lag in combos:
        name, seen = _label(arm, lag), cutoff + pd.Timedelta(days=lag)
        base = _forecasts(data, stream, seed, arm, lag, start, stop, frozen_end)
        # Check 1: closures at or after the cutoff stay invisible to forecasts up to cutoff + L.
        late = _forecasts(moved, stream, seed, arm, lag, start, stop, frozen_end)
        if base.keys() != late.keys():
            raise AssertionError(f"{stream.name}: {name} forecasts different days when later closures change")
        for day in base:
            if day <= seen:
                if base[day] != late[day]:
                    raise AssertionError(f"{stream.name}: {name} on {day.date()} uses closures stamped "
                                         f"on or after the cutoff {cutoff.date()}")
                checked.add(day)
            elif arm in ADAPTER and base[day] != late[day]:
                reacted.append((name, day))
        # Check 2: labels not yet mature on start (filed within 30 + L days of it) are never read.
        y = data[3].copy()
        y[bought >= start - pd.Timedelta(days=30 + lag)] = 999.
        immature = _forecasts((data[0], bought, data[2], y, data[4]), stream, seed, arm, lag, start, stop,
                              frozen_end, until=start)
        if immature.get(start) != base[start]:
            raise AssertionError(f"{stream.name}: {name} on {start.date()} reads labels of filings "
                                 f"made after {(start - pd.Timedelta(days=30 + lag)).date()}")
        checked.add(start)

    # Check 3: the closures are really used, so the identities above are not empty.
    if not reacted:
        raise AssertionError(f"{stream.name}: no adapter arm reacts to closures after {cutoff.date()} "
                             f"(checked {[_label(a, lag) for a, lag in combos if a in ADAPTER]})")
    return dict(passed=True, checked_days=len(checked), arms=[_label(a, lag) for a, lag in combos], lags=list(lags))


# Offline tests on the synthetic stream.
FIRST = pd.Timestamp("2021-01-01")
WINDOW = dict(start=FIRST + pd.Timedelta(days=100), stop=FIRST + pd.Timedelta(days=110),
              cutoff=FIRST + pd.Timedelta(days=105), frozen_end=FIRST + pd.Timedelta(days=70))


@pytest.fixture(scope="module")
def stream():
    return civic.synthetic(first=str(FIRST.date()))


def test_synthetic_stream_passes(stream):
    result = check_stream(stream, **WINDOW)
    assert result["passed"] is True
    assert result["lags"] == [0, 1, 3]
    assert result["arms"] == list(arms.ARMS) + ["arm1_plain_lag1", "arm4_regional_lag1",
                                                "arm1_plain_lag3", "arm4_regional_lag3"]
    assert result["checked_days"] == 9  # start .. cutoff + 3 days


def test_reading_y_of_the_forecast_day_is_caught(stream, monkeypatch):
    real = arms.run_arm

    def leaky(data, seed, arm, **kwargs):
        y = data[3]
        for day, rows, pred in real(data, seed, arm, **kwargs):
            yield day, rows, np.clip(pred + 1e-3 * y[rows], 0., 30.)

    monkeypatch.setattr(arms, "run_arm", leaky)
    with pytest.raises(AssertionError, match=r"frozen on 2021-04-1\d"):
        check_stream(stream, **WINDOW)


def test_closures_never_used_is_caught(stream, monkeypatch):
    def blind(data, seed, arm, *, start, stop, **kwargs):
        bought = data[1]
        for day in pd.date_range(start, stop, inclusive="left"):
            rows = slice(*bought.searchsorted([day, day + pd.Timedelta(days=1)]))
            yield day, rows, np.full(rows.stop - rows.start, 5.)

    monkeypatch.setattr(arms, "run_arm", blind)
    with pytest.raises(AssertionError, match="no adapter arm reacts"):
        check_stream(stream, **WINDOW, lags=(0,))


def test_late_closures_keep_the_contract(stream):
    data = stream.data
    cutoff = WINDOW["cutoff"]
    moved, n = _late_closures(data, cutoff)
    b, r, r2 = (d.as_unit("ns").asi8 for d in (data[1], data[2], moved[2]))
    late = r >= cutoff.value
    assert n == late.sum() > 0
    assert (r2[~late] == r[~late]).all() and (moved[3][~late] == data[3][~late]).all()
    assert (r2[late] >= cutoff.value).all() and (r2 >= b).all() and (r2 <= b + 30 * DAY_NS).all()
    timeout = r2[late] == b[late] + 30 * DAY_NS
    assert 0 < timeout.sum() < late.sum()
    assert np.allclose(moved[3], (r2 - b) / DAY_NS)


def _peak_mb():
    try:
        import psutil
        info = psutil.Process().memory_info()
        return getattr(info, "peak_wset", info.rss) / 2**20
    except ImportError:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=civic.DEFAULT_CACHE)
    parser.add_argument("--streams", nargs="+", choices=civic.STREAMS, default=tuple(civic.STREAMS))
    args = parser.parse_args()
    failed = False
    for name in args.streams:
        t = time.perf_counter()
        try:
            result = check_stream(civic.load(name, args.cache))
        except AssertionError as error:
            result, failed = dict(passed=False, error=str(error)), True
        result.update(seconds=round(time.perf_counter() - t, 1), peak_mb_process=round(_peak_mb()))
        print(name, result, flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
