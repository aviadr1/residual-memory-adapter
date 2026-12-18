"""The eight forecasting arms, one driver for the Olist control and the city replications.

Each arm is a day-by-day replay through omhc.run_arm; `run_unit` scores one arm for one seed.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
sys.path[:0] = [str(HERE), str(STUDIES / "common"), str(STUDIES / "delivery-olist")]

import backlog  # noqa: E402
import olist  # noqa: E402
import omhc  # noqa: E402
import replay  # noqa: E402
import run_experiment  # noqa: E402

ARMS = ("frozen", "arm0_frozen_regional", "arm1_plain", "arm2_bias", "arm3_global",
        "arm4_regional", "arm5_strong", "arm6_strong_regional")
LOCKED_PARAMS = run_experiment.LOCKED_PARAMS
# arm: (monthly, calibrated, regional, with waiting counts)
_SPEC = {
    "frozen": (False, False, True, False),
    "arm0_frozen_regional": (False, True, True, False),
    "arm1_plain": (True, False, True, False),
    "arm2_bias": (True, False, True, False),
    "arm3_global": (True, True, False, False),
    "arm4_regional": (True, True, True, False),
    "arm5_strong": (True, False, True, True),
    "arm6_strong_regional": (True, True, True, True),
}
_LOSS = ["date", "seed", "arm", "n", "sse", "sae", "bias"]


def run_arm(data, seed, arm, *, regions, n_regions, start, stop, frozen_end, lag_days=0):
    """Yield (day, rows, pred) for one arm; pred is clipped to [0, 30]."""
    if arm not in _SPEC:  # eager: a generator would only raise on the first next()
        raise ValueError(f"unknown arm {arm!r}")
    return _replay(data, seed, arm, regions, n_regions, start, stop, frozen_end, lag_days)


def _replay(data, seed, arm, regions, n_regions, start, stop, frozen_end, lag_days):
    monthly, calibrated, regional, strong = _SPEC[arm]
    if strong:
        data = backlog.with_counts(data, regions, n_regions)
    forecasts = omhc.run_arm(
        data, seed, monthly, calibrated, start, stop, **LOCKED_PARAMS, regional=regional,
        regions=regions, n_regions=n_regions, frozen_end=frozen_end, lag_days=lag_days)
    if arm != "arm2_bias":
        yield from forecasts
        return
    # Rolling mean error of plain forecasts on rows that matured at this lag: the same rule as catboost_replay.
    bought, y = data[1], data[3]
    issued = np.full(len(y), np.nan)
    for day, rows, plain in forecasts:
        lo, hi = bought.searchsorted([day - (37 + lag_days) * olist.DAY, day - (30 + lag_days) * olist.DAY])
        gap = y[lo:hi] - issued[lo:hi]
        shift = gap[np.isfinite(gap)].mean() if np.isfinite(gap).any() else 0.
        issued[rows] = plain
        yield day, rows, np.clip(plain + shift, 0., 30.)


def run_unit(data, seed, arm, *, regions, n_regions, start, stop, frozen_end, lag_days=0):
    """Score one arm for one seed alone on one thread: (losses frame, timing dict)."""
    label = arm + (f"_lag{lag_days}" if lag_days > 0 else "")
    y = data[3]
    records = []
    with threadpool_limits(limits=1):
        t, cpu = time.perf_counter(), time.process_time()
        for day, rows, pred in run_arm(data, seed, arm, regions=regions, n_regions=n_regions, start=start,
                                       stop=stop, frozen_end=frozen_end, lag_days=lag_days):
            if not np.isfinite(pred).all():
                raise ValueError(f"non-finite forecast for {label} on {day.date()}")
            e = pred - y[rows]
            records.append(dict(date=str(day.date()), seed=seed, arm=label, n=len(e),
                                sse=e @ e, sae=abs(e).sum(), bias=e.sum()))
        timing = dict(seed=seed, arm=label, seconds=time.perf_counter() - t,
                      cpu_seconds=time.process_time() - cpu)
    return pd.DataFrame(records, columns=_LOSS), timing


def _grid(losses):
    """The losses indexed by (date, seed, arm), after checking it is complete, finite and matched."""
    if not set(_LOSS) <= set(losses.columns):
        raise ValueError(f"losses need the columns {_LOSS}")
    frame = losses[_LOSS].set_index(["date", "seed", "arm"]).sort_index()
    if frame.index.has_duplicates:
        raise ValueError("duplicate (date, seed, arm) rows")
    expected = pd.MultiIndex.from_product([frame.index.unique("date"), replay.SEEDS, frame.index.unique("arm")])
    if not frame.index.equals(expected):
        raise ValueError(f"every date and arm needs exactly one row for seeds {replay.SEEDS}")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("non-finite losses")
    if not frame.n.groupby(level="date").nunique().eq(1).all():
        raise ValueError("row counts differ between arms or seeds on some date")
    return frame


def summarize(losses, pairs, *, ci=True):
    """Metrics, paired contrasts (with intervals unless ci=False) and monthly bias for one stream."""
    frame = _grid(losses)
    arms = frame.index.unique("arm")
    if missing := {a for pair in pairs for a in pair} - set(arms):
        raise ValueError(f"arms not in the losses: {sorted(missing)}")
    total = frame.groupby(level="arm").sum()
    rmse, mae = np.sqrt(total.sse / total.n), total.sae / total.n
    daily = {k: frame[k].groupby(level=["date", "arm"]).sum().unstack() for k in ("sse", "sae")}
    month = daily["sse"].index.str[:7]
    monthly = daily["sse"].groupby(month).sum()
    contrasts = {}
    for cand, ctrl in pairs:
        row = dict(rmse_gain_pct=100 * (1 - rmse[cand] / rmse[ctrl]), mae_gain_pct=100 * (1 - mae[cand] / mae[ctrl]),
                   months_lower_rmse=int((monthly[cand] < monthly[ctrl]).sum()), months=len(monthly))
        if ci:
            for key, name, squared in (("rmse", "sse", True), ("mae", "sae", False)):
                row[f"{key}_ci95_pct"] = replay.paired_interval(
                    daily[name][ctrl].to_numpy(), daily[name][cand].to_numpy(), block=30, squared=squared)
        contrasts[f"{cand}_vs_{ctrl}"] = row
    by_month = frame[["n", "bias"]].groupby([frame.index.get_level_values("date").str[:7],
                                             frame.index.get_level_values("arm")]).sum()
    bias = (by_month.bias / by_month.n).unstack()
    return dict(
        n=int(frame.n.xs(replay.SEEDS[0], level="seed").groupby(level="arm").sum().iloc[0]),
        days=len(frame.index.unique("date")),
        metrics={a: dict(rmse=float(rmse[a]), mae=float(mae[a]), bias=float(total.bias[a] / total.n[a]))
                 for a in arms},
        contrasts=contrasts,
        monthly_bias={a: {m: float(v) for m, v in bias[a].items()} for a in arms})


def hypothesis_readout(losses, *, strong="arm5_strong", corrected="arm6_strong_regional"):
    """Does the corrected arm gain most where the strong arm is most biased? A read-out, not a pass rule."""
    if not set(_LOSS) <= set(losses.columns) or {strong, corrected} - set(losses.arm):
        raise ValueError(f"losses need the columns {_LOSS} and the arms {strong!r} and {corrected!r}")
    part = losses[losses.arm.isin([strong, corrected])]
    if not np.isfinite(part[["n", "sse", "bias"]].to_numpy(dtype=float)).all():
        raise ValueError("non-finite losses")
    m = part.groupby([part.date.str[:7], "arm"])[["n", "sse", "bias"]].sum().unstack("arm")
    absbias = (m.bias[strong] / m.n[strong]).abs().to_numpy()
    gain = 100 * (1 - np.sqrt(m.sse[corrected] / m.sse[strong])).to_numpy()
    top = np.argsort(-absbias, kind="stable")[:math.ceil(len(m) / 3)]
    in_top = np.isin(np.arange(len(m)), top)
    return dict(months=len(m),
                months_bias_smaller=int(((m.bias[corrected] / m.n[corrected]).abs().to_numpy() < absbias).sum()),
                months_gain_positive=int((gain > 0).sum()),
                rank_corr_absbias_gain=float(stats.spearmanr(absbias, gain).statistic),
                gain_top_third_pct=float(gain[in_top].mean()),
                gain_rest_pct=float(gain[~in_top].mean()) if (~in_top).any() else math.nan)


def synthetic(*, days=150, per_day=60, n_regions=4, seed=0, first="2021-01-01"):
    """A small offline stream: `per_day` filings a day, closing slows to 60% speed after 70% of the days."""
    rng = np.random.default_rng(seed)
    n = days * per_day
    if n < n_regions:
        raise ValueError("too few rows for every region")
    start = pd.Timestamp(first)
    day = np.repeat(np.arange(days), per_day)
    seconds = np.sort(rng.integers(0, 86_400, size=(days, per_day)), axis=1).ravel()
    regions = rng.integers(0, n_regions, size=n)
    regions[:n_regions] = rng.permutation(n_regions)
    x = np.column_stack([rng.random(n), regions + rng.normal(0, .3, n), day % 7, rng.normal(size=n)])
    mean = 5 + 6 * x[:, 0] + 8 * regions / n_regions + 2 * (day % 7 >= 5)
    # Open requests close more slowly once the calendar passes `change`, whenever they were filed.
    bought = day * 86_400 + seconds
    change = int(days * .7) * 86_400
    end = bought + mean * 86_400 * rng.lognormal(0, .5, n)
    end = np.where(end <= change, end, change + (end - change) / .6)
    duration = np.minimum(np.round(end - bought), 30 * 86_400).astype("int64")
    stamp = (start + pd.to_timedelta(bought, unit="s")).as_unit("ns")
    receipt = stamp + pd.to_timedelta(duration, unit="s")
    y = ((receipt - stamp) / olist.DAY).to_numpy(dtype=float)
    return (x, pd.DatetimeIndex(stamp), receipt, y, np.full(n, np.nan)), regions.astype("int64"), n_regions
