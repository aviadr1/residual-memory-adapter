"""Offline tests for the shared driver: omhc.run_arm keywords and lag, the arm mapping, arm2_bias,
run_unit, summarize, hypothesis_readout and synthetic. Synthetic data only."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_info

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "delivery-olist")]

import arms  # noqa: E402
import backlog  # noqa: E402
import omhc  # noqa: E402
import replay  # noqa: E402
import run_experiment  # noqa: E402

DAY = pd.Timedelta(days=1)
FIRST = pd.Timestamp("2021-01-01")
WINDOW = dict(start=FIRST + 100 * DAY, stop=FIRST + 150 * DAY, frozen_end=FIRST + 70 * DAY)
SHORT = dict(WINDOW, stop=FIRST + 112 * DAY)  # the mapping and bookkeeping tests need fewer days
SYNTH = arms.synthetic()
DATA, REGIONS, N_REGIONS = SYNTH
KW = dict(regions=REGIONS, n_regions=N_REGIONS)


def forecasts(arm, data=DATA, window=WINDOW, lag_days=0):
    return {day: p for day, _, p in arms.run_arm(data, 42, arm, **KW, **window, lag_days=lag_days)}


def same(a, b, days=None):
    days = [d for d in a if days is None or d <= days]
    assert days and a.keys() == b.keys()
    for d in days:
        assert a[d].tobytes() == b[d].tobytes(), d


def moved(data, cutoff, immature_y=None):
    """`data` with receipts at or after `cutoff` moved to other values at or after it; or y alone set to 999."""
    x, bought, receipt, y, quote = data
    rng = np.random.default_rng(7)
    if immature_y is not None:
        return x, bought, receipt, np.where(bought >= immature_y, 999., y), quote
    later = np.flatnonzero(receipt >= cutoff)
    low, high = bought[later].where(bought[later] > cutoff, cutoff), bought[later] + 30 * DAY
    new = receipt.to_numpy().copy()
    new[later] = (low + (high - low) * rng.random(len(later))).floor("s").to_numpy()
    new = pd.DatetimeIndex(new)
    assert (new[later] != receipt[later]).any()
    return x, bought, new, ((new - bought) / DAY).to_numpy(dtype=float), quote


# synthetic

def test_synthetic_properties():
    data, regions, n = arms.synthetic()
    x, bought, receipt, y, quote = data
    assert n == 4 and x.shape == (9000, 4) and regions.dtype == np.int64 and set(regions) == set(range(4))
    assert bought.is_monotonic_increasing and bought.tz is None and receipt.tz is None
    assert (bought.normalize().value_counts() == 60).all() and bought.normalize().nunique() == 150
    assert bought.normalize().min() == FIRST and (y == 30.).any() and y.min() >= 0 and y.max() <= 30
    np.testing.assert_array_equal(y, ((receipt - bought) / DAY).to_numpy(dtype=float))
    assert (receipt <= bought + 30 * DAY).all() and (receipt >= bought).all() and np.isnan(quote).all()
    again = arms.synthetic()
    assert all(np.array_equal(a, b) for a, b in zip(again[0][:4], data[:4])) and (again[1] == regions).all()
    other = arms.synthetic(seed=1)
    assert not np.array_equal(other[0][0], x)
    small, r, k = arms.synthetic(days=10, per_day=7, n_regions=5, first="2022-02-01")
    assert small[0].shape == (70, 4) and set(r) == set(range(5)) and small[1].normalize().min() == pd.Timestamp("2022-02-01")
    backlog.waiting_counts(bought, receipt, regions, n)  # a valid stream for the counting function


def test_synthetic_adapter_forecasts_move_when_closing_speed_changes():
    gap = {d: b - a for (d, a), b in zip(forecasts("arm1_plain").items(), forecasts("arm4_regional").values())}
    before, after = np.mean([g.mean() for d, g in gap.items() if d < FIRST + 105 * DAY]), np.mean(
        [g.mean() for d, g in gap.items() if d >= FIRST + 130 * DAY])
    assert after > before + 1  # slower closing: the correction raises the forecasts


# omhc.run_arm keywords and lag

def test_default_keywords_are_the_old_behaviour():
    x = DATA[0].copy()
    x[:, 0] = REGIONS * 10000. + 500  # zip_region(x) is now REGIONS
    data = (x, *DATA[1:])
    window = dict(start=FIRST + 100 * DAY, stop=FIRST + 112 * DAY)
    for monthly, calibrated in ((True, True), (False, True), (True, False)):
        old = list(omhc.run_arm(data, 42, monthly, calibrated, **window, frozen_end=FIRST + 70 * DAY))
        new = list(omhc.run_arm(data, 42, monthly, calibrated, **window, frozen_end=FIRST + 70 * DAY, lag_days=0,
                                regions=REGIONS, n_regions=N_REGIONS))
        assert [o[0] for o in old] == [n[0] for n in new]
        assert all(a[2].tobytes() == b[2].tobytes() for a, b in zip(old, new))
    # the frozen cut-off decides the training rows
    a, b = (list(omhc.run_arm(data, 42, False, False, **window, frozen_end=FIRST + k * DAY)) for k in (60, 80))
    assert any(not np.array_equal(p[2], q[2]) for p, q in zip(a, b))


@pytest.mark.parametrize("bad", [-1, 1.5, "1", None, True])
def test_lag_days_must_be_a_non_negative_integer(bad):
    with pytest.raises(ValueError):
        list(omhc.run_arm(DATA, 42, True, True, **SHORT, regions=REGIONS, n_regions=N_REGIONS, lag_days=bad))


def test_lag_changes_what_the_adapter_learns_from():
    zero, one = forecasts("arm4_regional", window=SHORT), forecasts("arm4_regional", window=SHORT, lag_days=1)
    same(zero, forecasts("arm4_regional", window=SHORT, lag_days=0))
    assert any(zero[d].tobytes() != one[d].tobytes() for d in zero)


@pytest.mark.parametrize("arm, lag", [("arm4_regional", 0), ("arm4_regional", 1), ("arm4_regional", 3),
                                      ("arm1_plain", 3), ("arm0_frozen_regional", 1), ("arm6_strong_regional", 0)])
def test_future_receipts_cannot_reach_forecasts_until_lag_days_later(arm, lag):
    cutoff = FIRST + 110 * DAY
    base, other = forecasts(arm, lag_days=lag), forecasts(arm, moved(DATA, cutoff), lag_days=lag)
    same(base, {d: p for d, p in other.items() if d in base}, cutoff + lag * DAY)
    assert any(base[d].tobytes() != other[d].tobytes() for d in base if d > cutoff + lag * DAY)


@pytest.mark.parametrize("arm, lag", [("arm4_regional", 0), ("arm4_regional", 1), ("arm4_regional", 3),
                                      ("arm1_plain", 3), ("arm2_bias", 3), ("arm6_strong_regional", 0)])
def test_immature_outcomes_cannot_reach_the_forecast(arm, lag):
    day = FIRST + 105 * DAY
    window = dict(WINDOW, stop=day + DAY)  # a later refit would reject y = 999 outright: the adapter wants [0, 30]
    base = forecasts(arm, window=window, lag_days=lag)
    other = forecasts(arm, moved(DATA, None, immature_y=day - (30 + lag) * DAY), window=window, lag_days=lag)
    same(base, other)


def test_the_same_outcomes_do_matter_once_they_are_old_enough():
    other = moved(DATA, None, immature_y=FIRST + 75 * DAY)  # rows 75-90 enter the refit on day 120 (May 1)
    for arm in ("arm1_plain", "arm2_bias"):
        base, changed = forecasts(arm), forecasts(arm, other)
        same(base, changed, FIRST + 119 * DAY)
        assert any(base[d].tobytes() != changed[d].tobytes() for d in base if d >= FIRST + 120 * DAY)


# arm mapping

def test_arm_mapping(monkeypatch):
    assert arms.LOCKED_PARAMS == run_experiment.LOCKED_PARAMS and len(arms.ARMS) == 8
    seen = []

    def fake(data, seed, monthly, calibrated, start, stop, **kw):
        seen.append((monthly, calibrated, kw.pop("regional"), data[0].shape[1], kw))
        return iter(())

    monkeypatch.setattr(omhc, "run_arm", fake)
    for arm in arms.ARMS:
        list(arms.run_arm(DATA, 42, arm, **KW, **SHORT, lag_days=3))
    rows = dict(zip(arms.ARMS, seen))
    assert rows["frozen"][:4] == (False, False, True, 4) and rows["arm0_frozen_regional"][:4] == (False, True, True, 4)
    assert rows["arm1_plain"][:4] == rows["arm2_bias"][:4] == (True, False, True, 4)
    assert rows["arm3_global"][:4] == (True, True, False, 4) and rows["arm4_regional"][:4] == (True, True, True, 4)
    assert rows["arm5_strong"][:4] == (True, False, True, 10) and rows["arm6_strong_regional"][:4] == (True, True, True, 10)
    for *_, kw in seen:
        assert kw["lag_days"] == 3 and kw["frozen_end"] == SHORT["frozen_end"] and kw["n_regions"] == N_REGIONS
        assert kw["regions"] is REGIONS and all(kw[k] == v for k, v in run_experiment.LOCKED_PARAMS.items())
    with pytest.raises(ValueError):
        arms.run_arm(DATA, 42, "arm9", **KW, **SHORT)


def test_strong_arms_go_through_with_counts(monkeypatch):
    calls = []
    real = backlog.with_counts
    monkeypatch.setattr(backlog, "with_counts", lambda *a: calls.append(a) or real(*a))
    strong = forecasts("arm5_strong", window=SHORT)
    assert len(calls) == 1 and calls[0][1] is REGIONS
    direct = {d: p for d, _, p in omhc.run_arm(real(DATA, REGIONS, N_REGIONS), 42, True, False, SHORT["start"],
                                               SHORT["stop"], **run_experiment.LOCKED_PARAMS, **KW)}
    same(strong, direct)
    plain = forecasts("arm1_plain", window=SHORT)
    assert any(plain[d].tobytes() != strong[d].tobytes() for d in plain)


# arm2_bias

@pytest.mark.parametrize("lag", [0, 3])
def test_arm2_bias_rule(lag):
    y, bought = DATA[3], DATA[1]
    plain, got = forecasts("arm1_plain", lag_days=lag), forecasts("arm2_bias", lag_days=lag)
    issued, shifts = {}, []
    for day, p in plain.items():
        # mean of y - issued over rows bought in [day - (37 + L)d, day - (30 + L)d) that already have a forecast
        window = [i for i in range(len(y)) if day - (37 + lag) * DAY <= bought[i] < day - (30 + lag) * DAY and i in issued]
        shift = np.mean([y[i] - issued[i] for i in window]) if window else 0.
        shifts.append(shift)
        np.testing.assert_allclose(got[day], np.clip(p + shift, 0, 30), rtol=1e-12, atol=1e-12)
        lo, hi = bought.searchsorted([day, day + DAY])
        issued.update(zip(range(lo, hi), p))  # the unshifted plain forecasts
    assert shifts[0] == 0. and np.abs(shifts).max() > 1


# run_unit

def test_run_unit_losses_timing_and_label():
    for lag, label in ((0, "arm4_regional"), (1, "arm4_regional_lag1")):
        losses, timing = arms.run_unit(DATA, 43, "arm4_regional", **KW, **SHORT, lag_days=lag)
        assert list(losses.columns) == ["date", "seed", "arm", "n", "sse", "sae", "bias"]
        assert set(losses.arm) == {label} and set(losses.seed) == {43} and (losses.n == 60).all() and len(losses) == 12
        assert losses.date.iloc[0] == "2021-04-11" and set(timing) == {"seed", "arm", "seconds", "cpu_seconds"}
        assert timing["arm"] == label and timing["seed"] == 43 and timing["seconds"] > 0 and timing["cpu_seconds"] > 0
        for day, rows, p in arms.run_arm(DATA, 43, "arm4_regional", **KW, **SHORT, lag_days=lag):
            e = p - DATA[3][rows]
            row = losses[losses.date == str(day.date())].iloc[0]
            assert row.n == len(e) and np.isclose(row.sse, e @ e) and np.isclose(row.sae, abs(e).sum()) and np.isclose(row.bias, e.sum())


def test_run_unit_runs_alone_on_one_thread_and_rejects_non_finite(monkeypatch):
    threads = []

    def fake(data, seed, arm, **kw):
        threads.append({i["num_threads"] for i in threadpool_info()})
        yield FIRST, slice(0, 2), np.array([1., np.nan])

    monkeypatch.setattr(arms, "run_arm", fake)
    with pytest.raises(ValueError):
        arms.run_unit(DATA, 42, "arm1_plain", **KW, **SHORT)
    assert threads and all(t <= {1} for t in threads)


# summarize and hypothesis_readout

def frame(arm_names=("a", "b", "c"), seed=0, start="2021-01-01", days=75):
    rng = np.random.default_rng(seed)
    dates = [str(d.date()) for d in pd.date_range(start, periods=days)]
    n = {d: int(rng.integers(5, 50)) for d in dates}
    rows = [dict(date=d, seed=s, arm=a, n=n[d], sse=n[d] * rng.uniform(1, 9) * (1 + i / 5), sae=n[d] * rng.uniform(1, 3),
                 bias=n[d] * rng.normal())
            for d in dates for s in replay.SEEDS for i, a in enumerate(arm_names)]
    return pd.DataFrame(rows)


def test_summarize_numbers_and_keys():
    f = frame()
    out = arms.summarize(f, [("b", "a"), ("c", "a")])
    assert set(out) == {"n", "days", "metrics", "contrasts", "monthly_bias"}
    assert out["days"] == 75 and out["n"] == int(f[(f.seed == 42) & (f.arm == "a")].n.sum())
    a = f[f.arm == "a"]
    assert np.isclose(out["metrics"]["a"]["rmse"], np.sqrt(a.sse.sum() / a.n.sum()))
    assert np.isclose(out["metrics"]["a"]["mae"], a.sae.sum() / a.n.sum())
    assert np.isclose(out["metrics"]["a"]["bias"], a.bias.sum() / a.n.sum())
    c = out["contrasts"]["b_vs_a"]
    b = f[f.arm == "b"]
    assert set(c) == {"rmse_gain_pct", "mae_gain_pct", "months_lower_rmse", "months", "rmse_ci95_pct", "mae_ci95_pct"}
    assert np.isclose(c["rmse_gain_pct"], 100 * (1 - np.sqrt(b.sse.sum() / b.n.sum()) / out["metrics"]["a"]["rmse"]))
    assert np.isclose(c["mae_gain_pct"], 100 * (1 - (b.sae.sum() / b.n.sum()) / out["metrics"]["a"]["mae"]))
    months = f.date.str[:7]
    lower = sum(b.sse[months[b.index] == m].sum() < a.sse[months[a.index] == m].sum() for m in months.unique())
    assert c["months"] == 3 and c["months_lower_rmse"] == lower
    day = lambda g, col: g.groupby("date")[col].sum().to_numpy()  # noqa: E731
    np.testing.assert_allclose(c["rmse_ci95_pct"], replay.paired_interval(day(a, "sse"), day(b, "sse"), block=30), rtol=1e-9)
    np.testing.assert_allclose(c["mae_ci95_pct"], replay.paired_interval(day(a, "sae"), day(b, "sae"), block=30, squared=False), rtol=1e-9)
    jan = a[a.date.str[:7] == "2021-01"]
    assert np.isclose(out["monthly_bias"]["a"]["2021-01"], jan.bias.sum() / jan.n.sum())
    assert set(out["monthly_bias"]["a"]) == {"2021-01", "2021-02", "2021-03"}
    assert "rmse_ci95_pct" not in arms.summarize(f, [("b", "a")], ci=False)["contrasts"]["b_vs_a"]
    import json
    json.dumps(out, allow_nan=False)


def test_summarize_rejects_unpaired_or_bad_losses():
    f = frame(days=40)
    pairs = [("b", "a")]
    arms.summarize(f, pairs, ci=False)
    bad = {
        "missing seed": f[f.seed != 44],
        "extra seed": pd.concat([f, f.assign(seed=45)]),
        "missing row": f.iloc[1:],
        "duplicate": pd.concat([f, f.iloc[:1]]),
        "nan": f.assign(sse=np.where(f.index == 5, np.nan, f.sse)),
        "inf": f.assign(bias=np.where(f.index == 5, np.inf, f.bias)),
        "n differs": f.assign(n=np.where((f.arm == "b") & (f.seed == 43) & (f.date == "2021-01-02"), 99, f.n)),
        "columns": f.drop(columns="sae"),
    }
    for name, losses in bad.items():
        with pytest.raises(ValueError):
            arms.summarize(losses, pairs, ci=False)
        print("rejected", name)
    with pytest.raises(ValueError):
        arms.summarize(f, [("zzz", "a")], ci=False)


def test_hypothesis_readout():
    months = ["2021-01", "2021-02", "2021-03", "2021-04", "2021-05", "2021-06"]
    rows = []
    for k, m in enumerate(months):  # strong bias grows by month; the corrected arm's gain and bias reduction grow with it
        for s in replay.SEEDS:
            rows.append(dict(date=f"{m}-10", seed=s, arm="arm5_strong", n=10, sse=1000., sae=1., bias=10. * (k + 1)))
            rows.append(dict(date=f"{m}-10", seed=s, arm="arm6_strong_regional", n=10, sse=1000. * (1 - 0.05 * k) ** 2,
                             sae=1., bias=10. * (k + 1) * (0.5 if k else 2)))
    out = arms.hypothesis_readout(pd.DataFrame(rows))
    assert set(out) == {"months", "months_bias_smaller", "months_gain_positive", "rank_corr_absbias_gain",
                        "gain_top_third_pct", "gain_rest_pct"}
    assert out["months"] == 6 and out["months_bias_smaller"] == 5 and out["months_gain_positive"] == 5
    assert np.isclose(out["rank_corr_absbias_gain"], 1.0)
    gains = [100 * 0.05 * k for k in range(6)]  # sqrt(sse ratio) = 1 - 0.05 k
    assert np.isclose(out["gain_top_third_pct"], np.mean(gains[4:])) and np.isclose(out["gain_rest_pct"], np.mean(gains[:4]))
    other = arms.hypothesis_readout(pd.DataFrame(rows), strong="arm6_strong_regional", corrected="arm5_strong")
    assert other["months_gain_positive"] == 0  # the first month ties, the rest lose
    with pytest.raises(ValueError):
        arms.hypothesis_readout(pd.DataFrame(rows).query("arm == 'arm5_strong'"))
    with pytest.raises(ValueError):
        arms.hypothesis_readout(pd.DataFrame(rows).assign(sse=np.nan))
