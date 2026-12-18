"""Offline checks for the held-out regression audit."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/heldout/regression"


def load_script(name):
    spec = spec_from_file_location(name, ROOT / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


forecast = load_script("forecast")
report = load_script("report")


def test_future_labels_cannot_change_issued_forecasts_even_on_retrain():
    batch = 7
    series = pd.Series(np.random.default_rng(9).normal(size=56 + 64 * batch),
                       index=pd.date_range("2020-01-01", periods=56 + 64 * batch))
    changed = series.copy()
    changed.iloc[56 + 42 * batch:] += 1000
    with threadpool_limits(limits=1):
        a, b = [forecast.predict(*forecast.design(s, batch), batch, 42)
                for s in (series, changed)]
        for i in range(11):
            rows, before = next(a)
            _, after = next(b)
            assert rows.start == (32 + i) * batch
            for arm, prediction in before.items():
                np.testing.assert_array_equal(after[arm], prediction)
        # The changed batch becomes available at the following forecast origin.
        np.testing.assert_allclose(next(b)[1]["repeat"] - next(a)[1]["repeat"], 1000)


def test_replay_saved_evidence_and_mnm_sign_test():
    losses = pd.read_csv(ROOT / "losses.csv.gz")
    replay = report.summarize(losses)
    saved = json.loads((ROOT / "results.json").read_text())
    for name, result in replay["streams"].items():
        expected = saved["streams"][name]
        assert result["rmse"] == pytest.approx(expected["rmse"])
        assert result["ci95_pct"] == pytest.approx(expected["ci95_pct"])
        assert result["gain_pct"] == pytest.approx(expected["gain_pct"])
    overall = replay["overall"]
    mnm = json.loads((ROOT / "mnm.json").read_text())
    assert overall["wins"] == mnm["wins"]
    assert overall["median_gain_pct"] == pytest.approx(mnm["median_gain"], abs=1e-6)
    assert overall["sign_p"] == mnm["exact_sign_test_p"]
    assert not overall["confirmed"]
    with pytest.raises(ValueError, match="seed-batches"):
        report.summarize(losses.iloc[3:])


def test_paired_resampling_and_gate():
    control = np.arange(1, 34, dtype=float)
    np.testing.assert_allclose(report.paired_interval(control, 0.81 * control), [10, 10])
    assert report.decision([3.] * 8, [1.] * 5 + [-1.] * 3)["confirmed"]
    assert not report.decision([3.] * 8, [1.] * 4 + [-1.] * 4)["confirmed"]
    assert report.decision([0.] * 8, [0.] * 8)["sign_p"] == 1
    assert not report.decision([4.] * 7 + [-1.], [1.] * 7 + [-2.])["confirmed"]


@pytest.fixture
def olist(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    return load_script("olist")


def test_checkout_releases_only_at_next_midnight_and_in_receipt_order(olist):
    dates = pd.to_datetime(["2017-10-02 00:00", "2017-10-01 11:00",
                            "2017-10-01 01:00", "2017-10-03 00:00"])
    assert olist.releases(dates, 0, 4, stop=pd.Timestamp("2017-10-04")) == {
        pd.Timestamp("2017-10-02"): [2, 1],
        pd.Timestamp("2017-10-03"): [0],
    }


def test_aft_bounds_cannot_see_todays_receipts_or_learn_timeout_as_delivery(olist):
    day = pd.Timestamp("2018-02-01")
    bought = pd.DatetimeIndex(day - pd.to_timedelta([4, 4, 4, 40], unit="D"))
    receipt = bought + pd.to_timedelta([2, 4, 7, 30], unit="D")
    lo, hi = olist.aft_bounds(bought, receipt, day)
    np.testing.assert_array_equal(lo, [2, 4, 4, 30])
    np.testing.assert_array_equal(hi, [2, np.inf, np.inf, np.inf])


def test_restricted_mean_matches_integrated_survival_probability(olist):
    from scipy.integrate import quad
    from scipy.stats import lognorm

    for m in (0., 2., 4.):
        dist = lognorm(1., scale=np.exp(m))
        area, _ = quad(dist.sf, 0, 30)
        assert olist.capped_mean(m) == pytest.approx(area, abs=1e-8)


def test_checkout_keeps_unresolved_orders_and_never_uses_future_receipts(olist):
    rng = np.random.default_rng(17)
    bought = pd.date_range("2017-01-01", "2017-10-05", freq="6h")
    n = len(bought)
    orders = pd.DataFrame(dict(
        order_purchase_timestamp=bought, order_id=np.arange(n),
        order_estimated_delivery_date=bought + pd.Timedelta(days=20),
        order_delivered_customer_date=bought + pd.to_timedelta(rng.integers(1, 15, n), unit="D"),
        customer_zip_code_prefix=rng.integers(1000, 9999, n), price=rng.random(n),
        freight=5., quantity=1, sellers=1, seller_zip=5000))
    data = olist.prepare(orders)
    orders.loc[orders.order_delivered_customer_date >= "2017-10-03",
               "order_delivered_customer_date"] = pd.NaT
    censored = olist.prepare(orders)
    np.testing.assert_array_equal(data[0], censored[0])
    assert censored[3][-1] == 30
    assert censored[2][-1] == bought[-1] + pd.Timedelta(days=30)
    with threadpool_limits(limits=1):
        a, b = [list(olist.replay(d, 42, stop=pd.Timestamp("2017-10-04")))
                for d in (data, censored)]
    assert len(a) == len(b) == 3
    for (_, _, before), (_, _, after) in zip(a, b, strict=True):
        for arm in before:
            np.testing.assert_array_equal(before[arm], after[arm])


def test_replay_olist_daily_evidence():
    losses = pd.read_csv(ROOT / "olist-losses.csv.gz")
    replay = report.summarize_olist(losses)
    saved = json.loads((ROOT / "olist-results.json").read_text())
    for arm, metrics in replay["metrics"].items():
        assert metrics == pytest.approx(saved["metrics"][arm])
    for key, values in replay["contrasts"].items():
        expected = saved["contrasts"][key]
        assert values["gain_pct"] == pytest.approx(expected["gain_pct"])
        assert values["ci95_pct"] == pytest.approx(expected["ci95_pct"])
        assert values["mae_gain_pct"] == pytest.approx(expected["mae_gain_pct"])
        assert values["mae_ci95_pct"] == pytest.approx(expected["mae_ci95_pct"])
        assert values["months_lower_rmse"] == expected["months_lower_rmse"]
    assert set(replay["contrasts"]) == set(saved["contrasts"])
    with pytest.raises(ValueError, match="daily Olist"):
        report.summarize_olist(losses.iloc[1:])
