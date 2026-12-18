"""Recompute the Olist scores and rerun the release-clock and censoring checks.

Offline: reads results/ and synthetic inputs only. Run `python check.py`.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path[:0] = [str(HERE), str(HERE.parent / "common")]

import olist as olist_module  # noqa: E402
import olist_report  # noqa: E402


@pytest.fixture
def olist():
    return olist_module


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
    losses = pd.read_csv(RESULTS / "olist-losses.csv.gz")
    replay = olist_report.summarize(losses)
    saved = json.loads((RESULTS / "olist-results.json").read_text())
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
        olist_report.summarize(losses.iloc[1:])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
