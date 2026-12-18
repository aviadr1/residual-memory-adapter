"""Strict causality, zero-leakage, and mathematical invariant tests for OMHC."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

BOLD_DIR = Path(__file__).resolve().parent
REGRESSION_DIR = BOLD_DIR.parent
for p in (str(BOLD_DIR), str(REGRESSION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import olist  # noqa: E402
import omhc  # noqa: E402
from residual_memory_adapter.delivery import BaselineSurvival  # noqa: E402


def test_survival_delta_zero_at_theta_one():
    """When theta = 1.0, survival_delta must be identically zero."""
    rng = np.random.default_rng(0)
    mu = rng.uniform(5.0, 25.0, size=2000)
    y = np.clip(mu * rng.lognormal(0.0, 0.35, size=2000), 0.1, 30.0)
    rec = pd.date_range("2017-01-01", periods=2000, freq="h")
    surv = BaselineSurvival.fit(mu, y, rec)

    q = np.linspace(1.0, 29.0, 50)
    delta = surv.survival_delta(q, np.ones_like(q))
    np.testing.assert_allclose(delta, 0.0, atol=1e-12)
    # Slowdown (theta < 1) must increase predicted duration; speedup (theta > 1) must decrease
    assert np.all(surv.survival_delta(q, np.full_like(q, 0.6)) >= -1e-12)
    assert np.all(surv.survival_delta(q, np.full_like(q, 1.5)) <= 1e-12)
    print("PASS: test_survival_delta_zero_at_theta_one")


def test_future_receipt_invariance(data):
    """Perturbing ALL receipts on or after day D must produce BIT-IDENTICAL
    predictions on day D (checks the receipt cutoff).
    """
    x, bought, receipt, y, quote = data
    # Test on a 10-day window in pre-launch Sep 2017 (never touching holdout;
    # all Jan-Jul 2017 training orders are already mature before Sep 1).
    start = pd.Timestamp("2017-09-10")
    stop = pd.Timestamp("2017-09-20")
    cutoff = pd.Timestamp("2017-09-15")

    recs_orig = omhc.replay_omhc(data, seed=42, start=start, stop=stop)

    # Perturb all future receipts while preserving purchase-before-delivery.
    mask_future = receipt >= cutoff
    rng = np.random.default_rng(123)
    flip = rng.random(mask_future.sum()) < 0.5
    mature_ns = (bought + 30 * olist.DAY).as_unit("ns").asi8
    r_ns = receipt.as_unit("ns").asi8.copy()
    corrupt_vals = np.where(
        flip,
        np.maximum((cutoff + pd.Timedelta(hours=1)).value,
                   (bought[mask_future] + pd.Timedelta(hours=1)).as_unit("ns").asi8),
        mature_ns[mask_future],
    )
    r_ns[mask_future] = corrupt_vals
    receipt_corrupt = pd.DatetimeIndex(pd.to_datetime(r_ns, unit="ns"))
    y_corrupt = ((receipt_corrupt - bought) / olist.DAY).to_numpy()

    data_corrupt = (x, bought, receipt_corrupt, y_corrupt, quote)
    recs_corrupt = omhc.replay_omhc(data_corrupt, seed=42, start=start, stop=stop)

    checked_days = 0
    for (d1, _, p1), (d2, _, p2) in zip(recs_orig, recs_corrupt):
        assert d1 == d2
        if d1 <= cutoff:
            checked_days += 1
            for arm in p1:
                np.testing.assert_array_equal(
                    p1[arm], p2[arm],
                    err_msg=f"Leakage detected on {d1} for arm {arm}!"
                )
    assert checked_days == 6  # Sep 10..15 inclusive
    # Also confirm that AFTER cutoff, OMHC predictions DO change (proving it actually uses receipts!)
    changed = any(
        not np.array_equal(p1["omhc_frozen"], p2["omhc_frozen"])
        for (d1, _, p1), (d2, _, p2) in zip(recs_orig, recs_corrupt)
        if d1 > cutoff
    )
    assert changed, "OMHC predictions did not react after cutoff!"
    print(f"PASS: test_future_receipt_invariance ({checked_days} days bit-identical up to cutoff, reactive after)")


def test_monthly_training_set_invariance(data):
    """Monthly refit on day D must NEVER see outcomes of orders purchased >= D - 30d."""
    x, bought, receipt, y, quote = data
    start = pd.Timestamp("2017-09-01")
    stop = pd.Timestamp("2017-09-02")

    recs_orig = omhc.replay_omhc(data, seed=42, start=start, stop=stop)

    # Corrupt y (but NOT receipt timestamps < 2017-09-01) for orders bought >= 2017-08-02
    # Training ends before August 2, 2017,
    # and only receipts before September 1 are available.
    y_corrupt = y.copy()
    mask_immature = bought >= (start - 30 * olist.DAY)
    y_corrupt[mask_immature] = 999.0  # Extreme poison value
    data_corrupt = (x, bought, receipt, y_corrupt, quote)
    recs_corrupt = omhc.replay_omhc(data_corrupt, seed=42, start=start, stop=stop)

    for arm in recs_orig[0][2]:
        np.testing.assert_array_equal(
            recs_orig[0][2][arm], recs_corrupt[0][2][arm],
            err_msg=f"Immature label y leaked into {arm} on {start}!"
        )
    print("PASS: test_monthly_training_set_invariance (poisoned immature y ignored)")


def test_baseline_matches_saved_olist(data):
    """Verify frozen_check and monthly_check match saved olist-losses.csv.gz exactly."""
    saved = pd.read_csv(REGRESSION_DIR / "olist-losses.csv.gz")
    # Check first 5 days of Oct 2017 for seed 42 against saved monthly & frozen
    start = pd.Timestamp("2017-10-01")
    stop = pd.Timestamp("2017-10-06")
    recs = omhc.replay_omhc(data, seed=42, start=start, stop=stop)
    y = data[3]
    for day, rows, preds in recs:
        dstr = str(day.date())
        for check_arm, saved_arm in (("frozen_check", "frozen"), ("monthly_check", "monthly")):
            err = preds[check_arm] - y[rows]
            sse = float(err @ err)
            row = saved[(saved.date == dstr) & (saved.seed == 42) & (saved.arm == saved_arm)]
            assert len(row) == 1
            np.testing.assert_allclose(sse, float(row.sse.iloc[0]), rtol=1e-10, atol=1e-10)
    print("PASS: test_baseline_matches_saved_olist (exact float match to olist-losses.csv.gz)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path.home() / ".cache/rma-forecast/olist.zip")
    archive = parser.parse_args().archive
    olist.ensure_archive(archive)
    data = olist.prepare(olist.source(archive))
    test_survival_delta_zero_at_theta_one()
    test_future_receipt_invariance(data)
    test_monthly_training_set_invariance(data)
    test_baseline_matches_saved_olist(data)
    print("ALL LEAKAGE & INVARIANT TESTS PASSED.")


if __name__ == "__main__":
    main()
