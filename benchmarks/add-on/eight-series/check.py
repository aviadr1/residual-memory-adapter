"""Recompute the eight-series scores and diagnostics, and rerun the leakage and gate checks.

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

from checks import compare  # noqa: E402
import forecast  # noqa: E402
import report  # noqa: E402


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
    losses = pd.read_csv(RESULTS / "losses.csv.gz")
    replay = report.summarize(losses)
    saved = json.loads((RESULTS / "results.json").read_text())
    for name, result in replay["streams"].items():
        expected = saved["streams"][name]
        assert result["rmse"] == pytest.approx(expected["rmse"])
        assert result["ci95_pct"] == pytest.approx(expected["ci95_pct"])
        assert result["gain_pct"] == pytest.approx(expected["gain_pct"])
    overall = replay["overall"]
    mnm = json.loads((RESULTS / "mnm.json").read_text())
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


def test_council_diagnostics():
    from diagnostics import delivery, series

    compare(dict(series=series(), delivery=delivery()),
            json.loads((RESULTS / "diagnostics.json").read_text()))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
