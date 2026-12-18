"""Offline checks for chronological evaluation of operational forecasts."""
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1] / "benchmarks/heldout/regression"


@pytest.fixture(autouse=True)
def benchmark_path(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / "bold"))


def compare(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for k in expected:
            compare(actual[k], expected[k])
    elif isinstance(expected, str):
        assert actual == expected
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def test_skip_late_forecast_and_unreleased_outcomes():
    from nyiso import cutoff, vintages
    from nyiso_transfer import memory_features

    day = datetime(2026, 1, 1)
    days = [day - timedelta(days=k) for k in range(3)]
    early = cutoff(day) - timedelta(minutes=1)
    forecasts = {d: (early if i else cutoff(day), [{"Time Stamp": "01/01/2026 00:00"}])
                 for i, d in enumerate(days)}
    assert [k for k, _ in vintages(day, forecasts)] == days[1:]
    rows = {d: np.arange(i * 264, (i + 1) * 264) for i, d in enumerate(days)}
    x = np.zeros((792, 6))
    x[:, 0] = np.tile(np.arange(11), 72)
    x[:, 1] = np.tile(np.repeat(np.arange(24), 11), 3)
    release = {day: day, days[1]: cutoff(day), days[2]: early}
    y = np.ones(len(x))
    y[:528] = 999  # Tomorrow and the file exactly at cutoff are unavailable.
    np.testing.assert_array_equal(memory_features(x, y, rows, release, day)[:, 1:], 1.)


@pytest.mark.parametrize("prefix,candidate", [
    ("nyiso", "full"), ("nyiso-2026", "memory"), ("nyiso-late", "memory")])
def test_grid_daily_evidence(prefix, candidate):
    from nyiso import summarize

    daily = pd.read_csv(ROOT / f"{prefix}-losses.csv.gz")
    result = summarize(daily, candidate)
    saved = json.loads((ROOT / f"{prefix}-results.json").read_text())
    compare(result, {k: saved[k] for k in result})
    assert result["zone_hours"] == 88176


def test_delivery_correction():
    from run_experiment import summarize
    from test_leakage import test_survival_delta_zero_at_theta_one

    test_survival_delta_zero_at_theta_one()
    daily = pd.read_csv(ROOT / "bold/omhc-losses.csv.gz")
    saved = json.loads((ROOT / "bold/omhc-results.json").read_text())
    for key in ("original", "august"):
        compare(summarize(daily, key == "original"), saved[key])


@pytest.mark.parametrize("online", [True, False])
def test_hourly_batches_wait_for_the_last_event(online):
    from tabred_replay import hourly, replay

    times = np.array(["2020-01-01T00:00", "2020-01-01T00:59", "2020-01-02T00:00",
                      "2020-01-02T01:00", "2020-01-03T00:00"], dtype="datetime64[m]")
    ids = np.arange(len(times))
    updates = []

    class Recorder:
        def predict_with_diagnostics(self, x, t):
            return len(updates), {"base_pred": t, "expert_preds": np.array([t + 7])}

        def update(self, x, y, t, expert_preds):
            np.testing.assert_array_equal(expert_preds[0], t + 7)
            updates.extend(t.tolist())

    counts = [p for p, _, _ in replay(Recorder(), ids, ids, times, hourly(times, ids), online)]
    assert counts == ([0, 0, 2, 3] if online else [0] * 4)
    assert updates == ([0, 1, 2] if online else [])


def test_tabred_runs():
    from tabred_report import summarize

    runs = json.loads((ROOT / "tabred-runs.json").read_text())
    compare(summarize(runs), json.loads((ROOT / "tabred-results.json").read_text()))
    with pytest.raises(ValueError, match="per task"):
        summarize(runs[:-1] + runs[:1])


def test_council_diagnostics():
    from diagnostics import delivery, series

    compare(dict(series=series(), delivery=delivery()),
            json.loads((ROOT / "diagnostics.json").read_text()))


def test_catboost_delivery_evidence():
    from catboost_replay import summarize

    compare(summarize(pd.read_csv(ROOT / "bold/catboost-losses.csv.gz")),
            json.loads((ROOT / "bold/catboost-results.json").read_text()))


def test_forecast_panel_scores():
    from chronos_replay import summarize
    from chronos_transfer import report
    from chronos_series import report as series_report
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        for label, compute in [("chronos", summarize), ("chronos-transfer", report)]:
            daily = pd.read_csv(ROOT / f"{label}-losses.csv.gz")
            saved = json.loads((ROOT / f"{label}-results.json").read_text())
            compare(compute(daily), saved["scores"])
        frame = pd.read_csv(ROOT / "chronos-series-losses.csv.gz")
        compare(series_report(frame).to_dict("index"),
                json.loads((ROOT / "chronos-series-results.json").read_text()))


def test_corrections_never_train_on_current_labels():
    from chronos_replay import replay
    from chronos_transfer import paired

    rng = np.random.default_rng(6)
    base = rng.normal(size=(25, 24))
    y = base + 1
    reference = base + 2.
    corrupted = y.copy()
    corrupted[20:] += 100
    for predict in (lambda v: [p for p, _ in replay(base, v)],
                    lambda v: [p[:2] for p in paired(base, reference, v)]):
        before, after = predict(y), predict(corrupted)
        np.testing.assert_array_equal(before[:21], after[:21])
        assert not np.array_equal(before[21:], after[21:])
