"""Recompute the NYISO scores and rerun the forecast-vintage and release-time checks.

Offline: reads results/ and synthetic inputs only. Run `python check.py`.
"""
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path[:0] = [str(HERE), str(HERE.parent / "common")]

from checks import compare  # noqa: E402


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

    daily = pd.read_csv(RESULTS / f"{prefix}-losses.csv.gz")
    result = summarize(daily, candidate)
    saved = json.loads((RESULTS / f"{prefix}-results.json").read_text())
    compare(result, {k: saved[k] for k in result})
    assert result["zone_hours"] == 88176


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
