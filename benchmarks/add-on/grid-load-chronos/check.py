"""Recompute the Chronos-3 scores and check that corrections never train on current labels.

Offline: reads results/ and synthetic inputs only. Run `python check.py`.
"""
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


def test_forecast_panel_scores():
    from chronos_replay import summarize
    from chronos_transfer import report
    from chronos_series import report as series_report
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        for label, compute in [("chronos", summarize), ("chronos-transfer", report)]:
            daily = pd.read_csv(RESULTS / f"{label}-losses.csv.gz")
            saved = json.loads((RESULTS / f"{label}-results.json").read_text())
            compare(compute(daily), saved["scores"])
        frame = pd.read_csv(RESULTS / "chronos-series-losses.csv.gz")
        compare(series_report(frame).to_dict("index"),
                json.loads((RESULTS / "chronos-series-results.json").read_text()))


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
