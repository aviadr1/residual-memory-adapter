"""Recompute the TabReD summary from the saved runs and rerun the batch-clock check.

Offline: reads results/ and synthetic inputs only. Run `python check.py`.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path[:0] = [str(HERE), str(HERE.parent / "common")]

from checks import compare  # noqa: E402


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

    runs = json.loads((RESULTS / "tabred-runs.json").read_text())
    compare(summarize(runs), json.loads((RESULTS / "tabred-results.json").read_text()))
    with pytest.raises(ValueError, match="per task"):
        summarize(runs[:-1] + runs[:1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
