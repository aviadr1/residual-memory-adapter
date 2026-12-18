"""Recompute the pending-order scores on LightGBM and CatBoost and rerun the survival identity.

Offline: reads results/ and synthetic inputs only. Run `python check.py`.
"""
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path[:0] = [str(HERE), str(HERE.parent / "common")]

from checks import compare  # noqa: E402


def test_delivery_correction():
    from run_experiment import summarize
    from test_leakage import test_survival_delta_zero_at_theta_one

    test_survival_delta_zero_at_theta_one()
    daily = pd.read_csv(RESULTS / "omhc-losses.csv.gz")
    saved = json.loads((RESULTS / "omhc-results.json").read_text())
    for key in ("original", "august"):
        compare(summarize(daily, key == "original"), saved[key])


def test_catboost_delivery_evidence():
    from catboost_replay import summarize

    compare(summarize(pd.read_csv(RESULTS / "catboost-losses.csv.gz")),
            json.loads((RESULTS / "catboost-results.json").read_text()))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
