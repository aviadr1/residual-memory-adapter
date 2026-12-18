"""Recompute the pending-order scores on LightGBM and CatBoost, rerun the survival identity, and
check the strong-base control (olist_strong_base) against its saved losses, JSON and README.

Offline: reads results/ and synthetic inputs only. Run `python check.py`.
"""
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path[:0] = [str(HERE), str(HERE.parent / "common")]

from checks import compare  # noqa: E402

STRONG = RESULTS / "olist-strong-base-results.json"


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


def test_strong_base_summary_matches_saved():
    import olist_strong_base as strong

    saved = json.loads(STRONG.read_text())
    losses = pd.read_csv(RESULTS / "olist-strong-base-losses.csv.gz")
    compare(strong.summarize(losses), {"original": saved["original"], "august": saved["august"]})


def test_strong_base_reproduces_saved_arms():
    import olist_strong_base as strong

    losses = pd.read_csv(RESULTS / "olist-strong-base-losses.csv.gz")
    saved = pd.read_csv(RESULTS / "omhc-losses.csv.gz")
    for arm, info in strong.reproduction(losses, saved).items():
        assert info["matches"], (arm, info["columns"])


def test_strong_base_label_and_readme():
    import olist_strong_base as strong

    saved = json.loads(STRONG.read_text())
    assert saved["label"] == strong.label(saved["original"])
    text = (HERE / "README.md").read_text(encoding="utf-8")
    block = re.search(r"<!-- strong-base:start -->\n(.*?)\n<!-- strong-base:end -->", text, re.S)
    assert block and block.group(1) == strong.render_table(saved)


def _hand_losses():
    """Two days before August 2018 and one day in it; arm k has error k + 1 on every row, n = 2."""
    import olist_strong_base as strong

    rows = []
    for date in ("2018-07-30", "2018-07-31", "2018-08-01"):
        for seed in (42, 43, 44):
            for k, arm in enumerate(strong.NEW_ARMS):
                e = k + 1.0
                rows.append(dict(date=date, seed=seed, arm=arm, n=2, sse=2 * e * e, sae=2 * e, bias=2 * e))
    return pd.DataFrame(rows)


def test_strong_base_label_on_hand_made_results():
    import olist_strong_base as strong

    def result(lower):
        return {"contrasts": {"arm6_strong_regional_vs_arm5_strong": {"rmse_ci95_pct": [lower, 2.0]}}}

    assert strong.label(result(0.1)) == "beats_strong_base"
    assert strong.label(result(-0.1)) == "does_not_beat_strong_base"


def test_strong_base_summarize_on_hand_made_losses():
    import olist_strong_base as strong

    out = strong.summarize(_hand_losses())
    assert out["original"]["days"] == 2 and out["august"]["days"] == 1
    assert out["original"]["n"] == 4 and out["august"]["n"] == 2  # rows per seed: 2 per day
    # arm 6 has error 6, arm 5 error 5: RMSE gain 100 * (1 - 6 / 5); arm 4 vs arm 1 is 4 vs 3
    contrast = out["original"]["contrasts"]["arm6_strong_regional_vs_arm5_strong"]
    assert np.isclose(contrast["rmse_gain_pct"], 100 * (1 - 6 / 5))
    assert np.isclose(out["original"]["contrasts"]["arm4_regional_vs_arm1_plain"]["rmse_gain_pct"], 100 * (1 - 4 / 3))
    assert "rmse_ci95_pct" not in out["august"]["contrasts"]["arm4_regional_vs_arm1_plain"]
    assert np.isclose(out["original"]["metrics"]["arm6_strong_regional"]["rmse"], 6.0)


def test_strong_base_render_table_on_hand_made_results():
    import olist_strong_base as strong

    summary = strong.summarize(_hand_losses())
    results = dict(summary, cpu_seconds_mean={arm: 1.5 for arm in strong.NEW_ARMS})
    table = strong.render_table(results)
    assert "| arm6_strong_regional | 6.000 | 6.000 | +6.000 |" in table
    assert "| arm6_strong_regional vs arm5_strong |" in table
    assert "| 1.50 |" in table


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, str(HERE / "test_backlog.py"), str(HERE / "test_arms.py"), "-q"]))
