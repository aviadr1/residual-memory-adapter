"""Offline tests for civic_replay: verdict rules, protocol_sha256, and render_tables."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
PO = STUDIES / "delivery-pending-orders"
sys.path[:0] = [str(p) for p in (HERE, PO, STUDIES / "common", STUDIES / "delivery-olist")]

import civic_replay  # noqa: E402
import olist_strong_base  # noqa: E402

STREAMS = ("nyc_hpd", "nyc_dep", "chicago_sanitation")


def _streams(
    gains=(3.0, 3.0, 3.0),
    lo1=(1.0, 1.0, 1.0),
    lo2=(1.0, 1.0, 1.0),
    r5=(9.0, 9.0, 9.0),
    r2=(9.0, 9.0, 9.0),
    lag1=(1.0, 1.0, 1.0),
    cpu_ratio=(1.0, 1.0, 1.0),
    r0=(10.0, 10.0, 10.0),
):
    out = {}
    for i, s in enumerate(STREAMS):
        out[s] = {
            "cpu_ratio_frozen_regional_vs_plain": cpu_ratio[i],
            "metrics": {
                "frozen": {"rmse": 12.0, "mae": 9.0, "bias": -1.0},
                "arm0_frozen_regional": {"rmse": r0[i], "mae": 8.0, "bias": 0.1},
                "arm1_plain": {"rmse": 10.0, "mae": 8.0, "bias": -0.5},
                "arm2_bias": {"rmse": r2[i], "mae": 7.5, "bias": 0.0},
                "arm3_global": {"rmse": 8.5, "mae": 7.0, "bias": 0.0},
                "arm4_regional": {"rmse": 8.0, "mae": 6.5, "bias": 0.0},
                "arm5_strong": {"rmse": r5[i], "mae": 7.0, "bias": 0.2},
                "arm6_strong_regional": {"rmse": 7.5, "mae": 6.2, "bias": 0.1},
                "arm1_plain_lag1": {"rmse": 10.1, "mae": 8.1, "bias": -0.5},
                "arm4_regional_lag1": {"rmse": 8.2, "mae": 6.7, "bias": 0.0},
                "arm1_plain_lag3": {"rmse": 10.2, "mae": 8.2, "bias": -0.5},
                "arm4_regional_lag3": {"rmse": 8.5, "mae": 6.9, "bias": 0.0},
            },
            "contrasts": {
                f"{cand}_vs_{ctrl}": {
                    "rmse_gain_pct": 1.0,
                    "mae_gain_pct": 0.5,
                    "months_lower_rmse": 30,
                    "months": 48,
                    "rmse_ci95_pct": [0.1, 2.0],
                    "mae_ci95_pct": [0.0, 1.0],
                }
                for cand, ctrl in civic_replay.PAIRS
            },
            "hypothesis": {
                "months": 48,
                "months_bias_smaller": 30,
                "months_gain_positive": 32,
                "rank_corr_absbias_gain": 0.25,
                "gain_top_third_pct": 2.0,
                "gain_rest_pct": 0.5,
            },
            "cpu_seconds_mean": {label: 10.0 for label in civic_replay.ARM_LABELS},
        }
        out[s]["contrasts"]["arm4_regional_vs_arm1_plain"]["rmse_gain_pct"] = gains[i]
        out[s]["contrasts"]["arm4_regional_vs_arm1_plain"]["rmse_ci95_pct"] = [lo1[i], 10.0]
        out[s]["contrasts"]["arm6_strong_regional_vs_arm5_strong"]["rmse_ci95_pct"] = [lo2[i], 4.0]
        out[s]["contrasts"]["arm4_regional_lag1_vs_arm1_plain_lag1"]["rmse_gain_pct"] = lag1[i]
    return out


def test_verdict_outcomes():
    assert civic_replay.verdict(_streams(gains=(-1, -1, 10)))["outcome"] == "kill"
    assert civic_replay.verdict(_streams(gains=(-5, 2, 2)))["outcome"] == "kill"

    v_conf = civic_replay.verdict(_streams())
    assert v_conf["outcome"] == "confirmed_add_on"
    assert v_conf["sentences"] == ["Confirmed as an add-on to a strong model."]

    v_feat = civic_replay.verdict(_streams(lo2=(0, -1, 0), r5=(8.0, 9.0, 7.5)))
    assert v_feat["outcome"] == "waiting_counts_as_features"
    assert v_feat["sentences"] == ["Add the counts to the model; the add-on is not needed."]

    v_plain = civic_replay.verdict(_streams(lo2=(0, -1, 0), r5=(7.0, 8.1, 9.0)))
    assert v_plain["outcome"] == "add_on_to_plain_only"

    v_ny = civic_replay.verdict(_streams(lo1=(1, 1, 0)))
    assert v_ny["outcome"] == "new_york_only"
    assert v_ny["sentences"] == ["New York only."]

    v_weak = civic_replay.verdict(_streams(gains=(1.0, 1.0, 1.0), lo1=(0, 0, 0), lo2=(0, 0, 0)))
    assert v_weak["outcome"] == "weaker_than_olist"
    assert v_weak["sentences"] == ["Weaker than Olist's 4.91%: mean gain 1.00%."]


def test_verdict_same_day_cpu_and_validation():
    v = civic_replay.verdict(_streams(gains=(0, 1, 3), lo1=(0, 0, 1), lag1=(-1, 0, 0.2)))
    assert v["same_day_only"] is True
    assert v["same_day_streams"] == ["nyc_dep"]
    assert v["sentences"][-1] == "Holds only if closures are reported the same day, which was not verified."

    v_cpu = civic_replay.verdict(_streams(cpu_ratio=(1.0, 0.8, 0.5), r0=(9.0, 10.0, 10.5)))
    assert v_cpu["cpu_win_streams"] == ["nyc_dep"]

    bad_streams = _streams()
    bad_streams["extra"] = bad_streams["nyc_hpd"]
    with pytest.raises(ValueError):
        civic_replay.verdict(bad_streams)

    nan_streams = _streams()
    nan_streams["nyc_hpd"]["metrics"]["arm2_bias"]["rmse"] = np.nan
    with pytest.raises(ValueError):
        civic_replay.verdict(nan_streams)


def test_protocol_sha256_normalizes_crlf_and_rejects_missing(tmp_path):
    missing = tmp_path / "missing.md"
    with pytest.raises(RuntimeError):
        civic_replay.protocol_sha256(missing)
    lf = b"line1\nline2\n"
    crlf = b"line1\r\nline2\r\n"
    p = tmp_path / "proto.md"
    p.write_bytes(lf)
    h1 = civic_replay.protocol_sha256(p)
    p.write_bytes(crlf)
    h2 = civic_replay.protocol_sha256(p)
    assert h1 == h2 == hashlib.sha256(lf).hexdigest()


def test_render_tables_is_pure_and_data_driven():
    streams = _streams()
    civic_res = {
        "streams": streams,
        "timing_check": [
            {"stream": s, "seed": 42, "arm": arm, "seconds": 5.0, "cpu_seconds": 4.5, "workers": 1}
            for s in STREAMS
            for arm in ("arm1_plain", "arm0_frozen_regional")
        ],
    }
    olist_block = {
        "metrics": {arm: {"rmse": 6.5, "mae": 5.0, "bias": 0.1} for arm in olist_strong_base.NEW_ARMS},
        "contrasts": {
            f"{cand}_vs_{ctrl}": {
                "rmse_gain_pct": 2.5,
                "mae_gain_pct": 1.5,
                "months_lower_rmse": 7,
                "months": 10,
                "rmse_ci95_pct": [0.2, 4.5],
                "mae_ci95_pct": [-0.1, 3.0],
            }
            for cand, ctrl in olist_strong_base.PAIRS
        },
    }
    olist_res = {
        "original": olist_block,
        "august": copy.deepcopy(olist_block),
        "cpu_seconds_mean": {arm: 2.0 for arm in olist_strong_base.NEW_ARMS},
    }
    snap = copy.deepcopy((civic_res, olist_res))
    text = civic_replay.render_tables(civic_res, olist_res)
    assert text == civic_replay.render_tables(civic_res, olist_res)
    assert (civic_res, olist_res) == snap
    for name in (*STREAMS, *civic_replay.ARM_LABELS):
        assert name in text
    civic_res["streams"]["nyc_dep"]["metrics"]["arm4_regional_lag3"]["rmse"] += 3.0
    assert civic_replay.render_tables(civic_res, olist_res) != text


def test_summarize_refuses_on_protocol_mismatch(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    for s in STREAMS:
        (cache / s).mkdir(parents=True)
        (cache / s / "manifest.json").write_text("{}", encoding="utf-8")
        run_dir = cache / "runs" / s
        run_dir.mkdir(parents=True)
        (run_dir / "gate.json").write_text(
            '{"protocol_sha256": "old_hash", "manifest_sha256": "x", "code_hashes": {}, "gate": {"passed": true}}',
            encoding="utf-8",
        )
    monkeypatch.setattr(civic_replay, "protocol_sha256", lambda path=None: "new_hash")
    with pytest.raises(RuntimeError, match="protocol changed"):
        civic_replay.cmd_summarize(cache, tmp_path / "out")
