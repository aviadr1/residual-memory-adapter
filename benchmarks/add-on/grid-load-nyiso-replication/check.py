"""Offline checks for the NYISO multi-year replication study.

Offline: reads results/, manifests, and synthetic inputs only. Run `python check.py`.
"""
import hashlib
import io
import json
import math
import sys
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REF = HERE.parent / "grid-load-nyiso"
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(REF)]

import replication  # noqa: E402, RUF100
import run  # noqa: E402, RUF100
from checks import compare  # noqa: E402, RUF100
from nyiso import cutoff  # noqa: E402, RUF100
from nyiso import fit as ref_fit  # noqa: E402, RUF100
from replication import (  # noqa: E402, RUF100
    YEARS,
    fit_tree,
    load_archives,
    predict_arms,
    prepare,
    score,
)
from scoring import (  # noqa: E402, RUF100
    ARMS,
    CONTRASTS,
    CPU_ARMS,
    EXTENDED_YEARS,
    PRIMARY_YEARS,
    arm_cpu,
    expected_days,
    pooled_cpu,
    summarize,
    summarize_scope,
    verdicts,
)

ZONES = (
    "Capitl", "Centrl", "Dunwod", "Genese", "Hud Vl", "Longil",
    "Mhk Vl", "Millwd", "N.Y.C.", "North", "West",
)
EXPECTED_STATUS_LINE = (
    "**Status:** Preregistered multi-year replication "
    "(2022\u20132024 unseen primary; 2025\u20132026 extended). "
    "[What the status words mean](../README.md#studies)."
)
EXPECTED_PROTOCOL = {
    "primary_years": list(PRIMARY_YEARS),
    "extended_years": list(EXTENDED_YEARS),
    "arms": list(ARMS),
    "bootstrap": {"draws": 10000, "block_days": 7, "seed": 42},
    "cpu_limit_ratio": 0.5,
    "noninferiority_margin_pct": -0.5,
}


def _lf_sha256(path: Path) -> str:
    text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _assert_all_finite(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        assert math.isfinite(obj), f"non-finite value at {path}: {obj!r}"


def _load_results():
    results_path = RESULTS / "nyiso-multiyear-results.json"
    losses_path = RESULTS / "nyiso-multiyear-losses.csv.gz"
    assert results_path.exists(), f"missing results file: {results_path}"
    assert losses_path.exists(), f"missing losses file: {losses_path}"
    saved = json.loads(results_path.read_text(encoding="utf-8"))
    losses = pd.read_csv(losses_path)
    return saved, losses


def test_sources_manifest():
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    expected = set()
    for year in range(2019, 2027):
        months = range(1, 12) if year == 2026 else range(1, 13)
        for month in months:
            for product in ("isolf", "palIntegrated"):
                expected.add(f"{year:04d}{month:02d}01{product}_csv.zip")
    assert len(expected) == 190
    assert set(sources) == expected
    for name, digest in sources.items():
        assert isinstance(digest, str) and len(digest) == 64, name
        assert digest == digest.lower() and all(c in "0123456789abcdef" for c in digest), name

    ref = json.loads((REF / "nyiso-sources.json").read_text(encoding="utf-8"))
    ref_2026 = json.loads((REF / "nyiso-2026-sources.json").read_text(encoding="utf-8"))
    assert not (set(ref) & set(ref_2026))
    shared = {**ref, **ref_2026}
    assert len(shared) == 70
    for name, digest in shared.items():
        assert sources[name] == digest, f"digest mismatch for {name}"


def test_no_raw_archives_in_study():
    bad = [
        p.relative_to(HERE).as_posix()
        for p in HERE.rglob("*")
        if p.is_file() and p.name.lower().endswith((".zip", ".csv"))
    ]
    assert bad == []


def test_results_recomputation_and_invariants():
    saved, losses = _load_results()
    _assert_all_finite(saved)
    assert YEARS == PRIMARY_YEARS + EXTENDED_YEARS
    assert len(CONTRASTS) == 12
    assert list(losses.columns) == ["delay_days", "date", "arm", "n", "sae", "peak_bias"]
    assert len(losses) == 28720
    for col in ("delay_days", "n", "sae", "peak_bias"):
        assert np.isfinite(losses[col].to_numpy(dtype=float)).all(), col

    assert saved["protocol"] == EXPECTED_PROTOCOL
    assert saved["protocol_sha256"] == _lf_sha256(HERE / "protocol.md")
    assert saved["sources_sha256"] == _lf_sha256(HERE / "sources.json")

    expected_year_days = {2022: 365, 2023: 365, 2024: 366, 2025: 365, 2026: 334}
    for delay in (0, 1):
        key = f"delay_{delay}"
        sub = losses[losses["delay_days"] == delay]
        assert len(sub) == 1795 * len(ARMS)
        assert sub["date"].nunique() == 1795
        saved_delay = saved[key]
        recomputed = summarize(sub, saved_delay["cpu_components"])
        compare(recomputed, {k: saved_delay[k] for k in recomputed})
        assert "fallback_dates" in saved_delay
        for y, days in expected_year_days.items():
            assert days == expected_days(y)
            y_scope = saved_delay["years"][str(y)]
            assert y_scope["days"] == days
            assert y_scope["zone_hours"] == 264 * days
        pool = saved_delay["pooled_2022_2024"]
        assert pool["days"] == 1096
        assert pool["zone_hours"] == 264 * 1096

        # Pooled add-on CPU counts each base-model year once across 2021-2024.
        comp = saved_delay["cpu_components"]
        expected_pool_cpu = pooled_cpu(comp)
        assert set(expected_pool_cpu) == set(CPU_ARMS)
        compare(pool["cpu_seconds"], expected_pool_cpu)
        for addon, base in (
            ("monthly_tree_plus_13", "monthly_tree"),
            ("frozen_tree_plus_13", "frozen_tree"),
        ):
            yearly_sum = sum(
                saved_delay["years"][str(y)]["cpu_seconds"][addon] for y in PRIMARY_YEARS
            )
            diff = yearly_sum - pool["cpu_seconds"][addon]
            expected_diff = float(comp["2022"][base]) + float(comp["2023"][base])
            assert pool["cpu_seconds"][addon] < yearly_sum
            np.testing.assert_allclose(diff, expected_diff, rtol=1e-9, atol=1e-9)

        expected_verdict = verdicts(saved_delay)
        compare(saved["verdicts"][key], expected_verdict)
        for claim_key, fields in expected_verdict.items():
            for field, val in fields.items():
                if isinstance(val, bool):
                    assert saved["verdicts"][key][claim_key][field] is val

    expected_robust = {
        c: saved["verdicts"]["delay_0"][c]["status"] == saved["verdicts"]["delay_1"][c]["status"]
        for c in ("claim_1", "claim_1_tree_variant", "claim_2")
    }
    assert saved["verdicts"]["robust_to_delay"] == expected_robust


@pytest.mark.parametrize("delay,ref_name", [
    (0, "nyiso-2026-results.json"),
    (1, "nyiso-late-results.json"),
])
def test_reference_2026_anchors(delay, ref_name):
    saved, _ = _load_results()
    y2026 = saved[f"delay_{delay}"]["years"]["2026"]
    ref = json.loads((REF / "results" / ref_name).read_text(encoding="utf-8"))

    assert y2026["zone_hours"] == ref["zone_hours"]
    # Operator, bias_7d, and linear_13 depend only on 2024-09 onward (91d memory / 7d bias /
    # Dec 2025 vintages), where the 2019-2026 and 2024-2026 feature matrices are identical.
    np.testing.assert_allclose(y2026["mae_mw"]["operator"], ref["mae_mw"]["operator"], rtol=1e-9, atol=0)
    np.testing.assert_allclose(y2026["mae_mw"]["bias_7d"], ref["mae_mw"]["bias"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(y2026["mae_mw"]["linear_13"], ref["mae_mw"]["memory"], rtol=1e-9, atol=1e-9)
    # frozen_tree and monthly_tree train from 2024-01-01. In the reference (2024-2026 only),
    # 2024-01-01..2024-01-08/09 lack Dec 2023 history for bias_7d (~1% of training rows),
    # shifting a small fraction of tree splits slightly relative to the 2019-2026 feature build.
    np.testing.assert_allclose(y2026["mae_mw"]["frozen_tree"], ref["mae_mw"]["frozen"], rtol=0.01, atol=0)
    np.testing.assert_allclose(y2026["mae_mw"]["monthly_tree"], ref["mae_mw"]["monthly"], rtol=0.01, atol=0)


def _check_writeups(readme, answer, saved):
    assert EXPECTED_STATUS_LINE in readme.splitlines()

    statements = [
        saved["verdicts"]["delay_0"][k]["statement"]
        for k in ("claim_1", "claim_1_tree_variant", "claim_2")
    ]
    primary_verdict = readme.split("## Verdict\n", 1)[1].split("### Claim 1:", 1)[0]
    for statement in statements:
        assert f"- {statement}" in primary_verdict.splitlines()
        assert f"- {statement}" in answer.split("## Claims and status\n", 1)[1].split("## Evidence", 1)[0].splitlines()

    run0 = saved["delay_0"]
    for scope_name, scope in [("Pooled 2022–2024 scope", run0["pooled_2022_2024"]),
                              *((str(year), run0["years"][str(year)]) for year in YEARS)]:
        heading = "## " if scope_name.startswith("Pooled") else "### "
        table_section = readme.split(heading + scope_name, 1)[1].split("\n##", 1)[0]
        cpu = scope["cpu_seconds"]
        for arm in ARMS:
            seconds = f"{cpu[arm]:.2f}" if arm in cpu else "unmeasured"
            row = (f"| `{arm}` | {scope['mae_mw'][arm]:.3f} | "
                   f"{scope['peak_bias_mw'][arm]:.2f} | {seconds} |")
            assert row in table_section.splitlines(), f"{scope_name}: {arm} table row differs"
        for candidate, control in CONTRASTS:
            contrast = scope["contrasts"][candidate][control]
            lo, hi = contrast["ci95_pct"]
            row = (f"| `{candidate}` | `{control}` | {contrast['gain_pct']:.2f} | "
                   f"[{lo:.2f}, {hi:.2f}] |")
            assert row in table_section.splitlines(), f"{scope_name}: {candidate}/{control} differs"

    for key, arm in (("claim_1", "linear_13"), ("claim_1_tree_variant", "frozen_tree_plus_13")):
        ratio = saved["verdicts"]["delay_0"][key]["cpu_ratio"]
        assert (f"| CPU ratio, pooled CPU of `{arm}` / pooled CPU of `monthly_tree` "
                f"({run0['pooled_2022_2024']['cpu_seconds'][arm]:.2f} / "
                f"{run0['pooled_2022_2024']['cpu_seconds']['monthly_tree']:.2f} s) | "
                f"{ratio:.3f} |") in readme

    pool_mae = run0["pooled_2022_2024"]["mae_mw"]
    assert all(f"`{arm}` {pool_mae[arm]:.3f}" in answer for arm in ARMS)

    cleaned = answer.replace("NOT proved", "")
    assert "proved" not in cleaned.lower()
    assert "proven" not in answer.lower()
    assert "proven" not in readme.lower()


def test_writeups_match_results():
    saved, _ = _load_results()
    readme_path = HERE / "README.md"
    answer_path = HERE / "ANSWER.md"
    assert readme_path.exists(), f"missing {readme_path}"
    assert answer_path.exists(), f"missing {answer_path}"
    _check_writeups(readme_path.read_text(encoding="utf-8"),
                    answer_path.read_text(encoding="utf-8"), saved)


@pytest.fixture(scope="module")
def synthetic_engine_state():
    rng = np.random.default_rng(123)
    start = datetime(2019, 1, 1)
    dense_start = datetime(2021, 9, 1)
    end = datetime(2022, 2, 5)
    # Sparse 2019-01..2021-08 (every 5th/3rd day + 1st of month) for speed; daily from 2021-09.
    days = []
    cur = start
    while cur < dense_start:
        step = 5 if cur.year < 2021 else 3
        if cur.day == 1 or (cur - start).days % step == 0:
            days.append(cur)
        cur += timedelta(days=1)
    cur = dense_start
    while cur <= end:
        days.append(cur)
        cur += timedelta(days=1)
    delayed_days = {
        datetime(2021, 12, 30),
        datetime(2021, 12, 31),
        datetime(2022, 1, 29),
        datetime(2022, 1, 30),
    }
    rows = {}
    release = {}
    peaks = {}
    x_chunks = []
    y_chunks = []
    cursor = 0
    for day_idx, day in enumerate(days):
        hours = np.repeat(np.arange(24), 11)
        zones = np.tile(np.arange(11), 24)
        base_mw = 1000.0 + 40.0 * zones + 80.0 * np.sin(hours * np.pi / 12.0)
        vintage_diff = rng.normal(0.0, 15.0, size=264)
        statewide = np.repeat(12000.0 + 800.0 * np.sin(np.arange(24) * np.pi / 12.0), 11)
        bias_7d = rng.normal(0.0, 10.0, size=264)
        block = np.column_stack([
            zones,
            hours,
            np.full(264, day.weekday()),
            np.full(264, day.month),
            base_mw,
            vintage_diff,
            statewide,
            1000.0 + 40.0 * zones,
            1080.0 + 40.0 * zones,
            bias_7d,
        ]).astype(np.float32)
        target = (
            0.6 * block[:, 5].astype(np.float64)
            + 1.5 * zones
            + 12.0 * np.sin(day_idx / 20.0 + hours * np.pi / 12.0)
            + rng.normal(0.0, 12.0, size=264)
        )
        x_chunks.append(block)
        y_chunks.append(target)
        rows[day] = np.arange(cursor, cursor + 264)
        cursor += 264
        extra = timedelta(days=4) if day in delayed_days else timedelta(days=1)
        release[day] = day + extra + timedelta(hours=1)
        peaks[day] = int(statewide[::11].argmax())

    x = np.vstack(x_chunks)
    y = np.concatenate(y_chunks)
    preds, cpu = predict_arms(x, y, rows, release, years=(2022,), rounds=2)
    return x, y, rows, release, peaks, preds, cpu


def test_engine_no_leak_and_countertest(synthetic_engine_state):
    x, y, rows, release, peaks, preds_base, cpu = synthetic_engine_state
    assert set(cpu) == {"2021", "2022"}
    assert {"frozen_tree", "monthly_tree"} <= set(cpu["2021"])
    assert len(cpu["2022"]) == 6

    test_days = [
        datetime(2022, 1, 31),
        datetime(2022, 2, 1),
        datetime(2022, 2, 3),
    ]
    for d in test_days:
        x_mod = x.copy()
        y_mod = y.copy()
        limit = cutoff(d)
        for k, idx in rows.items():
            if release[k] >= limit:
                y_mod[idx] += 5000.0
            if k > d:
                # Preserve zone/hour indices (cols 0-1) so predicting post-d days stays valid.
                x_mod[idx, 2:] += 5000.0
        preds_mod, _ = predict_arms(x_mod, y_mod, rows, release, years=(2022,), rounds=2)
        for arm in ARMS:
            for t in preds_base[arm]:
                if t <= d:
                    np.testing.assert_array_equal(preds_mod[arm][t], preds_base[arm][t])

    # Counter-test: mutating a released day in the recent 7-day history changes linear arms.
    d_check = datetime(2022, 1, 31)
    released_day = datetime(2022, 1, 25)
    assert release[released_day] < cutoff(d_check)
    y_changed = y.copy()
    y_changed[rows[released_day]] += 500.0
    preds_changed, _ = predict_arms(x, y_changed, rows, release, years=(2022,), rounds=2)
    for arm in ("linear_13", "monthly_tree_plus_13", "frozen_tree_plus_13"):
        assert not np.array_equal(preds_changed[arm][d_check], preds_base[arm][d_check]), arm

    # Score output contract check on the synthetic predictions.
    frame = score(preds_base, y, rows, peaks, delay_days=0)
    assert list(frame.columns) == ["delay_days", "date", "arm", "n", "sae", "peak_bias"]
    assert len(frame) == len(preds_base[ARMS[0]]) * len(ARMS)
    assert list(frame["arm"].iloc[:len(ARMS)]) == list(ARMS)


def test_engine_validation(synthetic_engine_state):
    x, y, rows, release, _, _, _ = synthetic_engine_state

    too_late = {d: idx for d, idx in rows.items() if d >= datetime(2019, 1, 2)}
    with pytest.raises(ValueError):
        predict_arms(x, y, too_late, release, years=(2022,), rounds=2)

    # Non-finite memory feature in 2021 linear fit raises ValueError (linear_13 runs before add-ons).
    nan_days = [
        datetime(2019, 1, 1),
        datetime(2021, 1, 1),
        datetime(2021, 6, 1),
        datetime(2022, 1, 1),
    ]
    nan_rows = {d: rows[d] for d in nan_days}
    nan_release = {d: release[d] for d in nan_days}
    x_nan = x.copy()
    x_nan[rows[datetime(2021, 6, 1)][0], 5] = np.nan
    with pytest.raises(ValueError):
        predict_arms(x_nan, y, nan_rows, nan_release, years=(2022,), rounds=2)


def test_feature_build_no_leak():
    rng = np.random.default_rng(99)
    start = datetime(2022, 1, 1)
    days = [start + timedelta(days=i) for i in range(15)]
    forecasts = {}
    actuals = {}
    for i, day in enumerate(days):
        # Include forecasts for day, day+1, day+2 so fallback vintages exist.
        f_rows = []
        for offset in range(3):
            target_day = day + timedelta(days=offset)
            for h in range(24):
                row = {
                    "Time Stamp": f"{target_day.strftime('%m/%d/%Y')} {h:02d}:00",
                    "NYISO": f"{12000.0 + 100.0 * h:.2f}",
                }
                for z_idx, zone in enumerate(ZONES):
                    row[zone] = f"{1000.0 + 30.0 * z_idx + 10.0 * h + rng.normal(0, 5):.2f}"
                f_rows.append(row)
        # Force day 11 (2022-01-12) forecast file to arrive exactly at cutoff(d) -> fallback.
        f_time = cutoff(day) if i == 11 else day - timedelta(hours=15)
        forecasts[day] = (f_time, f_rows)

        a_rows = []
        for h in range(24):
            stamp = f"{day.strftime('%m/%d/%Y')} {h:02d}:00:00"
            for z_idx, zone in enumerate(ZONES):
                a_rows.append({
                    "Time Stamp": stamp,
                    "Name": zone.upper(),
                    "Time Zone": "EST",
                    "Integrated Load": f"{1010.0 + 30.0 * z_idx + 10.0 * h + rng.normal(0, 8):.2f}",
                })
        # Delay actuals of day 9 (2022-01-10) so it straddles cutoff(2022-01-12).
        a_time = day + timedelta(days=1, hours=12) if i == 9 else day + timedelta(days=1, hours=1)
        actuals[day] = (a_time, a_rows)

    target = datetime(2022, 1, 12)
    limit = cutoff(target)
    for delay in (0, 1):
        x0, _, rows0, rel0, _, _ = prepare(forecasts, actuals, delay_days=delay)
        f_mod = deepcopy(forecasts)
        a_mod = deepcopy(actuals)
        for k, (ftime, frows) in f_mod.items():
            if ftime >= limit:
                for r in frows:
                    r["NYISO"] = "99999.0"
                    for zone in ZONES:
                        r[zone] = "9999.0"
        for k, (_, arows) in a_mod.items():
            if rel0[k] >= limit:
                for r in arows:
                    r["Integrated Load"] = "8888.0"
        x1, _, rows1, _, _, _ = prepare(f_mod, a_mod, delay_days=delay)
        np.testing.assert_array_equal(x1[rows1[target]], x0[rows0[target]])


def test_fit_tree_matches_reference():
    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(400, 10)).astype(np.float32)
    x_train[:, 0] = rng.integers(0, 11, size=400).astype(np.float32)
    y_train = (2.0 * x_train[:, 0] + 1.5 * x_train[:, 5] + rng.normal(size=400)).astype(np.float64)
    x_test = rng.normal(size=(80, 10)).astype(np.float32)
    x_test[:, 0] = rng.integers(0, 11, size=80).astype(np.float32)

    m_rep = fit_tree(x_train, y_train, rounds=100)
    m_ref = ref_fit(x_train, y_train, threads=1)
    np.testing.assert_array_equal(
        m_rep.predict(x_test, num_threads=1),
        m_ref.predict(x_test, num_threads=1),
    )


def test_load_archives_synthetic_cache(tmp_path):
    days = [datetime(2022, 1, 1), datetime(2022, 1, 2)]
    files = {}
    for product in ("isolf", "palIntegrated"):
        buf = io.BytesIO()
        with ZipFile(buf, "w") as zf:
            for d in days:
                info = ZipInfo(f"{d.strftime('%Y%m%d')}{product}.csv", date_time=(2022, 1, d.day, 9, 0, 0))
                csv_text = "\ufeffTime Stamp,Capitl\n01/01/2022 00:00,100\n"
                zf.writestr(info, csv_text.encode("utf-8"))
        name = f"20220101{product}_csv.zip"
        payload = buf.getvalue()
        (tmp_path / name).write_bytes(payload)
        files[name] = hashlib.sha256(payload).hexdigest()

    forecasts, actuals = load_archives(tmp_path, manifest=files, expect_days=None)
    assert sorted(forecasts) == days
    assert sorted(actuals) == days
    assert forecasts[days[0]][0] == datetime(2022, 1, 1, 9, 0, 0)
    assert list(forecasts[days[0]][1][0]) == ["Time Stamp", "Capitl"]

    with pytest.raises(ValueError):
        load_archives(tmp_path, manifest=files, expect_days=3)

    bad = dict(files)
    bad["20220101isolf_csv.zip"] = "0" * 64
    with pytest.raises(ValueError):
        load_archives(tmp_path, manifest=bad, expect_days=None)


def test_scoring_rules_and_validation():
    comp = {
        "2021": {"frozen_tree": 1.0, "monthly_tree": 10.0},
        "2022": {
            "frozen_tree": 1.0, "monthly_tree": 10.0, "linear_13": 2.0,
            "monthly_tree_with_13_features": 12.0,
            "addon_on_monthly_tree": 0.5, "addon_on_frozen_tree": 0.4,
        },
        "2023": {
            "frozen_tree": 1.1, "monthly_tree": 10.0, "linear_13": 2.0,
            "monthly_tree_with_13_features": 12.0,
            "addon_on_monthly_tree": 0.5, "addon_on_frozen_tree": 0.4,
        },
        "2024": {
            "frozen_tree": 1.2, "monthly_tree": 10.0, "linear_13": 2.0,
            "monthly_tree_with_13_features": 12.0,
            "addon_on_monthly_tree": 0.5, "addon_on_frozen_tree": 0.4,
        },
    }
    pool = pooled_cpu(comp)
    assert pool["monthly_tree_plus_13"] == pytest.approx(10.0 + 30.0 + 1.5)
    assert sum(arm_cpu(comp, y)["monthly_tree_plus_13"] for y in PRIMARY_YEARS) - pool["monthly_tree_plus_13"] == pytest.approx(20.0)
    with pytest.raises(ValueError):
        pooled_cpu(comp, years=(2022, 2024))

    dates = pd.date_range("2022-01-01", periods=14, freq="D")
    rows = [
        {"delay_days": 0, "date": d.date().isoformat(), "arm": a, "n": 264, "sae": 1000.0, "peak_bias": 0.0}
        for d in dates for a in ARMS
    ]
    df = pd.DataFrame(rows)
    assert summarize_scope(df)["days"] == 14
    with pytest.raises(ValueError):
        summarize_scope(df[df["date"] != "2022-01-05"])
    with pytest.raises(ValueError):
        summarize_scope(df[df["arm"] != "linear_13"])
    for bad_delay in (np.nan, np.inf, -np.inf):
        damaged = df.astype({"delay_days": float})
        damaged.loc[0, "delay_days"] = bad_delay
        with pytest.raises(ValueError, match="non-finite value in delay_days"):
            summarize_scope(damaged)


def test_run_cli_synthetic(tmp_path, monkeypatch, capsys):
    def fake_load(cache, manifest=None, expect_days=2891):
        return {"cache": Path(cache)}, {}

    def fake_replay(forecasts, actuals, delay_days=0, years=YEARS, rounds=100):
        rng = np.random.default_rng(10 + delay_days)
        records = [
            (delay_days, d.date().isoformat(), arm, 264,
             float(264.0 * (80.0 - i) + rng.normal(0, 5)), 0.0)
            for y in years
            for d in pd.date_range(f"{y}-01-01", periods=expected_days(y), freq="D")
            for i, arm in enumerate(ARMS)
        ]
        df = pd.DataFrame.from_records(
            records, columns=["delay_days", "date", "arm", "n", "sae", "peak_bias"],
        )
        comp = {"2021": {"frozen_tree": 1.0, "monthly_tree": 10.0}}
        for y in years:
            comp[str(y)] = {
                "frozen_tree": 1.0, "monthly_tree": 10.0, "linear_13": 0.5,
                "monthly_tree_with_13_features": 12.0,
                "addon_on_monthly_tree": 0.5, "addon_on_frozen_tree": 0.4,
            }
        return df, comp, [f"2022-01-0{delay_days + 1}"]

    monkeypatch.setattr(replication, "load_archives", fake_load)
    monkeypatch.setattr(replication, "replay", fake_replay)

    out_dir = tmp_path / "out"
    assert run.main(["--cache", str(tmp_path / "cache"), "--output", str(out_dir), "--delay-days", "0"]) == 0
    assert not out_dir.exists()
    d0 = json.loads(capsys.readouterr().out)
    assert d0["fallback_dates"] == ["2022-01-01"]
    assert d0["pooled_2022_2024"]["days"] == 1096

    assert run.main(["--cache", str(tmp_path / "cache"), "--output", str(out_dir)]) == 0
    losses = pd.read_csv(out_dir / "nyiso-multiyear-losses.csv.gz")
    assert len(losses) == 28720
    res = json.loads((out_dir / "nyiso-multiyear-results.json").read_text(encoding="utf-8"))
    assert res["protocol"] == EXPECTED_PROTOCOL
    assert res["protocol_sha256"] == _lf_sha256(HERE / "protocol.md")
    assert res["sources_sha256"] == _lf_sha256(HERE / "sources.json")
    assert set(res["environment"]) == {"python", "numpy", "scipy", "pandas", "lightgbm", "platform", "processor"}
    assert all(isinstance(v, str) for v in res["environment"].values())
    assert set(res["verdicts"]) == {"delay_0", "delay_1", "robust_to_delay"}


def test_stronger_comparison():
    import stronger_comparison

    saved = json.loads((HERE / "results/stronger-comparison.json").read_text(encoding="utf-8"))
    compare(stronger_comparison.compute(), saved)


def main():
    audit = HERE / "audit_check.py"
    if not audit.is_file():
        raise SystemExit(f"Missing required audit checks: {audit}")
    args = [__file__, str(audit), str(HERE / "test_regressions.py"), "-q"]
    return pytest.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
