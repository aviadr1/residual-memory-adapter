"""Offline tests and main-study agreement checks for the independent NYISO audit."""

from __future__ import annotations

import ast
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import audit  # noqa: E402

RESULTS_DIR = STUDY_DIR / "results"
AUDIT_LOSSES = RESULTS_DIR / "nyiso-multiyear-audit-losses.csv.gz"
AUDIT_JSON = RESULTS_DIR / "nyiso-multiyear-audit.json"
MAIN_LOSSES = RESULTS_DIR / "nyiso-multiyear-losses.csv.gz"
MAIN_JSON = RESULTS_DIR / "nyiso-multiyear-results.json"
SOURCES_JSON = STUDY_DIR / "sources.json"

ALLOWED_TOP_LEVEL_IMPORTS = {
    "__future__",
    "argparse",
    "csv",
    "datetime",
    "hashlib",
    "io",
    "itertools",
    "json",
    "math",
    "pathlib",
    "urllib",
    "zipfile",
    "lightgbm",
    "numpy",
    "pandas",
    "scipy",
}

FORBIDDEN_IMPORT_FRAGMENTS = (
    "nyiso",
    "replay",
    "checks",
    "replication",
    "scoring",
    "common",
)

EXPECTED_YEAR_DAYS = {
    "2022": 365,
    "2023": 365,
    "2024": 366,
    "2025": 365,
    "2026": 334,
}


def test_clock_strict_cutoff() -> None:
    day = datetime(2022, 6, 15)
    cut = datetime(2022, 6, 14, 10, 0, 0)
    assert audit.cutoff(day) == cut

    f_before = datetime(2022, 6, 15)
    f_exact = datetime(2022, 6, 14)
    f_after = datetime(2022, 6, 13)
    forecast_times = {
        f_before: cut - timedelta(seconds=1),
        f_exact: cut,
        f_after: cut + timedelta(seconds=1),
    }

    a_visible_d0_only = datetime(2022, 6, 13)
    a_exact_mtime = datetime(2022, 6, 12)
    a_day_plus_1_after_cut = datetime(2022, 6, 14)
    actual_times = {
        a_visible_d0_only: datetime(2022, 6, 14, 0, 5, 0),
        a_exact_mtime: cut,
        a_day_plus_1_after_cut: datetime(2022, 6, 14, 1, 0, 0),
    }

    vis_f0, vis_a0 = audit.as_of(forecast_times, actual_times, day, delay_days=0)
    assert vis_f0 == {f_before}
    assert f_exact not in vis_f0
    assert vis_a0 == {a_visible_d0_only}
    assert a_exact_mtime not in vis_a0
    assert a_day_plus_1_after_cut not in vis_a0

    vis_f1, vis_a1 = audit.as_of(forecast_times, actual_times, day, delay_days=1)
    assert vis_f1 == {f_before}
    assert vis_a1 == set()

    actual_times[datetime(2022, 6, 11)] = datetime(2022, 6, 12, 0, 5, 0)
    _, vis_a1_prev = audit.as_of(forecast_times, actual_times, day, delay_days=1)
    assert vis_a1_prev == {datetime(2022, 6, 11)}


@pytest.mark.parametrize("n", [17, 365, 1096])
def test_block_interval_matches_direct_loop(n: int) -> None:
    rng = np.random.default_rng(123 + n)
    control = rng.uniform(500.0, 1500.0, size=n)
    candidate = control * rng.uniform(0.92, 1.03, size=n)

    got = audit.block_interval(control, candidate)

    blocks = math.ceil(n / 7)
    starts = np.random.default_rng(42).integers(n, size=(10000, blocks))
    stats = np.empty(10000, dtype=np.float64)
    for b in range(10000):
        idx = []
        for s in starts[b]:
            for offset in range(7):
                idx.append((int(s) + offset) % n)
                if len(idx) == n:
                    break
            if len(idx) == n:
                break
        sum_c = sum(float(candidate[i]) for i in idx)
        sum_b = sum(float(control[i]) for i in idx)
        stats[b] = 100.0 * (1.0 - sum_c / sum_b)
    expected = [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))]

    assert abs(got[0] - expected[0]) < 1e-11
    assert abs(got[1] - expected[1]) < 1e-11


def test_smooth_l1_matches_lbfgsb() -> None:
    rng = np.random.default_rng(99)
    z = rng.normal(0.0, 50.0, size=(1500, 13))
    w_true = rng.normal(0.0, 0.15, size=13)
    t = z @ w_true + rng.normal(0.0, 15.0, size=1500)

    w_audit = audit.fit_smooth_l1(z, t)

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        e = z @ w - t
        s = np.hypot(e, 1.0)
        return float(np.mean(s)), (z.T @ (e / s)) / len(t)

    res = minimize(
        obj_and_grad,
        np.zeros(13),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12},
    )
    assert res.success
    obj_a, grad_a = obj_and_grad(w_audit)
    obj_l, _ = obj_and_grad(res.x)
    assert float(np.max(np.abs(grad_a))) < 1e-8
    assert abs(obj_a - obj_l) < 1e-10
    assert float(np.max(np.abs(w_audit - res.x))) < 1e-5

    z_bad = z.copy()
    z_bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        audit.fit_smooth_l1(z_bad, t)


def test_audit_imports_nothing_forbidden() -> None:
    tree = ast.parse((STUDY_DIR / "audit.py").read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)

    for mod in found:
        top = mod.split(".", 1)[0]
        assert top in ALLOWED_TOP_LEVEL_IMPORTS, f"Unexpected import in audit.py: {mod}"
        lower = mod.lower()
        for bad in FORBIDDEN_IMPORT_FRAGMENTS:
            assert bad not in lower, f"Forbidden import fragment {bad!r} in {mod!r}"


def _make_synthetic_archive(
    start: datetime,
    end: datetime,
) -> tuple[
    dict[datetime, tuple[datetime, list[dict[str, str]]]],
    dict[datetime, tuple[datetime, list[dict[str, str]]]],
]:
    rng = np.random.default_rng(2026)
    forecasts: dict[datetime, tuple[datetime, list[dict[str, str]]]] = {}
    actuals: dict[datetime, tuple[datetime, list[dict[str, str]]]] = {}

    day = start
    days: list[datetime] = []
    while day <= end:
        days.append(day)
        day += timedelta(days=1)

    zone_base = np.linspace(400.0, 4500.0, len(audit.ZONES))
    day_fc_grid: dict[datetime, tuple[list[tuple[int, str]], np.ndarray]] = {}
    for d in days:
        if d.month == 3 and d.day == 10:
            hours_tz = [(h, "EST" if h < 2 else "EDT") for h in range(24) if h != 2]
        elif d.month == 11 and d.day == 3:
            hours_tz = (
                [(0, "EDT"), (1, "EDT"), (1, "EST")]
                + [(h, "EST") for h in range(2, 24)]
            )
        else:
            hours_tz = [(h, "EST") for h in range(24)]

        h_arr = np.array([h for h, _ in hours_tz], dtype=np.float64)[:, None]
        shape = 1.0 + 0.15 * np.sin((h_arr - 6.0) * math.pi / 12.0)
        fc = np.round(zone_base[None, :] * shape + rng.normal(0.0, 25.0, size=(len(hours_tz), 11)))
        day_fc_grid[d] = (hours_tz, fc)

        act_rows: list[dict[str, str]] = []
        date_str = d.strftime("%m/%d/%Y")
        drift = 20.0 * math.sin(d.timetuple().tm_yday / 40.0)
        for h_pos, (h, tz) in enumerate(hours_tz):
            ts = f"{date_str} {h:02d}:00:00"
            for z_idx, z_upper in enumerate(audit.ZONE_UPPER):
                load = float(fc[h_pos, z_idx] + drift + rng.normal(0.0, 15.0))
                act_rows.append(
                    {
                        "Time Stamp": ts,
                        "Time Zone": tz,
                        "Name": z_upper,
                        "PTID": str(61750 + z_idx),
                        "Integrated Load": f"{load:.2f}",
                    }
                )
        actuals[d] = (d + timedelta(days=1, minutes=7), act_rows)

    for idx, d in enumerate(days):
        fc_rows: list[dict[str, str]] = []
        for horizon in (0, 1):
            if idx + horizon >= len(days):
                continue
            target = days[idx + horizon]
            hours_tz, fc = day_fc_grid[target]
            date_str = target.strftime("%m/%d/%Y")
            shift = 0.0 if horizon == 0 else -12.0
            for h_pos, (h, _) in enumerate(hours_tz):
                row: dict[str, str] = {"Time Stamp": f"{date_str} {h:02d}:00"}
                total = 0.0
                for z_idx, zone in enumerate(audit.ZONES):
                    val = float(fc[h_pos, z_idx] + shift)
                    row[zone] = f"{val:.0f}"
                    total += val
                row["NYISO"] = f"{total:.0f}"
                fc_rows.append(row)
        forecasts[d] = (d - timedelta(days=1) + timedelta(hours=7, minutes=5), fc_rows)

    return forecasts, actuals


def test_no_leak_on_synthetic_archive() -> None:
    start = datetime(2019, 1, 1)
    end = datetime(2022, 2, 5)
    target_day = datetime(2022, 2, 3)

    forecasts, actuals = _make_synthetic_archive(start, end)
    _, preds_orig, _ = audit.simulate_delay(
        forecasts, actuals, delay_days=0, scored_years=(2022,), rounds=5
    )

    f_times = {d: t for d, (t, _) in forecasts.items()}
    a_times = {d: t for d, (t, _) in actuals.items()}
    vis_f, vis_a = audit.as_of(f_times, a_times, target_day, delay_days=0)

    forecasts_mut = dict(forecasts)
    actuals_mut = dict(actuals)

    for d, (t, rows) in forecasts.items():
        if d not in vis_f:
            mut_rows = []
            for row in rows:
                r = dict(row)
                for zone in audit.ZONES:
                    r[zone] = f"{float(r[zone]) + 9999.0:.0f}"
                r["NYISO"] = f"{float(r['NYISO']) + 11.0 * 9999.0:.0f}"
                mut_rows.append(r)
            forecasts_mut[d] = (t, mut_rows)

    for d, (t, rows) in actuals.items():
        if d not in vis_a:
            mut_rows = [
                {**row, "Integrated Load": f"{float(row['Integrated Load']) + 7777.0:.2f}"}
                for row in rows
            ]
            actuals_mut[d] = (t, mut_rows)

    _, preds_mut, _ = audit.simulate_delay(
        forecasts_mut, actuals_mut, delay_days=0, scored_years=(2022,), rounds=5
    )

    for arm in audit.ARMS:
        assert np.array_equal(preds_orig[arm][target_day], preds_mut[arm][target_day]), (
            f"Leak detected in arm {arm} on {target_day.date()}"
        )

    # Counter-test: changing a released actual in early 2022 must change memory-based arms.
    actuals_counter = dict(actuals)
    released_day = datetime(2022, 1, 20)
    assert released_day in vis_a
    t_rel, rows_rel = actuals_counter[released_day]
    actuals_counter[released_day] = (
        t_rel,
        [
            {**row, "Integrated Load": f"{float(row['Integrated Load']) + 500.0:.2f}"}
            for row in rows_rel
        ],
    )
    _, preds_counter, _ = audit.simulate_delay(
        forecasts, actuals_counter, delay_days=0, scored_years=(2022,), rounds=5
    )
    for arm in ("linear_13", "monthly_tree_plus_13", "frozen_tree_plus_13"):
        assert not np.array_equal(preds_orig[arm][target_day], preds_counter[arm][target_day]), (
            f"Expected {arm} to react to released actual on {released_day.date()}"
        )


def test_audit_results_complete() -> None:
    if not (AUDIT_LOSSES.exists() and AUDIT_JSON.exists()):
        pytest.skip("Audit result files have not been generated yet")

    df = pd.read_csv(AUDIT_LOSSES)
    assert list(df.columns) == ["delay_days", "date", "arm", "n", "sae", "peak_bias"]
    assert len(df) == 28720
    assert set(df["delay_days"].unique()) == {0, 1}
    assert set(df["arm"].unique()) == set(audit.ARMS)
    assert not df["date"].str.startswith("2021-").any()
    assert np.all(np.isfinite(df[["n", "sae", "peak_bias"]].to_numpy(dtype=np.float64)))

    data = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    assert len(data["archive_sha256"]) == 190
    assert all(len(v) == 64 for v in data["archive_sha256"].values())

    for d_key in ("delay_0", "delay_1"):
        block = data[d_key]
        for year, exp_days in EXPECTED_YEAR_DAYS.items():
            ys = block["years"][year]
            assert ys["days"] == exp_days
            assert ys["zone_hours"] == 264 * exp_days
            assert set(ys["mae_mw"]) == set(audit.ARMS)
            for cand, ctrl in audit.CONTRASTS:
                c = ys["contrasts"][cand][ctrl]
                assert np.isfinite(c["gain_pct"])
                assert len(c["ci95_pct"]) == 2 and all(np.isfinite(x) for x in c["ci95_pct"])

        pooled = block["pooled_2022_2024"]
        assert pooled["days"] == 1096
        assert pooled["zone_hours"] == 264 * 1096
        assert set(pooled["mae_mw"]) == set(audit.ARMS)

        verdict = data["verdicts"][d_key]
        for k in ("claim_1", "claim_1_tree_variant"):
            assert set(verdict[k]) == {
                "noninferior_to_monthly_tree",
                "superior_to_monthly_tree",
                "beats_frozen_tree",
                "consistent_across_years",
            }
            assert all(isinstance(v, bool) for v in verdict[k].values())
        assert set(verdict["claim_2"]) == {
            "beats_monthly_tree",
            "consistent_across_years",
            "beats_feature_control",
            "feature_control_beats_monthly_tree",
        }
        assert all(isinstance(v, bool) for v in verdict["claim_2"].values())


def test_agreement_with_main() -> None:
    missing_main = [p.name for p in (MAIN_JSON, MAIN_LOSSES, SOURCES_JSON) if not p.exists()]
    assert not missing_main, f"Main study result files absent: {', '.join(missing_main)}"
    missing_audit = [p.name for p in (AUDIT_JSON, AUDIT_LOSSES) if not p.exists()]
    assert not missing_audit, f"Audit result files absent: {', '.join(missing_audit)}"

    audit_res = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    main_res = json.loads(MAIN_JSON.read_text(encoding="utf-8"))
    sources = json.loads(SOURCES_JSON.read_text(encoding="utf-8"))

    # 1. archive_sha256 equals sources.json
    assert audit_res["archive_sha256"] == sources

    # 2. Same (delay, date, arm) rows with equal n; per-day sae for operator and bias_7d
    df_a = pd.read_csv(AUDIT_LOSSES).sort_values(["delay_days", "date", "arm"]).reset_index(drop=True)
    df_m = pd.read_csv(MAIN_LOSSES).sort_values(["delay_days", "date", "arm"]).reset_index(drop=True)
    assert len(df_a) == len(df_m)
    assert (df_a["delay_days"] == df_m["delay_days"]).all()
    assert (df_a["date"] == df_m["date"]).all()
    assert (df_a["arm"] == df_m["arm"]).all()
    assert (df_a["n"] == df_m["n"]).all()

    for arm, rtol in (("operator", 1e-9), ("bias_7d", 1e-5)):
        mask = df_a["arm"] == arm
        sae_a = df_a.loc[mask, "sae"].to_numpy(dtype=np.float64)
        sae_m = df_m.loc[mask, "sae"].to_numpy(dtype=np.float64)
        assert np.allclose(sae_a, sae_m, rtol=rtol, atol=0.0), (
            f"Per-day sae mismatch for {arm} beyond relative {rtol}"
        )

    tree_arms = (
        "frozen_tree",
        "monthly_tree",
        "monthly_tree_plus_13",
        "monthly_tree_with_13_features",
        "frozen_tree_plus_13",
    )
    tight_contrasts = {("linear_13", "operator"), ("linear_13", "bias_7d")}

    for d_key in ("delay_0", "delay_1"):
        # 3. Per-year MAE tolerances
        for year in EXPECTED_YEAR_DAYS:
            mae_a = audit_res[d_key]["years"][year]["mae_mw"]
            mae_m = main_res[d_key]["years"][year]["mae_mw"]
            assert abs(mae_a["linear_13"] - mae_m["linear_13"]) <= 1e-3 * abs(mae_m["linear_13"]), (
                f"{d_key} {year} linear_13 MAE differs by more than 1e-3 relative"
            )
            for arm in tree_arms:
                assert abs(mae_a[arm] - mae_m[arm]) <= 5e-3 * abs(mae_m[arm]), (
                    f"{d_key} {year} {arm} MAE differs by more than 5e-3 relative"
                )

        # 4. Pooled gain_pct and interval end tolerances
        pc_a = audit_res[d_key]["pooled_2022_2024"]["contrasts"]
        pc_m = main_res[d_key]["pooled_2022_2024"]["contrasts"]
        for cand, ctrl in audit.CONTRASTS:
            tol_gain = 0.05 if (cand, ctrl) in tight_contrasts else 0.5
            g_a = pc_a[cand][ctrl]["gain_pct"]
            g_m = pc_m[cand][ctrl]["gain_pct"]
            assert abs(g_a - g_m) <= tol_gain, (
                f"{d_key} pooled gain_pct mismatch for ({cand}, {ctrl}): {g_a} vs {g_m}"
            )
            ci_a = pc_a[cand][ctrl]["ci95_pct"]
            ci_m = pc_m[cand][ctrl]["ci95_pct"]
            assert abs(ci_a[0] - ci_m[0]) <= 0.6 and abs(ci_a[1] - ci_m[1]) <= 0.6, (
                f"{d_key} pooled CI mismatch for ({cand}, {ctrl}): {ci_a} vs {ci_m}"
            )

        # 5. Every accuracy boolean in verdicts equal to main
        va = audit_res["verdicts"][d_key]
        vm = main_res["verdicts"][d_key]
        for claim_key, fields in va.items():
            for field, val in fields.items():
                assert val is vm[claim_key][field], (
                    f"{d_key} verdict mismatch on {claim_key}.{field}: "
                    f"audit={val} vs main={vm[claim_key][field]}"
                )
