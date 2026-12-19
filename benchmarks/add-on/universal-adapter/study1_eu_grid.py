"""Study 1: Frozen UniversalAdapter on OPSD European Electricity Grid (2016-2019).

Unseen continent (10 ENTSO-E European grids). Uses UniversalAdapter(task='regression')
with exact frozen defaults (commit 7f4ce53) and zero dataset-specific correction code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import process_time

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from residual_memory_adapter import UniversalAdapter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from replay import paired_interval  # noqa: E402

COUNTRIES = ["DE", "FR", "GB_UKM", "IT", "ES", "PL", "SE", "NO", "NL", "BE"]
TRAIN_START = pd.Timestamp("2016-01-01", tz="UTC")
TEST_START = pd.Timestamp("2017-01-01", tz="UTC")
TEST_STOP = pd.Timestamp("2020-01-01", tz="UTC")


def load_panel(cache: Path) -> pd.DataFrame:
    csv_path = cache / "opsd_60min.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
    cols = ["utc_timestamp"]
    for c in COUNTRIES:
        cols.append(f"{c}_load_actual_entsoe_transparency")
        cols.append(f"{c}_load_forecast_entsoe_transparency")
    df = pd.read_csv(csv_path, usecols=cols)
    df["ts"] = pd.to_datetime(df["utc_timestamp"], utc=True)
    df = df[(df["ts"] >= TRAIN_START) & (df["ts"] < TEST_STOP)].sort_values("ts").reset_index(drop=True)
    return df


def build_daily_dataset(df: pd.DataFrame):
    """Build strictly causal daily arrays with a 1-day release lag (day d uses <= d-2)."""
    df["date"] = df["ts"].dt.floor("D")
    days = sorted(df["date"].unique())
    day_to_rows: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    # Precompute country-day mean errors for strictly causal 7-day rolling bias (<= d-2)
    daily_err_by_c: dict[pd.Timestamp, np.ndarray] = {}
    prev_fcst_by_c: dict[pd.Timestamp, np.ndarray] = {}

    for d, grp in df.groupby("date", sort=True):
        if len(grp) != 24:
            continue
        hours = grp["ts"].dt.hour.to_numpy(dtype=np.int64)
        dow = int(d.day_of_week)
        month = int(d.month)
        errs = np.full(len(COUNTRIES), np.nan)
        fcsts_today = np.full((24, len(COUNTRIES)), np.nan)
        actuals_today = np.full((24, len(COUNTRIES)), np.nan)
        for ci, c in enumerate(COUNTRIES):
            a = grp[f"{c}_load_actual_entsoe_transparency"].to_numpy(dtype=np.float64)
            f = grp[f"{c}_load_forecast_entsoe_transparency"].to_numpy(dtype=np.float64)
            fcsts_today[:, ci] = f
            actuals_today[:, ci] = a
            valid = np.isfinite(a) & np.isfinite(f)
            if np.any(valid):
                errs[ci] = float(np.mean(a[valid] - f[valid]))
        daily_err_by_c[d] = errs
        prev_fcst_by_c[d] = fcsts_today

        # Strictly causal 7-day bias using days d-8 .. d-2 (1-day release lag!)
        hist_errs = []
        for lag in range(2, 9):
            prev_d = d - pd.Timedelta(days=lag)
            if prev_d in daily_err_by_c:
                hist_errs.append(daily_err_by_c[prev_d])
        if hist_errs:
            bias7 = np.nanmean(np.vstack(hist_errs), axis=0)
            bias7 = np.where(np.isfinite(bias7), bias7, 0.0)
        else:
            bias7 = np.zeros(len(COUNTRIES), dtype=np.float64)

        prev_f = prev_fcst_by_c.get(d - pd.Timedelta(days=1))
        rows_x, rows_y, rows_c, rows_h = [], [], [], []
        for ci in range(len(COUNTRIES)):
            a = actuals_today[:, ci]
            f = fcsts_today[:, ci]
            valid = np.isfinite(a) & np.isfinite(f)
            if not np.any(valid):
                continue
            f_diff = (f - prev_f[:, ci]) if prev_f is not None else np.zeros(24)
            f_diff = np.where(np.isfinite(f_diff), f_diff, 0.0)
            for h_idx in np.flatnonzero(valid):
                rows_x.append([ci, hours[h_idx], dow, month, f[h_idx], f_diff[h_idx], bias7[ci]])
                rows_y.append(a[h_idx] - f[h_idx])
                rows_c.append(ci)
                rows_h.append(int(hours[h_idx]))
        if rows_x:
            day_to_rows[d] = (
                np.asarray(rows_x, dtype=np.float32),
                np.asarray(rows_y, dtype=np.float64),
                np.asarray(rows_c, dtype=np.int64),
                np.asarray(rows_h, dtype=np.int64),
            )
    return days, day_to_rows


def fit_tree(x: np.ndarray, y: np.ndarray, seed: int = 42):
    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=40,
        subsample_for_bin=50_000,
        colsample_bytree=0.9,
        subsample=0.8,
        subsample_freq=1,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
        force_col_wise=True,
    )
    model.fit(x, y)
    return model


def run_study(cache: Path, out_dir: Path) -> dict:
    df = load_panel(cache)
    all_days, day_to_rows = build_daily_dataset(df)
    all_days = [d for d in all_days if d in day_to_rows]
    test_days = [d for d in all_days if d >= TEST_START]

    # Strict 1-day release lag: before issuing day d, only days <= d - 2 days are visible.
    def eligible_days(d: pd.Timestamp) -> list[pd.Timestamp]:
        cutoff = d - pd.Timedelta(days=2)
        return [k for k in all_days if k <= cutoff]

    arms_pred: dict[str, dict[pd.Timestamp, np.ndarray]] = {
        k: {} for k in (
            "operator",
            "bias_7d",
            "yearly_tree",
            "monthly_tree",
            "yearly_tree_plus_universal",
            "monthly_tree_plus_universal",
        )
    }
    cpu_seconds: dict[str, float] = {}

    # 1. Operator & 7-day bias
    for d in test_days:
        x, y, _, _ = day_to_rows[d]
        arms_pred["operator"][d] = np.zeros(len(y), dtype=np.float64)
        arms_pred["bias_7d"][d] = x[:, 6].astype(np.float64)

    # 2. Yearly tree & Monthly tree (single-thread CPU timed)
    for arm_name, is_monthly in (("yearly_tree", False), ("monthly_tree", True)):
        t0 = process_time()
        model = None
        last_key = None
        for d in test_days:
            refit_key = (d.year, d.month) if is_monthly else (d.year,)
            if refit_key != last_key:
                elig = eligible_days(d)
                # Keep trailing 365 eligible days to match fixed rolling annual window
                elig_win = elig[-365:]
                x_tr = np.vstack([day_to_rows[k][0] for k in elig_win])
                y_tr = np.concatenate([day_to_rows[k][1] for k in elig_win])
                model = fit_tree(x_tr, y_tr, seed=42)
                last_key = refit_key
            arms_pred[arm_name][d] = model.predict(day_to_rows[d][0], num_threads=1)
        cpu_seconds[arm_name] = process_time() - t0

    # 3. Frozen UniversalAdapter(task="regression") on top of yearly_tree and monthly_tree
    # Strict causal 1-day release lag: on day d, ingest day d - 2 using the base prediction issued on d - 2!
    for base_arm, out_arm in (
        ("yearly_tree", "yearly_tree_plus_universal"),
        ("monthly_tree", "monthly_tree_plus_universal"),
    ):
        t0 = process_time()
        adapter = UniversalAdapter(task="regression")
        pending_issued: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]] = {}
        ingested: set[pd.Timestamp] = set()

        for d in test_days:
            # First ingest any previously issued days whose actuals are now released (<= d - 2d)
            cutoff = d - pd.Timedelta(days=2)
            for ready_d in sorted(k for k in pending_issued if k <= cutoff and k not in ingested):
                b_old, y_old, c_old, h_old, deltas_old = pending_issued.pop(ready_d)
                adapter.update(b_old, y_old, entity_id=c_old, slot=h_old, channel_deltas=deltas_old)
                ingested.add(ready_d)

            _, y_d, c_d, h_d = day_to_rows[d]
            base_d = arms_pred[base_arm][d]
            pred_d, diag_d = adapter.predict_with_diagnostics(base_d, entity_id=c_d, slot=h_d)
            arms_pred[out_arm][d] = pred_d
            pending_issued[d] = (base_d, y_d, c_d, h_d, diag_d["channel_deltas"])

        adapter_cpu = process_time() - t0
        cpu_seconds[out_arm + "_adapter_only"] = adapter_cpu
        cpu_seconds[out_arm] = cpu_seconds[base_arm] + adapter_cpu
        if base_arm == "yearly_tree":
            yearly_weights = adapter.channel_weights()
        else:
            monthly_weights = adapter.channel_weights()

    # Build daily loss table (keeping all 10 countries together per day for circular 7-day block bootstrap)
    records = []
    for arm, pred_map in arms_pred.items():
        for d in test_days:
            y_d = day_to_rows[d][1]
            err = pred_map[d] - y_d
            records.append(
                {
                    "date": d.date().isoformat(),
                    "year": int(d.year),
                    "arm": arm,
                    "n": int(len(err)),
                    "sae": float(np.abs(err).sum()),
                    "sse": float(err @ err),
                }
            )
    losses = pd.DataFrame(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    losses.to_csv(out_dir / "study1-eu-grid-losses.csv.gz", index=False)

    # Summarize overall (2017-2019) & per-year
    def summarize_frame(sub: pd.DataFrame) -> dict:
        agg = sub.groupby("arm", sort=False).agg(n=("n", "sum"), sae=("sae", "sum"), sse=("sse", "sum"))
        mae = {a: float(row.sae / row.n) for a, row in agg.iterrows()}
        rmse = {a: float(np.sqrt(row.sse / row.n)) for a, row in agg.iterrows()}

        def contrast_mae(cand: str, ref: str) -> dict:
            c_df = sub[sub.arm == cand].sort_values("date")
            r_df = sub[sub.arm == ref].sort_values("date")
            c_sae, r_sae = c_df.sae.to_numpy(), r_df.sae.to_numpy()
            gain = 100.0 * (1.0 - c_sae.sum() / r_sae.sum())
            lo, hi = paired_interval(r_sae, c_sae, block=7, draws=10_000, squared=False)
            return {"mae_gain_pct": float(gain), "ci95_pct": [float(lo), float(hi)]}

        def contrast_rmse(cand: str, ref: str) -> dict:
            c_df = sub[sub.arm == cand].sort_values("date")
            r_df = sub[sub.arm == ref].sort_values("date")
            c_sse, r_sse = c_df.sse.to_numpy(), r_df.sse.to_numpy()
            gain = 100.0 * (1.0 - np.sqrt(c_sse.sum() / r_sse.sum()))
            lo, hi = paired_interval(r_sse, c_sse, block=7, draws=10_000, squared=True)
            return {"rmse_gain_pct": float(gain), "ci95_pct": [float(lo), float(hi)]}

        return {
            "days": int(sub[sub.arm == "operator"].shape[0]),
            "zone_hours": int(agg.loc["operator", "n"]),
            "mae_mw": mae,
            "rmse_mw": rmse,
            "contrasts_mae": {
                "yearly_plus_universal_vs_yearly": contrast_mae("yearly_tree_plus_universal", "yearly_tree"),
                "yearly_plus_universal_vs_monthly": contrast_mae("yearly_tree_plus_universal", "monthly_tree"),
                "monthly_plus_universal_vs_monthly": contrast_mae("monthly_tree_plus_universal", "monthly_tree"),
                "yearly_plus_universal_vs_operator": contrast_mae("yearly_tree_plus_universal", "operator"),
                "yearly_plus_universal_vs_bias7d": contrast_mae("yearly_tree_plus_universal", "bias_7d"),
            },
            "contrasts_rmse": {
                "yearly_plus_universal_vs_yearly": contrast_rmse("yearly_tree_plus_universal", "yearly_tree"),
                "yearly_plus_universal_vs_monthly": contrast_rmse("yearly_tree_plus_universal", "monthly_tree"),
                "monthly_plus_universal_vs_monthly": contrast_rmse("monthly_tree_plus_universal", "monthly_tree"),
            },
        }

    overall = summarize_frame(losses)
    by_year = {str(y): summarize_frame(losses[losses.year == y]) for y in (2017, 2018, 2019)}

    cpu_ratio = cpu_seconds["yearly_tree_plus_universal"] / cpu_seconds["monthly_tree"]
    c_yy = overall["contrasts_mae"]["yearly_plus_universal_vs_yearly"]
    c_ym = overall["contrasts_mae"]["yearly_plus_universal_vs_monthly"]
    c_mm = overall["contrasts_mae"]["monthly_plus_universal_vs_monthly"]

    verdict = {
        "efficiency_win": bool(cpu_ratio <= 0.50 and c_yy["ci95_pct"][0] > 0.0 and c_ym["ci95_pct"][0] >= -0.5),
        "addon_win": bool(c_mm["ci95_pct"][0] > 0.0),
        "cpu_ratio_yearly_plus_u_vs_monthly": float(cpu_ratio),
        "cpu_savings_pct": float(100.0 * (1.0 - cpu_ratio)),
    }

    result = {
        "study": "eu_grid_opsd_2017_2019",
        "countries": COUNTRIES,
        "cpu_seconds": cpu_seconds,
        "learned_weights": {
            "yearly_tree_plus_universal": yearly_weights,
            "monthly_tree_plus_universal": monthly_weights,
        },
        "overall": overall,
        "by_year": by_year,
        "verdict": verdict,
    }
    (out_dir / "study1-eu-grid-results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    cache_dir = Path.home() / ".cache" / "rma-universal"
    out_dir = HERE / "results"
    with threadpool_limits(limits=1):
        res = run_study(cache_dir, out_dir)
    print(json.dumps({"verdict": res["verdict"], "mae_mw": res["overall"]["mae_mw"],
                      "contrasts_mae": res["overall"]["contrasts_mae"],
                      "cpu_seconds": res["cpu_seconds"],
                      "learned_weights": res["learned_weights"]}, indent=2))
