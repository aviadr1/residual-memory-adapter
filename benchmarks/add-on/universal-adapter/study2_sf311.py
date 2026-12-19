"""Study 2: Frozen UniversalAdapter on San Francisco 311 Abandoned Vehicles (2021-2024).

Unseen city & agency (SF DPT Abandoned Vehicles Work Queue). Uses
UniversalAdapter(task='regression', clip_bounds=(0.0, 30.0)) with exact frozen
defaults (commit 7f4ce53) and zero dataset-specific correction code.
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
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

DAY = pd.Timedelta(days=1)
CAP = 30.0
SEEDS = (42, 43, 44)
WARMUP_START = pd.Timestamp("2021-10-01")
TEST_START = pd.Timestamp("2022-01-01")
TEST_STOP = pd.Timestamp("2025-01-01")
API = "https://data.sfgov.org/resource/vw6y-z8j6.csv"


def download_sf311(cache: Path) -> Path:
    out = cache / "sf311_abandoned_2021_2024.csv"
    if out.exists() and out.stat().st_size > 1_000_000:
        return out
    cache.mkdir(parents=True, exist_ok=True)
    cols = ",".join([
        "service_request_id",
        "requested_datetime",
        "closed_date",
        "service_subtype",
        "service_details",
        "address",
        "supervisor_district",
        "police_district",
        "source",
        "lat",
        "long",
    ])
    where = (
        "agency_responsible='DPT Abandoned Vehicles Work Queue' "
        "AND requested_datetime >= '2021-01-01T00:00:00' "
        "AND requested_datetime < '2025-01-01T00:00:00'"
    )
    chunks = []
    offset = 0
    limit = 25_000
    while True:
        q = urllib.parse.urlencode({
            "$select": cols,
            "$where": where,
            "$order": "requested_datetime ASC, service_request_id ASC",
            "$limit": limit,
            "$offset": offset,
        })
        with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
            part = pd.read_csv(r)
        if len(part) == 0:
            break
        chunks.append(part)
        if len(part) < limit:
            break
        offset += limit
    full = pd.concat(chunks, ignore_index=True)
    full.to_csv(out, index=False)
    return out


def prepare_filings(csv_path: Path):
    df = pd.read_csv(csv_path)
    df["created"] = pd.to_datetime(df["requested_datetime"], errors="coerce")
    df["closed"] = pd.to_datetime(df["closed_date"], errors="coerce")
    df = df[df["created"].notna()].copy()
    # Drop impossible negative durations
    bad = df["closed"].notna() & (df["closed"] < df["created"])
    df = df[~bad].copy()

    # Deduplicate rows with identical (requested_datetime, normalized address)
    addr = df["address"].fillna("").astype(str).str.strip().str.lower()
    df["dedup_key"] = np.where(
        addr != "",
        df["requested_datetime"].astype(str) + "|" + addr,
        "single|" + df["service_request_id"].astype(str),
    )
    df = df.sort_values(["created", "service_request_id"], kind="mergesort")
    grouped = df.groupby("dedup_key", sort=False).agg(
        created=("created", "first"),
        closed=("closed", "min"),
        filing_rows=("service_request_id", "size"),
        service_subtype=("service_subtype", "first"),
        service_details=("service_details", "first"),
        supervisor_district=("supervisor_district", "first"),
        police_district=("police_district", "first"),
        source=("source", "first"),
        lat=("lat", "first"),
        lon=("long", "first"),
    ).reset_index(drop=True)
    grouped = grouped.sort_values("created", kind="mergesort").reset_index(drop=True)

    dur = (grouped["closed"] - grouped["created"]).dt.total_seconds() / 86_400.0
    y = np.where(grouped["closed"].notna(), np.clip(dur.to_numpy(dtype=np.float64), 0.0, CAP), CAP)
    # Any closed >= CAP is right-censored at CAP
    comp = grouped["closed"].to_numpy(dtype="datetime64[ns]")
    comp = np.where(y < CAP, comp, np.datetime64("NaT", "ns"))
    bought = grouped["created"].to_numpy(dtype="datetime64[ns]")

    dist_raw = pd.to_numeric(grouped["supervisor_district"], errors="coerce").fillna(0).astype(int)
    district = np.where((dist_raw >= 1) & (dist_raw <= 11), dist_raw, 0).astype(np.int64)
    dow = grouped["created"].dt.day_of_week.to_numpy(dtype=np.int64)

    def cat_codes(series: pd.Series) -> np.ndarray:
        return pd.Categorical(series.fillna("MISSING").astype(str)).codes.astype(np.float32)

    base_feats = np.column_stack([
        district.astype(np.float32),
        dow.astype(np.float32),
        grouped["created"].dt.hour.to_numpy(dtype=np.float32),
        grouped["created"].dt.month.to_numpy(dtype=np.float32),
        grouped["filing_rows"].to_numpy(dtype=np.float32),
        cat_codes(grouped["service_subtype"]),
        cat_codes(grouped["service_details"]),
        cat_codes(grouped["police_district"]),
        cat_codes(grouped["source"]),
        pd.to_numeric(grouped["lat"], errors="coerce").fillna(37.77).to_numpy(dtype=np.float32),
        pd.to_numeric(grouped["lon"], errors="coerce").fillna(-122.42).to_numpy(dtype=np.float32),
    ])

    # Precompute strictly causal daily backlog features (open filings as of midnight day d,
    # strictly ignoring completions >= d): global open count, district open count, global age mean,
    # district age mean.
    b_index = pd.DatetimeIndex(bought)
    b_ns = bought.view("i8")
    r_ns = comp.view("i8")
    day_ns = 86_400_000_000_000
    nat_i64 = np.datetime64("NaT", "ns").view("i8")
    backlog_feats = np.zeros((len(y), 4), dtype=np.float32)

    all_days = pd.date_range(b_index.min().floor("D"), b_index.max().floor("D") + DAY, freq="D")
    for d in all_days:
        s, e = b_index.searchsorted([d, d + DAY])
        if s == e:
            continue
        w0 = b_index.searchsorted(d - 30 * DAY)
        d_ns = int(d.value)
        bw = b_ns[w0:s]
        rw = r_ns[w0:s]
        dw = district[w0:s]
        # Strictly causal: open at midnight d iff started in [d-30, d) and NOT closed before d
        is_open = (rw == nat_i64) | (rw >= d_ns)
        if np.any(is_open):
            ages = (d_ns - bw[is_open]) / day_ns
            g_cnt = float(is_open.sum())
            g_age = float(ages.mean())
            d_cnts = np.bincount(dw[is_open], minlength=12).astype(np.float64)
            d_ages_sum = np.bincount(dw[is_open], weights=ages, minlength=12)
            d_age = np.where(d_cnts > 0, d_ages_sum / np.maximum(d_cnts, 1.0), g_age)
        else:
            g_cnt, g_age = 0.0, 0.0
            d_cnts = np.zeros(12)
            d_age = np.zeros(12)
        d_today = district[s:e]
        backlog_feats[s:e, 0] = g_cnt
        backlog_feats[s:e, 1] = g_age
        backlog_feats[s:e, 2] = d_cnts[d_today]
        backlog_feats[s:e, 3] = d_age[d_today]

    x_backlog = np.hstack([base_feats, backlog_feats])
    return base_feats, x_backlog, b_index, bought, comp, y, district, dow


def fit_tree(x: np.ndarray, y: np.ndarray, seed: int):
    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=30,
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


def replay_seed(base_feats, x_backlog, b_index, bought, comp, y, district, dow, seed: int):
    """Run all 6 arms strictly causally for one seed."""
    effective_stop = min(TEST_STOP, b_index.max().floor("D") + DAY)
    days_all = pd.date_range(WARMUP_START, effective_stop, inclusive="left")
    arm_losses: list[dict] = []
    cpu_times = {
        "frozen_tree": 0.0,
        "monthly_tree": 0.0,
        "monthly_tree_backlog": 0.0,
        "monthly_tree_backlog_plus_bias": 0.0,
        "frozen_tree_plus_universal": 0.0,
        "monthly_tree_backlog_plus_universal": 0.0,
    }

    # Pre-fit initial models strictly on mature filings (< WARMUP_START - 30D)
    end0 = b_index.searchsorted(WARMUP_START - 30 * DAY)
    t0 = process_time()
    m_frozen = fit_tree(base_feats[:end0], y[:end0], seed)
    cpu_times["frozen_tree"] += process_time() - t0

    # Frozen + UniversalAdapter
    t0 = process_time()
    u_frozen = UniversalAdapter(task="regression", clip_bounds=(0.0, CAP))
    p_frozen_m = np.clip(m_frozen.predict(base_feats[:end0], num_threads=1), 0.0, CAP)
    u_frozen.fit_pending(p_frozen_m, y[:end0], comp[:end0], cap=CAP)
    # Warm up pending exposure over the 30 days before WARMUP_START
    cache_frozen = np.full(len(y), np.nan)
    past_s = b_index.searchsorted(WARMUP_START - 61 * DAY)
    past_e = b_index.searchsorted(WARMUP_START)
    cache_frozen[past_s:past_e] = np.clip(m_frozen.predict(base_feats[past_s:past_e], num_threads=1), 0.0, CAP)
    for d in pd.date_range(WARMUP_START - 30 * DAY, WARMUP_START, inclusive="left"):
        a0, a1 = b_index.searchsorted([d - 31 * DAY, d])
        u_frozen.update_pending(d.to_datetime64(), bought[a0:a1], comp[a0:a1], cache_frozen[a0:a1], entity_id=district[a0:a1])
    cpu_times["frozen_tree_plus_universal"] += process_time() - t0

    # Monthly plain, Monthly backlog, Monthly backlog + bias, Monthly backlog + UniversalAdapter
    m_monthly = None
    m_backlog = None
    u_monthly = UniversalAdapter(task="regression", clip_bounds=(0.0, CAP))
    cache_monthly = np.full(len(y), np.nan)

    issued_frozen: dict[pd.Timestamp, tuple] = {}
    issued_monthly: dict[pd.Timestamp, tuple] = {}
    issued_backlog_bias: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray]] = {}
    recent_bias_errs: list[np.ndarray] = []

    for day in days_all:
        s, e = b_index.searchsorted([day, day + DAY])
        is_test = day >= TEST_START

        # 1. Settle matured filings from day - 30D (100% strictly mature!)
        mat_day = day - 30 * DAY
        if mat_day in issued_frozen:
            t0 = process_time()
            b_old, y_old, d_old, w_old, deltas_old = issued_frozen.pop(mat_day)
            u_frozen.update(b_old, y_old, entity_id=d_old, slot=w_old, channel_deltas=deltas_old)
            cpu_times["frozen_tree_plus_universal"] += process_time() - t0
        if mat_day in issued_monthly:
            t0 = process_time()
            b_old, y_old, d_old, w_old, deltas_old = issued_monthly.pop(mat_day)
            u_monthly.update(b_old, y_old, entity_id=d_old, slot=w_old, channel_deltas=deltas_old)
            cpu_times["monthly_tree_backlog_plus_universal"] += process_time() - t0
        if mat_day in issued_backlog_bias:
            b_old, y_old = issued_backlog_bias.pop(mat_day)
            recent_bias_errs.append(y_old - b_old)
            if len(recent_bias_errs) > 7:
                recent_bias_errs.pop(0)

        # 2. Monthly refits on day 1 (or first day)
        if day == WARMUP_START or day.day == 1:
            end_m = b_index.searchsorted(day - 30 * DAY)
            t0 = process_time()
            m_monthly = fit_tree(base_feats[:end_m], y[:end_m], seed)
            cpu_times["monthly_tree"] += process_time() - t0

            t0 = process_time()
            m_backlog = fit_tree(x_backlog[:end_m], y[:end_m], seed)
            dt_mb = process_time() - t0
            cpu_times["monthly_tree_backlog"] += dt_mb
            cpu_times["monthly_tree_backlog_plus_bias"] += dt_mb

            t0 = process_time()
            p_bm = np.clip(m_backlog.predict(x_backlog[:end_m], num_threads=1), 0.0, CAP)
            u_monthly.rebase_pending(p_bm, y[:end_m], comp[:end_m], cap=CAP)
            first = day - 30 * DAY
            p0 = b_index.searchsorted(first - 31 * DAY)
            if p0 < s:
                cache_monthly[p0:s] = np.clip(m_backlog.predict(x_backlog[p0:s], num_threads=1), 0.0, CAP)
            for d_rep in pd.date_range(first, day, inclusive="left"):
                a0, a1 = b_index.searchsorted([d_rep - 31 * DAY, d_rep])
                u_monthly.update_pending(d_rep.to_datetime64(), bought[a0:a1], comp[a0:a1], cache_monthly[a0:a1], entity_id=district[a0:a1])
            cpu_times["monthly_tree_backlog_plus_universal"] += process_time() - t0

        # 3. Daily midnight pending-exposure updates
        a0, a1 = b_index.searchsorted([day - 31 * DAY, day])
        t0 = process_time()
        u_frozen.update_pending(day.to_datetime64(), bought[a0:a1], comp[a0:a1], cache_frozen[a0:a1], entity_id=district[a0:a1])
        cpu_times["frozen_tree_plus_universal"] += process_time() - t0

        t0 = process_time()
        u_monthly.update_pending(day.to_datetime64(), bought[a0:a1], comp[a0:a1], cache_monthly[a0:a1], entity_id=district[a0:a1])
        cpu_times["monthly_tree_backlog_plus_universal"] += process_time() - t0

        if s == e:
            continue

        # 4. Predict for today's new filings
        t0 = process_time()
        p_f = np.clip(m_frozen.predict(base_feats[s:e], num_threads=1), 0.0, CAP)
        cpu_times["frozen_tree"] += process_time() - t0
        cache_frozen[s:e] = p_f

        t0 = process_time()
        p_m = np.clip(m_monthly.predict(base_feats[s:e], num_threads=1), 0.0, CAP)
        cpu_times["monthly_tree"] += process_time() - t0

        t0 = process_time()
        p_mb = np.clip(m_backlog.predict(x_backlog[s:e], num_threads=1), 0.0, CAP)
        dt_p = process_time() - t0
        cpu_times["monthly_tree_backlog"] += dt_p
        cpu_times["monthly_tree_backlog_plus_bias"] += dt_p
        cache_monthly[s:e] = p_mb

        bias7 = float(np.mean(np.concatenate(recent_bias_errs))) if recent_bias_errs else 0.0
        p_mbb = np.clip(p_mb + bias7, 0.0, CAP)
        issued_backlog_bias[day] = (p_mb, y[s:e])

        t0 = process_time()
        p_fu, diag_fu = u_frozen.predict_with_diagnostics(p_f, entity_id=district[s:e], slot=dow[s:e])
        cpu_times["frozen_tree_plus_universal"] += process_time() - t0
        issued_frozen[day] = (p_f, y[s:e], district[s:e], dow[s:e], diag_fu["channel_deltas"])

        t0 = process_time()
        p_mu, diag_mu = u_monthly.predict_with_diagnostics(p_mb, entity_id=district[s:e], slot=dow[s:e])
        cpu_times["monthly_tree_backlog_plus_universal"] += process_time() - t0
        issued_monthly[day] = (p_mb, y[s:e], district[s:e], dow[s:e], diag_mu["channel_deltas"])

        if is_test:
            y_d = y[s:e]
            for arm_name, pred_v in (
                ("frozen_tree", p_f),
                ("monthly_tree", p_m),
                ("monthly_tree_backlog", p_mb),
                ("monthly_tree_backlog_plus_bias", p_mbb),
                ("frozen_tree_plus_universal", p_fu),
                ("monthly_tree_backlog_plus_universal", p_mu),
            ):
                err = pred_v - y_d
                arm_losses.append({
                    "seed": seed,
                    "date": day.date().isoformat(),
                    "arm": arm_name,
                    "n": int(len(err)),
                    "sse": float(err @ err),
                    "sae": float(np.abs(err).sum()),
                    "bias": float(err.sum()),
                })

    cpu_times["frozen_tree_plus_universal"] += cpu_times["frozen_tree"]
    cpu_times["monthly_tree_backlog_plus_universal"] += cpu_times["monthly_tree_backlog"]
    return arm_losses, cpu_times, u_frozen.channel_weights(), u_monthly.channel_weights()


def run_study(cache: Path, out_dir: Path) -> dict:
    csv_path = download_sf311(cache)
    base_feats, x_backlog, b_index, bought, comp, y, district, dow = prepare_filings(csv_path)

    all_rows = []
    all_cpu = []
    weights_frozen = {}
    weights_monthly = {}
    for seed in SEEDS:
        rows, cpu, wf, wm = replay_seed(base_feats, x_backlog, b_index, bought, comp, y, district, dow, seed)
        all_rows.extend(rows)
        all_cpu.append(cpu)
        if seed == 42:
            weights_frozen, weights_monthly = wf, wm

    losses = pd.DataFrame(all_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    losses.to_csv(out_dir / "study2-sf311-losses.csv.gz", index=False)

    # Pool daily losses across seeds (exact same circular 30-day block bootstrap convention)
    pooled = losses.groupby(["arm", "date"], as_index=False).agg(n=("n", "sum"), sse=("sse", "sum"), sae=("sae", "sum"), bias=("bias", "sum"))
    agg = pooled.groupby("arm").agg(n=("n", "sum"), sse=("sse", "sum"), sae=("sae", "sum"), bias=("bias", "sum"))
    rmse = {a: float(np.sqrt(r.sse / r.n)) for a, r in agg.iterrows()}
    mae = {a: float(r.sae / r.n) for a, r in agg.iterrows()}
    bias = {a: float(r.bias / r.n) for a, r in agg.iterrows()}

    def contrast_rmse(cand: str, ref: str) -> dict:
        c = pooled[pooled.arm == cand].sort_values("date").sse.to_numpy()
        r = pooled[pooled.arm == ref].sort_values("date").sse.to_numpy()
        gain = 100.0 * (1.0 - np.sqrt(c.sum() / r.sum()))
        lo, hi = paired_interval(r, c, block=30, draws=10_000, squared=True)
        return {"rmse_gain_pct": float(gain), "ci95_pct": [float(lo), float(hi)]}

    contrasts = {
        "monthly_backlog_plus_u_vs_monthly_backlog": contrast_rmse("monthly_tree_backlog_plus_universal", "monthly_tree_backlog"),
        "monthly_backlog_plus_u_vs_monthly_plain": contrast_rmse("monthly_tree_backlog_plus_universal", "monthly_tree"),
        "monthly_backlog_plus_u_vs_monthly_backlog_bias": contrast_rmse("monthly_tree_backlog_plus_universal", "monthly_tree_backlog_plus_bias"),
        "frozen_plus_u_vs_frozen": contrast_rmse("frozen_tree_plus_universal", "frozen_tree"),
        "frozen_plus_u_vs_monthly_plain": contrast_rmse("frozen_tree_plus_universal", "monthly_tree"),
        "frozen_plus_u_vs_monthly_backlog": contrast_rmse("frozen_tree_plus_universal", "monthly_tree_backlog"),
    }
    mean_cpu = {k: float(np.mean([c[k] for c in all_cpu])) for k in all_cpu[0]}
    c_main = contrasts["monthly_backlog_plus_u_vs_monthly_backlog"]
    c_bias = contrasts["monthly_backlog_plus_u_vs_monthly_backlog_bias"]

    verdict = {
        "addon_win": bool(c_main["ci95_pct"][0] > 0.0 and c_bias["rmse_gain_pct"] > 0.0),
        "zero_harm_ok": bool(c_main["rmse_gain_pct"] >= -0.5),
        "cpu_ratio_frozen_plus_u_vs_monthly_backlog": float(mean_cpu["frozen_tree_plus_universal"] / mean_cpu["monthly_tree_backlog"]),
    }

    result = {
        "study": "sf311_abandoned_vehicles_2022_2024",
        "total_filings": int(len(y)),
        "test_filings_per_seed": int(agg.loc["monthly_tree_backlog", "n"] // len(SEEDS)),
        "rmse_days": rmse,
        "mae_days": mae,
        "bias_days": bias,
        "contrasts_rmse": contrasts,
        "mean_cpu_seconds_per_seed": mean_cpu,
        "learned_weights_seed42": {
            "frozen_tree_plus_universal": weights_frozen,
            "monthly_tree_backlog_plus_universal": weights_monthly,
        },
        "verdict": verdict,
    }
    (out_dir / "study2-sf311-results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    cache_dir = Path.home() / ".cache" / "rma-universal"
    out_dir = HERE / "results"
    with threadpool_limits(limits=1):
        res = run_study(cache_dir, out_dir)
    print(json.dumps({
        "verdict": res["verdict"],
        "rmse_days": res["rmse_days"],
        "contrasts_rmse": res["contrasts_rmse"],
        "mean_cpu_seconds_per_seed": res["mean_cpu_seconds_per_seed"],
        "learned_weights_seed42": res["learned_weights_seed42"],
    }, indent=2))
