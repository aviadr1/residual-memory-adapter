"""Unseen Study 6: Frozen UniversalAdapter v2 on Austin 311 Public Works (2021-2024).

Unseen Texas city & Public Works department. Uses frozen UniversalAdapter v2
(commit 70d940c) with zero tuning, 100% CPU-only.
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
import study2_sf311 as s2  # noqa: E402
from replay import paired_interval  # noqa: E402

API = "https://data.austintexas.gov/resource/xwdj-i9he.csv"
CAP = 30.0
DAY = pd.Timedelta(days=1)


def download_austin311(cache: Path) -> Path:
    out = cache / "austin311_public_works_2021_2024.csv"
    if out.exists() and out.stat().st_size > 1_000_000:
        return out
    cache.mkdir(parents=True, exist_ok=True)
    cols = ",".join([
        "sr_number",
        "sr_created_date",
        "sr_closed_date",
        "sr_type_desc",
        "sr_method_received_desc",
        "sr_location",
        "sr_location_council_district",
        "sr_location_zip_code",
        "sr_location_lat",
        "sr_location_long",
    ])
    where = (
        "sr_department_desc='Public Works' "
        "AND sr_created_date >= '2021-01-01T00:00:00' "
        "AND sr_created_date < '2025-01-01T00:00:00'"
    )
    chunks = []
    offset = 0
    limit = 25_000
    while True:
        q = urllib.parse.urlencode({
            "$select": cols,
            "$where": where,
            "$order": "sr_created_date ASC, sr_number ASC",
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


def prepare_austin_filings(csv_path: Path):
    df = pd.read_csv(csv_path)
    df["created"] = pd.to_datetime(df["sr_created_date"], errors="coerce")
    df["closed"] = pd.to_datetime(df["sr_closed_date"], errors="coerce")
    df = df[df["created"].notna()].copy()
    bad = df["closed"].notna() & (df["closed"] < df["created"])
    df = df[~bad].copy()

    addr = df["sr_location"].fillna("").astype(str).str.strip().str.lower()
    df["dedup_key"] = np.where(
        addr != "",
        df["sr_created_date"].astype(str) + "|" + addr,
        "single|" + df["sr_number"].astype(str),
    )
    df = df.sort_values(["created", "sr_number"], kind="mergesort")
    grouped = df.groupby("dedup_key", sort=False).agg(
        created=("created", "first"),
        closed=("closed", "min"),
        filing_rows=("sr_number", "size"),
        sr_type_desc=("sr_type_desc", "first"),
        sr_method_received_desc=("sr_method_received_desc", "first"),
        council_district=("sr_location_council_district", "first"),
        zip_code=("sr_location_zip_code", "first"),
        lat=("sr_location_lat", "first"),
        lon=("sr_location_long", "first"),
    ).reset_index(drop=True)
    grouped = grouped.sort_values("created", kind="mergesort").reset_index(drop=True)

    dur = (grouped["closed"] - grouped["created"]).dt.total_seconds() / 86_400.0
    y = np.where(grouped["closed"].notna(), np.clip(dur.to_numpy(dtype=np.float64), 0.0, CAP), CAP)
    comp = grouped["closed"].to_numpy(dtype="datetime64[ns]")
    comp = np.where(y < CAP, comp, np.datetime64("NaT", "ns"))
    bought = grouped["created"].to_numpy(dtype="datetime64[ns]")

    dist_raw = pd.to_numeric(grouped["council_district"], errors="coerce").fillna(0).astype(int)
    district = np.where((dist_raw >= 1) & (dist_raw <= 10), dist_raw, 0).astype(np.int64)
    dow = grouped["created"].dt.day_of_week.to_numpy(dtype=np.int64)

    def cat_codes(series: pd.Series) -> np.ndarray:
        return pd.Categorical(series.fillna("MISSING").astype(str)).codes.astype(np.float32)

    base_feats = np.column_stack([
        district.astype(np.float32),
        dow.astype(np.float32),
        grouped["created"].dt.hour.to_numpy(dtype=np.float32),
        grouped["created"].dt.month.to_numpy(dtype=np.float32),
        grouped["filing_rows"].to_numpy(dtype=np.float32),
        cat_codes(grouped["sr_type_desc"]),
        cat_codes(grouped["sr_method_received_desc"]),
        cat_codes(grouped["zip_code"]),
        pd.to_numeric(grouped["lat"], errors="coerce").fillna(30.27).to_numpy(dtype=np.float32),
        pd.to_numeric(grouped["lon"], errors="coerce").fillna(-97.74).to_numpy(dtype=np.float32),
    ])

    # Strictly causal daily backlog features (open filings as of midnight day d)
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
        bw, rw, dw = b_ns[w0:s], r_ns[w0:s], district[w0:s]
        is_open = (rw == nat_i64) | (rw >= d_ns)
        if np.any(is_open):
            ages = (d_ns - bw[is_open]) / day_ns
            g_cnt = float(is_open.sum())
            g_age = float(ages.mean())
            d_cnts = np.bincount(dw[is_open], minlength=11).astype(np.float64)
            d_ages_sum = np.bincount(dw[is_open], weights=ages, minlength=11)
            d_age = np.where(d_cnts > 0, d_ages_sum / np.maximum(d_cnts, 1.0), g_age)
        else:
            g_cnt, g_age = 0.0, 0.0
            d_cnts, d_age = np.zeros(11), np.zeros(11)
        d_today = district[s:e]
        backlog_feats[s:e, 0] = g_cnt
        backlog_feats[s:e, 1] = g_age
        backlog_feats[s:e, 2] = d_cnts[d_today]
        backlog_feats[s:e, 3] = d_age[d_today]

    return base_feats, np.hstack([base_feats, backlog_feats]), b_index, bought, comp, y, district, dow


def run_study(cache: Path, out_dir: Path) -> dict:
    csv_path = download_austin311(cache)
    data = prepare_austin_filings(csv_path)
    base_feats, x_backlog, b_index, bought, comp, y, district, dow = data

    all_rows, all_cpu = [], []
    wf, wm = {}, {}
    for seed in s2.SEEDS:
        rows, cpu, w_f, w_m = s2.replay_seed(base_feats, x_backlog, b_index, bought, comp, y, district, dow, seed)
        all_rows.extend(rows)
        all_cpu.append(cpu)
        if seed == 42:
            wf, wm = w_f, w_m

    losses = pd.DataFrame(all_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    losses.to_csv(out_dir / "study6-austin311-losses.csv.gz", index=False)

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
        "monthly_backlog_plus_v2_vs_monthly_backlog": contrast_rmse("monthly_tree_backlog_plus_universal", "monthly_tree_backlog"),
        "monthly_backlog_plus_v2_vs_monthly_plain": contrast_rmse("monthly_tree_backlog_plus_universal", "monthly_tree"),
        "monthly_backlog_plus_v2_vs_monthly_backlog_bias": contrast_rmse("monthly_tree_backlog_plus_universal", "monthly_tree_backlog_plus_bias"),
        "frozen_plus_v2_vs_frozen": contrast_rmse("frozen_tree_plus_universal", "frozen_tree"),
        "frozen_plus_v2_vs_monthly_backlog": contrast_rmse("frozen_tree_plus_universal", "monthly_tree_backlog"),
    }
    mean_cpu = {k: float(np.mean([c[k] for c in all_cpu])) for k in all_cpu[0]}
    c_main = contrasts["monthly_backlog_plus_v2_vs_monthly_backlog"]
    c_bias = contrasts["monthly_backlog_plus_v2_vs_monthly_backlog_bias"]

    verdict = {
        "addon_win": bool(c_main["ci95_pct"][0] > 0.0 and c_bias["rmse_gain_pct"] > 0.0),
        "zero_harm_ok": bool(c_main["rmse_gain_pct"] >= -0.5),
        "cpu_ratio_frozen_plus_v2_vs_monthly_backlog": float(mean_cpu["frozen_tree_plus_universal"] / mean_cpu["monthly_tree_backlog"]),
    }

    result = {
        "study": "austin311_public_works_2022_2024",
        "total_filings": int(len(y)),
        "test_filings_per_seed": int(agg.loc["monthly_tree_backlog", "n"] // len(s2.SEEDS)),
        "rmse_days": rmse,
        "mae_days": mae,
        "bias_days": bias,
        "contrasts_rmse": contrasts,
        "mean_cpu_seconds_per_seed": mean_cpu,
        "learned_weights_seed42": {
            "frozen_tree_plus_universal_v2": wf,
            "monthly_tree_backlog_plus_universal_v2": wm,
        },
        "verdict": verdict,
    }
    (out_dir / "study6-austin311-results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        res = run_study(Path.home() / ".cache" / "rma-universal", HERE / "results")
    print(json.dumps(res, indent=2))
