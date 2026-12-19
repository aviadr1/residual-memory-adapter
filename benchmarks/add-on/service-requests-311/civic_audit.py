"""Independent audit of the 311 civic replication and Olist strong-base control.

Recomputes filings, features, waiting counts, a 3-month nyc_dep replay, all metrics,
bootstrap intervals, and the verdict without importing the audited modules at top level.

Run: `python civic_audit.py [--cache DIR] [--out PATH]`
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from residual_memory_adapter import PendingOrderAdapter

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
PO = STUDIES / "delivery-pending-orders"
DEFAULT_CACHE = Path.home() / ".cache/rma-forecast/civic"
DEFAULT_OUT = HERE / "results" / "civic-audit.json"

STREAMS = ("nyc_hpd", "nyc_dep", "chicago_sanitation")
FIRST = pd.Timestamp("2021-01-01")
STOP = pd.Timestamp("2026-01-01")
DAY = pd.Timedelta(days=1)
DAY_NS = 86_400 * 10**9
CAP_NS = 30 * DAY_NS
NYC_BOROUGH = {
    "BRONX": 0,
    "BROOKLYN": 1,
    "MANHATTAN": 2,
    "QUEENS": 3,
    "STATEN ISLAND": 4,
}


def _ensure_paths() -> None:
    for p in (HERE, PO, STUDIES / "common", STUDIES / "delivery-olist"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _clean_text(val: str) -> str:
    if not isinstance(val, str):
        return ""
    return val.strip().upper()


def _clean_addr(val: str) -> str:
    return re.sub(r"\s+", " ", _clean_text(val))


def _load_nyc_dep_raw(cache: Path) -> pd.DataFrame:
    folder = Path(cache) / "nyc_dep"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    parts = []
    for month in sorted(manifest["months"]):
        with gzip.open(folder / f"{month}.csv.gz", "rb") as fh:
            raw = fh.read()
        if hashlib.sha256(raw).hexdigest() != manifest["months"][month]["sha256"]:
            raise ValueError(f"nyc_dep {month} hash mismatch")
        parts.append(pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False))
    return pd.concat(parts, ignore_index=True)


def _regroup_nyc_dep(raw: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Independent regrouping and feature encoding for nyc_dep from raw strings."""
    created_ts = pd.to_datetime(raw["created_date"], format="mixed", errors="coerce", utc=True).dt.tz_localize(None)
    keep = created_ts.notna() & (created_ts >= FIRST) & (created_ts < STOP)
    sub = raw.loc[keep].reset_index(drop=True)
    created_s = created_ts.loc[keep].dt.floor("s").reset_index(drop=True)
    closed_ts = pd.to_datetime(sub["closed_date"], format="mixed", errors="coerce", utc=True).dt.tz_localize(None)
    valid_closed = closed_ts.where(closed_ts >= created_s)

    ukey = sub["unique_key"].map(int).to_numpy(dtype=np.int64)
    c_ns = created_s.to_numpy(dtype="datetime64[ns]").view("int64")
    cl_ns = valid_closed.to_numpy(dtype="datetime64[ns]").view("int64")
    nat_i64 = np.datetime64("NaT", "ns").view("int64")

    order = np.lexsort((ukey, c_ns))
    addr = sub["incident_address"].astype(str).str.strip().str.upper().str.replace(r"\s+", " ", regex=True).to_numpy()
    zips = sub["incident_zip"].astype(str).str.strip().str.upper().str.replace(r"\s+", " ", regex=True).to_numpy()

    groups: dict[tuple, list[int]] = {}
    lead_indices: list[int] = []
    lead_nrows: list[int] = []
    lead_receipt: list[int] = []

    # First pass: collect multi-row address groups in sorted (created, unique_key) order
    group_pos: dict[tuple, int] = {}
    for pos in order:
        a = addr[pos]
        if a != "":
            gkey = (int(c_ns[pos]), a, zips[pos])
            if gkey in group_pos:
                groups[gkey].append(int(pos))
            else:
                group_pos[gkey] = len(lead_indices)
                groups[gkey] = [int(pos)]
                lead_indices.append(int(pos))
                lead_nrows.append(1)
                lead_receipt.append(0)
        else:
            lead_indices.append(int(pos))
            lead_nrows.append(1)
            cl = int(cl_ns[pos])
            dl = int(c_ns[pos]) + CAP_NS
            lead_receipt.append(cl if (cl != nat_i64 and cl < dl) else dl)

    for gkey, members in groups.items():
        idx = group_pos[gkey]
        lead_nrows[idx] = len(members)
        dl = int(c_ns[members[0]]) + CAP_NS
        any_open = False
        latest = -1
        for m in members:
            cl = int(cl_ns[m])
            if cl == nat_i64:
                any_open = True
                break
            if cl > latest:
                latest = cl
        lead_receipt[idx] = latest if ((not any_open) and latest < dl) else dl

    lead_arr = np.asarray(lead_indices, dtype=np.int64)
    leads = sub.iloc[lead_arr].reset_index(drop=True)
    bought_ns = c_ns[lead_arr]
    rec_ns = np.asarray(lead_receipt, dtype=np.int64)
    n_rows_arr = np.asarray(lead_nrows, dtype=np.int64)
    y = (rec_ns - bought_ns) / float(DAY_NS)

    borough_clean = leads["borough"].astype(str).str.strip().str.upper()
    regions = borough_clean.map(NYC_BOROUGH).fillna(5).to_numpy(dtype=np.int64)

    # Independent first-seen text encoding & numeric parsing for 13 NYC features
    n = len(leads)
    x = np.empty((n, 13), dtype=np.float64)
    text_cols = {
        0: "complaint_type",
        1: "descriptor",
        3: "location_type",
        5: "borough",
        6: "community_board",
        7: "open_data_channel_type",
    }
    for col_i, col_name in text_cols.items():
        seen: dict[str, float] = {}
        out = np.empty(n, dtype=np.float64)
        for i, raw_val in enumerate(leads[col_name].astype(str)):
            s = raw_val.strip().upper()
            if not s:
                out[i] = -1.0
            else:
                code = seen.get(s)
                if code is None:
                    code = float(len(seen))
                    seen[s] = code
                out[i] = code
        x[:, col_i] = out

    x[:, 2] = n_rows_arr.astype(np.float64)
    for col_i, col_name in ((4, "incident_zip"), (8, "latitude"), (9, "longitude")):
        vals = pd.to_numeric(leads[col_name], errors="coerce").to_numpy(dtype=np.float64)
        x[:, col_i] = np.where(np.isfinite(vals), vals, -1.0)

    b_idx = pd.DatetimeIndex(bought_ns.view("datetime64[ns]"))
    x[:, 10] = b_idx.hour
    x[:, 11] = b_idx.dayofweek
    x[:, 12] = b_idx.month

    filings = pd.DataFrame({
        "created": b_idx,
        "receipt": pd.DatetimeIndex(rec_ns.view("datetime64[ns]")),
        "y": y,
        "n_rows": n_rows_arr,
        "region": regions,
    })
    return filings, x, regions


def _check_filings_and_features(cache: Path) -> tuple[dict, dict, tuple]:
    _ensure_paths()
    import civic

    raw = _load_nyc_dep_raw(cache)
    filings, x_audit, reg_audit = _regroup_nyc_dep(raw)
    loaded = civic.load("nyc_dep", cache)
    x_load, b_load, r_load, y_load, _ = loaded.data

    n_agree = len(filings) == len(y_load)
    y_sum_audit = float(filings["y"].sum())
    y_sum_load = float(y_load.sum())
    sum_agree = bool(np.isclose(y_sum_audit, y_sum_load, rtol=1e-9, atol=1e-9))
    filings_check = {
        "agree": bool(n_agree and sum_agree),
        "n_filings_audit": int(len(filings)),
        "n_filings_loaded": int(len(y_load)),
        "sum_y_audit": y_sum_audit,
        "sum_y_loaded": y_sum_load,
        "abs_diff_sum_y": abs(y_sum_audit - y_sum_load),
    }

    x_exact = bool(x_audit.shape == x_load.shape and np.array_equal(x_audit, x_load))
    reg_exact = bool(np.array_equal(reg_audit, loaded.regions))
    max_feat_diff = float(np.max(np.abs(x_audit - x_load))) if x_audit.shape == x_load.shape else math.inf
    features_check = {
        "agree": bool(x_exact and reg_exact),
        "shape_audit": list(x_audit.shape),
        "shape_loaded": list(x_load.shape),
        "max_abs_diff": max_feat_diff,
        "regions_exact": reg_exact,
    }
    dep_bundle = (x_audit, pd.DatetimeIndex(filings["created"]), pd.DatetimeIndex(filings["receipt"]),
                  filings["y"].to_numpy(dtype=np.float64), reg_audit, 6)
    return filings_check, features_check, dep_bundle


def _check_waiting_counts(cache: Path) -> dict:
    _ensure_paths()
    import backlog
    import civic

    rng = np.random.default_rng(2026)
    per_stream = {}
    all_ok = True
    for name in STREAMS:
        s = civic.load(name, cache)
        _, bought, receipt, _, _ = s.data
        regions = s.regions
        got = backlog.waiting_counts(bought, receipt, regions, s.n_regions)
        b_ns = bought.as_unit("ns").asi8
        r_ns = receipt.as_unit("ns").asi8
        closed_before_cap = r_ns < (b_ns + CAP_NS)
        n = len(b_ns)
        sample_idx = rng.choice(n, size=min(300, n), replace=False)
        brute = np.empty((len(sample_idx), 6), dtype=np.float64)
        for k, idx in enumerate(sample_idx):
            d = int(b_ns[idx]) - (int(b_ns[idx]) % DAY_NS)
            w = d - 7 * DAY_NS
            reg = regions[idx]
            m_open = (b_ns < d) & (r_ns >= d)
            m_closed = (r_ns >= w) & (r_ns < d) & closed_before_cap
            m_filed = (b_ns >= w) & (b_ns < d)
            m_reg = regions == reg
            brute[k, 0] = m_open.sum()
            brute[k, 1] = m_closed.sum()
            brute[k, 2] = m_filed.sum()
            brute[k, 3] = (m_open & m_reg).sum()
            brute[k, 4] = (m_closed & m_reg).sum()
            brute[k, 5] = (m_filed & m_reg).sum()
        diff = float(np.max(np.abs(got[sample_idx] - brute)))
        ok = bool(np.array_equal(got[sample_idx], brute))
        per_stream[name] = {"agree": ok, "sampled_rows": int(len(sample_idx)), "max_abs_diff": diff}
        all_ok = all_ok and ok
    return {"agree": all_ok, "streams": per_stream}


def _fit_lgb(x: np.ndarray, y: np.ndarray, seed: int) -> lgb.Booster:
    params = {
        "objective": "regression",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "seed": seed,
        "num_threads": 1,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    return lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=100)


def _check_replay(dep_bundle: tuple, civic_losses: pd.DataFrame) -> dict:
    """Plain day-by-day loop for nyc_dep, seed 42, 2022-01-01..2022-03-31, arm1_plain & arm4_regional."""
    x, bought, receipt, y, regions, n_regions = dep_bundle
    x32 = x.astype(np.float32)
    b_np = bought.to_numpy(dtype="datetime64[ns]")
    r_np = receipt.to_numpy(dtype="datetime64[ns]")
    start = pd.Timestamp("2022-01-01")
    stop = pd.Timestamp("2022-04-01")
    seed = 42

    per_arm = {}
    all_ok = True
    for arm_name, calibrated in (("arm1_plain", False), ("arm4_regional", True)):
        cache = np.full(len(y), np.nan) if calibrated else None
        model = None
        adapter = None
        rows_out = []
        for day in pd.date_range(start, stop, inclusive="left"):
            s_i = int(bought.searchsorted(day))
            e_i = int(bought.searchsorted(day + DAY))
            if day == start or day.day == 1:
                train_end = int(bought.searchsorted(day - 30 * DAY))
                model = _fit_lgb(x[:train_end], y[:train_end], seed)
                if calibrated:
                    train_pred = np.clip(model.predict(x32[:train_end], num_threads=1), 0.0, 30.0)
                    adapter = PendingOrderAdapter(
                        train_pred,
                        y[:train_end],
                        r_np[:train_end],
                        n_regions=n_regions,
                        half_life=7.0,
                        prior_global=50.0,
                        prior_region=60.0,
                    )
                    first_w = day - 30 * DAY
                    past_s = int(bought.searchsorted(first_w - 31 * DAY))
                    cache[past_s:s_i] = np.clip(model.predict(x32[past_s:s_i], num_threads=1), 0.0, 30.0)
                    for d in pd.date_range(first_w, day, inclusive="left"):
                        a_s = int(bought.searchsorted(d - 31 * DAY))
                        a_e = int(bought.searchsorted(d))
                        adapter.update_day(d, b_np[a_s:a_e], r_np[a_s:a_e], cache[a_s:a_e], regions=regions[a_s:a_e])
            if calibrated:
                a_s = int(bought.searchsorted(day - 31 * DAY))
                a_e = int(bought.searchsorted(day))
                adapter.update_day(day, b_np[a_s:a_e], r_np[a_s:a_e], cache[a_s:a_e], regions=regions[a_s:a_e])
            if s_i == e_i:
                continue
            base = np.clip(model.predict(x32[s_i:e_i], num_threads=1), 0.0, 30.0)
            if calibrated:
                cache[s_i:e_i] = base
                pred = adapter.predict(base, regions=regions[s_i:e_i])
            else:
                pred = base
            err = pred - y[s_i:e_i]
            rows_out.append({
                "date": str(day.date()),
                "n": int(e_i - s_i),
                "sse": float(err @ err),
                "sae": float(np.abs(err).sum()),
                "bias": float(err.sum()),
            })
        audit_df = pd.DataFrame(rows_out).set_index("date").sort_index()
        saved_df = (
            civic_losses[
                (civic_losses["stream"] == "nyc_dep")
                & (civic_losses["seed"] == seed)
                & (civic_losses["arm"] == arm_name)
                & (civic_losses["date"] >= "2022-01-01")
                & (civic_losses["date"] < "2022-04-01")
            ]
            .set_index("date")
            .sort_index()[["n", "sse", "sae", "bias"]]
        )
        same_idx = audit_df.index.equals(saved_df.index)
        if same_idx:
            a_val = audit_df.to_numpy(dtype=np.float64)
            b_val = saved_df.to_numpy(dtype=np.float64)
            ok = bool(np.allclose(a_val, b_val, rtol=1e-9, atol=1e-9))
            max_rel = float(np.max(np.abs(a_val - b_val) / np.maximum(1.0, np.abs(b_val))))
            max_abs = float(np.max(np.abs(a_val - b_val)))
        else:
            ok, max_rel, max_abs = False, math.inf, math.inf
        per_arm[arm_name] = {
            "agree": ok,
            "days": int(len(audit_df)),
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
        }
        all_ok = all_ok and ok
    return {"agree": all_ok, "arms": per_arm}


def _bootstrap_ci(ctrl: np.ndarray, cand: np.ndarray, *, squared: bool) -> list[float]:
    n = len(ctrl)
    n_blocks = math.ceil(n / 30)
    starts = np.random.default_rng(42).integers(n, size=(10_000, n_blocks))
    idx = (starts[:, :, None] + np.arange(30)).reshape(10_000, -1)[:, :n] % n
    ratio = cand[idx].sum(axis=1) / ctrl[idx].sum(axis=1)
    gain = 100.0 * (1.0 - (np.sqrt(ratio) if squared else ratio))
    return np.quantile(gain, [0.025, 0.975]).tolist()


def _audit_block(df: pd.DataFrame, saved: dict, *, with_ci: bool) -> tuple[bool, float, bool, float]:
    """Compare all metrics, gains, and intervals in one summary block against df."""
    max_metric_diff = 0.0
    metric_ok = True
    max_ci_diff = 0.0
    ci_ok = True

    totals = df.groupby("arm")[["n", "sse", "sae", "bias"]].sum()
    for arm, m in saved["metrics"].items():
        row = totals.loc[arm]
        rmse = math.sqrt(row["sse"] / row["n"])
        mae = row["sae"] / row["n"]
        bias = row["bias"] / row["n"]
        for got, exp in ((rmse, m["rmse"]), (mae, m["mae"]), (bias, m["bias"])):
            diff = abs(got - exp)
            max_metric_diff = max(max_metric_diff, diff)
            if not np.isclose(got, exp, rtol=1e-9, atol=1e-9):
                metric_ok = False

    daily_sse = df.groupby(["date", "arm"])["sse"].sum().unstack().sort_index()
    daily_sae = df.groupby(["date", "arm"])["sae"].sum().unstack().sort_index()
    monthly_sse = daily_sse.groupby(daily_sse.index.str[:7]).sum()

    for key, c in saved["contrasts"].items():
        cand, ctrl = key.split("_vs_")
        cand_rmse = math.sqrt(totals.loc[cand, "sse"] / totals.loc[cand, "n"])
        ctrl_rmse = math.sqrt(totals.loc[ctrl, "sse"] / totals.loc[ctrl, "n"])
        cand_mae = totals.loc[cand, "sae"] / totals.loc[cand, "n"]
        ctrl_mae = totals.loc[ctrl, "sae"] / totals.loc[ctrl, "n"]
        rg = 100.0 * (1.0 - cand_rmse / ctrl_rmse)
        mg = 100.0 * (1.0 - cand_mae / ctrl_mae)
        m_won = int((monthly_sse[cand] < monthly_sse[ctrl]).sum())
        m_tot = int(len(monthly_sse))
        for got, exp in ((rg, c["rmse_gain_pct"]), (mg, c["mae_gain_pct"])):
            diff = abs(got - exp)
            max_metric_diff = max(max_metric_diff, diff)
            if not np.isclose(got, exp, rtol=1e-9, atol=1e-9):
                metric_ok = False
        if m_won != c["months_lower_rmse"] or m_tot != c["months"]:
            metric_ok = False
        if with_ci:
            rci = _bootstrap_ci(daily_sse[ctrl].to_numpy(), daily_sse[cand].to_numpy(), squared=True)
            mci = _bootstrap_ci(daily_sae[ctrl].to_numpy(), daily_sae[cand].to_numpy(), squared=False)
            for got, exp in ((*zip(rci, c["rmse_ci95_pct"]), *zip(mci, c["mae_ci95_pct"]))):
                diff = abs(got - exp)
                max_ci_diff = max(max_ci_diff, diff)
                if not np.isclose(got, exp, rtol=1e-9, atol=1e-9):
                    ci_ok = False
    return metric_ok, max_metric_diff, ci_ok, max_ci_diff


def _recompute_verdict(streams: dict) -> dict:
    g = {s: float(streams[s]["contrasts"]["arm4_regional_vs_arm1_plain"]["rmse_gain_pct"]) for s in STREAMS}
    mean_gain = sum(g.values()) / 3.0
    kill = (sum(v <= 0 for v in g.values()) >= 2) or (mean_gain <= 0)
    pass1 = {
        s: bool(
            streams[s]["contrasts"]["arm4_regional_vs_arm1_plain"]["rmse_ci95_pct"][0] > 0
            and streams[s]["metrics"]["arm4_regional"]["rmse"] < streams[s]["metrics"]["arm2_bias"]["rmse"]
        )
        for s in STREAMS
    }
    level_one = bool((not kill) and pass1["chicago_sanitation"] and sum(pass1.values()) >= 2 and mean_gain >= 2)
    pass2 = {
        s: bool(streams[s]["contrasts"]["arm6_strong_regional_vs_arm5_strong"]["rmse_ci95_pct"][0] > 0)
        for s in STREAMS
    }
    level_two = bool(pass2["chicago_sanitation"] and sum(pass2.values()) >= 2)
    features_match = bool(
        sum(streams[s]["metrics"]["arm5_strong"]["rmse"] <= streams[s]["metrics"]["arm4_regional"]["rmse"]
            for s in STREAMS) >= 2
    )
    new_york_only = bool((not kill) and pass1["nyc_hpd"] and pass1["nyc_dep"] and not pass1["chicago_sanitation"])

    if kill:
        outcome, sent = "kill", "The effect did not travel beyond Olist."
    elif level_one and level_two:
        outcome, sent = "confirmed_add_on", "Confirmed as an add-on to a strong model."
    elif level_one and features_match:
        outcome, sent = "waiting_counts_as_features", "Add the counts to the model; the add-on is not needed."
    elif level_one:
        outcome = "add_on_to_plain_only"
        sent = "The correction helps the plain monthly model but is not confirmed on top of the count features."
    elif new_york_only:
        outcome, sent = "new_york_only", "New York only."
    else:
        outcome, sent = "weaker_than_olist", f"Weaker than Olist's 4.91%: mean gain {mean_gain:.2f}%."

    same_day_streams = [
        s for s in STREAMS
        if g[s] > 0 and streams[s]["contrasts"]["arm4_regional_lag1_vs_arm1_plain_lag1"]["rmse_gain_pct"] <= 0
    ]
    same_day_only = bool(same_day_streams)
    cpu_win_streams = [
        s for s in STREAMS
        if streams[s]["cpu_ratio_frozen_regional_vs_plain"] < 1
        and streams[s]["metrics"]["arm0_frozen_regional"]["rmse"] <= streams[s]["metrics"]["arm1_plain"]["rmse"]
    ]
    sentences = [sent]
    if same_day_only:
        sentences.append("Holds only if closures are reported the same day, which was not verified.")
    return {
        "gain_pct": g,
        "mean_gain_pct": mean_gain,
        "kill": kill,
        "pass1": pass1,
        "level_one": level_one,
        "pass2": pass2,
        "level_two": level_two,
        "features_match": features_match,
        "new_york_only": new_york_only,
        "outcome": outcome,
        "same_day_streams": same_day_streams,
        "same_day_only": same_day_only,
        "cpu_win_streams": cpu_win_streams,
        "sentences": sentences,
    }


def _check_metrics_intervals_verdict(civic_losses: pd.DataFrame) -> tuple[dict, dict, dict]:
    civic_res = json.loads((HERE / "results" / "civic-results.json").read_text(encoding="utf-8"))
    olist_res = json.loads((PO / "results" / "olist-strong-base-results.json").read_text(encoding="utf-8"))
    olist_losses = pd.read_csv(PO / "results" / "olist-strong-base-losses.csv.gz")

    m_ok = True
    ci_ok = True
    max_m = 0.0
    max_ci = 0.0

    for s in STREAMS:
        sub = civic_losses[civic_losses["stream"] == s]
        ok1, dm, ok2, dci = _audit_block(sub, civic_res["streams"][s], with_ci=True)
        m_ok = m_ok and ok1
        ci_ok = ci_ok and ok2
        max_m = max(max_m, dm)
        max_ci = max(max_ci, dci)

    for key, mask, with_ci in (
        ("original", olist_losses["date"] < "2018-08-01", True),
        ("august", olist_losses["date"] >= "2018-08-01", False),
    ):
        ok1, dm, ok2, dci = _audit_block(olist_losses[mask], olist_res[key], with_ci=with_ci)
        m_ok = m_ok and ok1
        ci_ok = ci_ok and ok2
        max_m = max(max_m, dm)
        max_ci = max(max_ci, dci)

    recomputed_v = _recompute_verdict(civic_res["streams"])
    saved_v = civic_res["verdict"]
    v_ok = True
    for k, exp in saved_v.items():
        got = recomputed_v.get(k)
        if isinstance(exp, float):
            if not np.isclose(got, exp, rtol=1e-9, atol=1e-9):
                v_ok = False
        elif isinstance(exp, dict) and all(isinstance(v, float) for v in exp.values()):
            if set(got) != set(exp) or any(not np.isclose(got[kk], exp[kk], rtol=1e-9, atol=1e-9) for kk in exp):
                v_ok = False
        elif got != exp:
            v_ok = False

    olist_lo = olist_res["original"]["contrasts"]["arm6_strong_regional_vs_arm5_strong"]["rmse_ci95_pct"][0]
    olist_label = "beats_strong_base" if olist_lo > 0 else "does_not_beat_strong_base"
    v_ok = v_ok and (olist_label == olist_res["label"])

    metrics_check = {"agree": bool(m_ok), "max_abs_diff": float(max_m)}
    intervals_check = {"agree": bool(ci_ok), "max_abs_diff": float(max_ci)}
    verdict_check = {
        "agree": bool(v_ok),
        "outcome": recomputed_v["outcome"],
        "olist_label": olist_label,
    }
    return metrics_check, intervals_check, verdict_check


def run_audit(cache: Path = DEFAULT_CACHE, out: Path = DEFAULT_OUT) -> dict:
    losses_path = HERE / "results" / "civic-losses.csv.gz"
    losses_sha = hashlib.sha256(losses_path.read_bytes()).hexdigest()
    civic_losses = pd.read_csv(losses_path)

    filings_c, features_c, dep_bundle = _check_filings_and_features(cache)
    counts_c = _check_waiting_counts(cache)
    replay_c = _check_replay(dep_bundle, civic_losses)
    metrics_c, intervals_c, verdict_c = _check_metrics_intervals_verdict(civic_losses)

    checks = {
        "filings": filings_c,
        "features": features_c,
        "waiting_counts": counts_c,
        "replay": replay_c,
        "metrics": metrics_c,
        "intervals": intervals_c,
        "verdict": verdict_c,
    }
    agree = all(c["agree"] for c in checks.values())
    report = {
        "losses_sha256": losses_sha,
        "checks": checks,
        "agree": bool(agree),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = run_audit(args.cache, args.out)
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if report["agree"] else 1)


if __name__ == "__main__":
    main()
