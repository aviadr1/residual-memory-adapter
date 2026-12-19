"""Unseen Study 5: Frozen UniversalAdapter v2 on 10 Disjoint European Grids (2016-2019).

Countries strictly disjoint from Study 1: AT, CH, CZ, DK, FI, GR, HU, IE, PT, RO.
Uses frozen UniversalAdapter v2 (commit 70d940c), zero tuning, 100% CPU-only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from residual_memory_adapter import UniversalAdapter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
import study1_eu_grid as s1  # noqa: E402
from replay import paired_interval  # noqa: E402

UNSEEN_COUNTRIES = ["AT", "CH", "CZ", "DK", "FI", "GR", "HU", "IE", "PT", "RO"]


def run_study(cache: Path, out_dir: Path) -> dict:
    # Reuse Study 1's exact loader/feature builder with the 10 disjoint countries
    orig_countries = s1.COUNTRIES
    s1.COUNTRIES = UNSEEN_COUNTRIES
    try:
        df = s1.load_panel(cache)
        all_days, day_to_rows = s1.build_daily_dataset(df)
    finally:
        s1.COUNTRIES = orig_countries

    all_days = [d for d in all_days if d in day_to_rows]
    test_days = [d for d in all_days if d >= s1.TEST_START]

    def eligible_days(d: pd.Timestamp) -> list[pd.Timestamp]:
        cutoff = d - pd.Timedelta(days=2)
        return [k for k in all_days if k <= cutoff]

    arms_pred: dict[str, dict[pd.Timestamp, np.ndarray]] = {
        k: {} for k in (
            "operator",
            "bias_7d",
            "yearly_tree",
            "monthly_tree",
            "yearly_tree_plus_universal_v2",
            "monthly_tree_plus_universal_v2",
        )
    }
    cpu_seconds: dict[str, float] = {}

    for d in test_days:
        x, y, _, _ = day_to_rows[d]
        arms_pred["operator"][d] = np.zeros(len(y), dtype=np.float64)
        arms_pred["bias_7d"][d] = x[:, 6].astype(np.float64)

    for arm_name, is_monthly in (("yearly_tree", False), ("monthly_tree", True)):
        t0 = process_time()
        model = None
        last_key = None
        for d in test_days:
            refit_key = (d.year, d.month) if is_monthly else (d.year,)
            if refit_key != last_key:
                elig_win = eligible_days(d)[-365:]
                x_tr = np.vstack([day_to_rows[k][0] for k in elig_win])
                y_tr = np.concatenate([day_to_rows[k][1] for k in elig_win])
                model = s1.fit_tree(x_tr, y_tr, seed=42)
                last_key = refit_key
            arms_pred[arm_name][d] = model.predict(day_to_rows[d][0], num_threads=1)
        cpu_seconds[arm_name] = process_time() - t0

    learned_weights = {}
    regime_probs = {}
    for base_arm, out_arm in (
        ("yearly_tree", "yearly_tree_plus_universal_v2"),
        ("monthly_tree", "monthly_tree_plus_universal_v2"),
    ):
        t0 = process_time()
        adapter = UniversalAdapter(task="regression")
        pending_issued: dict[pd.Timestamp, tuple] = {}
        ingested: set[pd.Timestamp] = set()
        for d in test_days:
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
        ad_cpu = process_time() - t0
        cpu_seconds[out_arm + "_adapter_only"] = ad_cpu
        cpu_seconds[out_arm] = cpu_seconds[base_arm] + ad_cpu
        learned_weights[out_arm] = adapter.channel_weights()
        regime_probs[out_arm] = adapter.diagnostics()["meta_regime_probs"]

    records = []
    for arm, pred_map in arms_pred.items():
        for d in test_days:
            y_d = day_to_rows[d][1]
            err = pred_map[d] - y_d
            records.append({
                "date": d.date().isoformat(),
                "year": int(d.year),
                "arm": arm,
                "n": int(len(err)),
                "sae": float(np.abs(err).sum()),
                "sse": float(err @ err),
            })
    losses = pd.DataFrame(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    losses.to_csv(out_dir / "study5-eu-grid-unseen10-losses.csv.gz", index=False)

    agg = losses.groupby("arm", sort=False).agg(n=("n", "sum"), sae=("sae", "sum"), sse=("sse", "sum"))
    mae = {a: float(r.sae / r.n) for a, r in agg.iterrows()}
    rmse = {a: float(np.sqrt(r.sse / r.n)) for a, r in agg.iterrows()}

    def contrast_mae(cand: str, ref: str) -> dict:
        c_sae = losses[losses.arm == cand].sort_values("date").sae.to_numpy()
        r_sae = losses[losses.arm == ref].sort_values("date").sae.to_numpy()
        gain = 100.0 * (1.0 - c_sae.sum() / r_sae.sum())
        lo, hi = paired_interval(r_sae, c_sae, block=7, draws=10_000, squared=False)
        return {"mae_gain_pct": float(gain), "ci95_pct": [float(lo), float(hi)]}

    contrasts = {
        "yearly_plus_v2_vs_yearly": contrast_mae("yearly_tree_plus_universal_v2", "yearly_tree"),
        "yearly_plus_v2_vs_monthly": contrast_mae("yearly_tree_plus_universal_v2", "monthly_tree"),
        "monthly_plus_v2_vs_monthly": contrast_mae("monthly_tree_plus_universal_v2", "monthly_tree"),
        "yearly_plus_v2_vs_operator": contrast_mae("yearly_tree_plus_universal_v2", "operator"),
        "yearly_plus_v2_vs_bias7d": contrast_mae("yearly_tree_plus_universal_v2", "bias_7d"),
    }
    cpu_ratio = cpu_seconds["yearly_tree_plus_universal_v2"] / cpu_seconds["monthly_tree"]
    verdict = {
        "efficiency_win": bool(
            cpu_ratio <= 0.50
            and contrasts["yearly_plus_v2_vs_yearly"]["ci95_pct"][0] > 0.0
            and contrasts["yearly_plus_v2_vs_monthly"]["ci95_pct"][0] >= -0.5
        ),
        "addon_win": bool(contrasts["monthly_plus_v2_vs_monthly"]["ci95_pct"][0] > 0.0),
        "cpu_ratio_yearly_plus_v2_vs_monthly": float(cpu_ratio),
        "cpu_savings_pct": float(100.0 * (1.0 - cpu_ratio)),
    }

    result = {
        "study": "eu_grid_unseen10_opsd_2017_2019",
        "countries": UNSEEN_COUNTRIES,
        "days": int(len(test_days)),
        "zone_hours": int(agg.loc["operator", "n"]),
        "mae_mw": mae,
        "rmse_mw": rmse,
        "contrasts_mae": contrasts,
        "cpu_seconds": cpu_seconds,
        "learned_weights": learned_weights,
        "meta_regime_probs": regime_probs,
        "verdict": verdict,
    }
    (out_dir / "study5-eu-grid-unseen10-results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        res = run_study(Path.home() / ".cache" / "rma-universal", HERE / "results")
    print(json.dumps(res, indent=2))
