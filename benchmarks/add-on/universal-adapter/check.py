"""Offline verification for the frozen UniversalAdapter v1 & v2 benchmark suite.

Recomputes every summary metric and paired bootstrap confidence interval from
the saved per-day / per-query / per-intent loss tables without network access,
cached downloads, or GPU hardware.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parent / "common"))
from replay import paired_interval  # noqa: E402


def verify_study1() -> None:
    res = json.loads((RESULTS / "study1-eu-grid-results.json").read_text(encoding="utf-8"))
    losses = pd.read_csv(RESULTS / "study1-eu-grid-losses.csv.gz")
    agg = losses.groupby("arm").agg(n=("n", "sum"), sae=("sae", "sum"), sse=("sse", "sum"))
    for arm, saved_mae in res["overall"]["mae_mw"].items():
        got = float(agg.loc[arm, "sae"] / agg.loc[arm, "n"])
        assert abs(got - saved_mae) < 1e-9, (arm, got, saved_mae)
    c_df = losses[losses.arm == "yearly_tree_plus_universal"].sort_values("date").sae.to_numpy()
    r_df = losses[losses.arm == "monthly_tree"].sort_values("date").sae.to_numpy()
    lo, hi = paired_interval(r_df, c_df, block=7, draws=10_000, squared=False)
    saved_ci = res["overall"]["contrasts_mae"]["yearly_plus_universal_vs_monthly"]["ci95_pct"]
    assert abs(lo - saved_ci[0]) < 1e-9 and abs(hi - saved_ci[1]) < 1e-9


def verify_study2() -> None:
    res = json.loads((RESULTS / "study2-sf311-results.json").read_text(encoding="utf-8"))
    losses = pd.read_csv(RESULTS / "study2-sf311-losses.csv.gz")
    pooled = losses.groupby(["arm", "date"], as_index=False).agg(n=("n", "sum"), sse=("sse", "sum"))
    agg = pooled.groupby("arm").agg(n=("n", "sum"), sse=("sse", "sum"))
    for arm, saved_rmse in res["rmse_days"].items():
        got = float(np.sqrt(agg.loc[arm, "sse"] / agg.loc[arm, "n"]))
        assert abs(got - saved_rmse) < 1e-9, (arm, got, saved_rmse)
    c = pooled[pooled.arm == "monthly_tree_backlog_plus_universal"].sort_values("date").sse.to_numpy()
    r = pooled[pooled.arm == "monthly_tree_backlog"].sort_values("date").sse.to_numpy()
    lo, hi = paired_interval(r, c, block=30, draws=10_000, squared=True)
    saved_ci = res["contrasts_rmse"]["monthly_backlog_plus_u_vs_monthly_backlog"]["ci95_pct"]
    assert abs(lo - saved_ci[0]) < 1e-9 and abs(hi - saved_ci[1]) < 1e-9


def verify_study3() -> None:
    res = json.loads((RESULTS / "study3-cached-rerank-results.json").read_text(encoding="utf-8"))
    df = pd.read_csv(RESULTS / "study3-cached-rerank-queries.csv.gz")
    for ds, block in res["datasets"].items():
        sub = df[df["dataset"] == ds]
        for arm, saved_ndcg in block["ndcg_at_10"]["overall"].items():
            got = float(sub[arm].mean())
            assert abs(got - saved_ndcg) < 1e-12, (ds, arm, got, saved_ndcg)
        diff = (sub["sota_calibrated_plus_universal"] - sub["sota_calibrated"]).to_numpy()
        idx = np.random.default_rng(42).integers(0, len(diff), size=(10_000, len(diff)))
        lo, hi = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
        saved_ci = block["contrasts"]["sota_plus_u_vs_sota_cal"]["ci95"]
        assert abs(float(lo) - saved_ci[0]) < 1e-12 and abs(float(hi) - saved_ci[1]) < 1e-12


def verify_study4() -> None:
    res = json.loads((RESULTS / "study4-hwu64-results.json").read_text(encoding="utf-8"))
    df = pd.read_csv(RESULTS / "study4-hwu64-losses.csv.gz")
    for model_name, block in res["encoders"].items():
        sub = df[df["model"] == model_name]
        for arm, saved_acc in block["acc_pct"].items():
            by_c = sub[sub["arm"] == arm].groupby("intent", sort=True).mean(numeric_only=True)
            got = float(100.0 * by_c["hits"].sum() / by_c["n"].sum())
            assert abs(got - saved_acc) < 1e-9, (model_name, arm, got, saved_acc)


def verify_study5() -> None:
    res = json.loads((RESULTS / "study5-eu-grid-unseen10-results.json").read_text(encoding="utf-8"))
    losses = pd.read_csv(RESULTS / "study5-eu-grid-unseen10-losses.csv.gz")
    agg = losses.groupby("arm").agg(n=("n", "sum"), sae=("sae", "sum"), sse=("sse", "sum"))
    for arm, saved_mae in res["mae_mw"].items():
        got = float(agg.loc[arm, "sae"] / agg.loc[arm, "n"])
        assert abs(got - saved_mae) < 1e-9, (arm, got, saved_mae)
    for arm, saved_rmse in res["rmse_mw"].items():
        got = float(np.sqrt(agg.loc[arm, "sse"] / agg.loc[arm, "n"]))
        assert abs(got - saved_rmse) < 1e-9, (arm, got, saved_rmse)
    for key, cand, ref in (
        ("yearly_plus_v2_vs_monthly", "yearly_tree_plus_universal_v2", "monthly_tree"),
        ("monthly_plus_v2_vs_monthly", "monthly_tree_plus_universal_v2", "monthly_tree"),
    ):
        c_df = losses[losses.arm == cand].sort_values("date").sae.to_numpy()
        r_df = losses[losses.arm == ref].sort_values("date").sae.to_numpy()
        lo, hi = paired_interval(r_df, c_df, block=7, draws=10_000, squared=False)
        saved_ci = res["contrasts_mae"][key]["ci95_pct"]
        assert abs(lo - saved_ci[0]) < 1e-9 and abs(hi - saved_ci[1]) < 1e-9


def verify_study6() -> None:
    res = json.loads((RESULTS / "study6-austin311-results.json").read_text(encoding="utf-8"))
    losses = pd.read_csv(RESULTS / "study6-austin311-losses.csv.gz")
    pooled = losses.groupby(["arm", "date"], as_index=False).agg(n=("n", "sum"), sse=("sse", "sum"), sae=("sae", "sum"))
    agg = pooled.groupby("arm").agg(n=("n", "sum"), sse=("sse", "sum"), sae=("sae", "sum"))
    for arm, saved_rmse in res["rmse_days"].items():
        got = float(np.sqrt(agg.loc[arm, "sse"] / agg.loc[arm, "n"]))
        assert abs(got - saved_rmse) < 1e-9, (arm, got, saved_rmse)
    for key, cand, ref in (
        ("monthly_backlog_plus_v2_vs_monthly_backlog", "monthly_tree_backlog_plus_universal", "monthly_tree_backlog"),
        ("monthly_backlog_plus_v2_vs_monthly_backlog_bias", "monthly_tree_backlog_plus_universal", "monthly_tree_backlog_plus_bias"),
        ("frozen_plus_v2_vs_monthly_backlog", "frozen_tree_plus_universal", "monthly_tree_backlog"),
    ):
        c = pooled[pooled.arm == cand].sort_values("date").sse.to_numpy()
        r = pooled[pooled.arm == ref].sort_values("date").sse.to_numpy()
        lo, hi = paired_interval(r, c, block=30, draws=10_000, squared=True)
        saved_ci = res["contrasts_rmse"][key]["ci95_pct"]
        assert abs(lo - saved_ci[0]) < 1e-9 and abs(hi - saved_ci[1]) < 1e-9


def verify_v2_diagnostic() -> None:
    diag = json.loads((RESULTS / "v1-vs-v2-diagnostic.json").read_text(encoding="utf-8"))
    s1 = json.loads((RESULTS / "study1-eu-grid-results.json").read_text(encoding="utf-8"))
    s2 = json.loads((RESULTS / "study2-sf311-results.json").read_text(encoding="utf-8"))
    s3 = json.loads((RESULTS / "study3-cached-rerank-results.json").read_text(encoding="utf-8"))
    s4 = json.loads((RESULTS / "study4-hwu64-results.json").read_text(encoding="utf-8"))
    assert abs(diag["study1_eu_grid_top10"]["v1_yearly_plus_u_mae"] - s1["overall"]["mae_mw"]["yearly_tree_plus_universal"]) < 1e-12
    assert abs(diag["study2_sf311"]["v1_monthly_backlog_plus_u_rmse"] - s2["rmse_days"]["monthly_tree_backlog_plus_universal"]) < 1e-12
    for ds in ("nfcorpus", "scifact", "fiqa"):
        assert abs(diag["study3_cached_search"][ds]["v1_ndcg"] - s3["datasets"][ds]["ndcg_at_10"]["overall"]["sota_calibrated_plus_universal"]) < 1e-12
    for enc in ("qwen", "bge"):
        assert abs(diag["study4_hwu64"][enc]["v1_logistic_acc"] - s4["encoders"][enc]["acc_pct"]["logistic_plus_universal"]) < 1e-12


def main() -> None:
    verify_study1()
    verify_study2()
    verify_study3()
    verify_study4()
    verify_study5()
    verify_study6()
    verify_v2_diagnostic()
    print("All six frozen UniversalAdapter studies (v1 + v2 unseen holdouts + v1-vs-v2 diagnostic) verified offline.")


if __name__ == "__main__":
    main()
