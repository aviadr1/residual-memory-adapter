"""Part A Diagnostic: Side-by-side v1 vs v2 comparison on cached Studies 1-4 (100% CPU).

Reads v1 saved JSONs from results/, runs v2 into a temporary directory so v1's
committed result files remain untouched, and writes results/v1-vs-v2-diagnostic.json.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE))
import study1_eu_grid as s1  # noqa: E402
import study2_sf311 as s2  # noqa: E402
import study3_cached_rerank as s3  # noqa: E402
import study4_hwu64 as s4  # noqa: E402


def main() -> None:
    cache = Path.home() / ".cache" / "rma-universal"
    v1_s1 = json.loads((RESULTS / "study1-eu-grid-results.json").read_text(encoding="utf-8"))
    v1_s2 = json.loads((RESULTS / "study2-sf311-results.json").read_text(encoding="utf-8"))
    v1_s3 = json.loads((RESULTS / "study3-cached-rerank-results.json").read_text(encoding="utf-8"))
    v1_s4 = json.loads((RESULTS / "study4-hwu64-results.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        with threadpool_limits(limits=1):
            v2_s1 = s1.run_study(cache, tmp)
            v2_s2 = s2.run_study(cache, tmp)
            # Study 3 CPU-only cached rerank
            s3_cache_root = Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "rma-retrieval-sota" / "cache"
            v2_s3_ds = {}
            for ds in s3.DATASETS:
                ds_out, _ = s3.run_dataset(s3_cache_root, ds)
                v2_s3_ds[ds] = ds_out
            # Study 4 HWU64 (uses cached hwu64-qwen.npz & hwu64-bge.npz — zero GPU!)
            v2_s4 = s4.run_study(cache, tmp)

    comp = {
        "study1_eu_grid_top10": {
            "v1_yearly_plus_u_mae": v1_s1["overall"]["mae_mw"]["yearly_tree_plus_universal"],
            "v2_yearly_plus_u_mae": v2_s1["overall"]["mae_mw"]["yearly_tree_plus_universal"],
            "v1_monthly_plus_u_mae": v1_s1["overall"]["mae_mw"]["monthly_tree_plus_universal"],
            "v2_monthly_plus_u_mae": v2_s1["overall"]["mae_mw"]["monthly_tree_plus_universal"],
            "v1_yearly_vs_monthly_pct": v1_s1["overall"]["contrasts_mae"]["yearly_plus_universal_vs_monthly"]["mae_gain_pct"],
            "v2_yearly_vs_monthly_pct": v2_s1["overall"]["contrasts_mae"]["yearly_plus_universal_vs_monthly"]["mae_gain_pct"],
            "v1_yearly_cpu_sec": v1_s1["cpu_seconds"]["yearly_tree_plus_universal"],
            "v2_yearly_cpu_sec": v2_s1["cpu_seconds"]["yearly_tree_plus_universal"],
            "v2_learned_weights_yearly": v2_s1["learned_weights"]["yearly_tree_plus_universal"],
        },
        "study2_sf311": {
            "monthly_backlog_base_rmse": v1_s2["rmse_days"]["monthly_tree_backlog"],
            "v1_monthly_backlog_plus_u_rmse": v1_s2["rmse_days"]["monthly_tree_backlog_plus_universal"],
            "v2_monthly_backlog_plus_u_rmse": v2_s2["rmse_days"]["monthly_tree_backlog_plus_universal"],
            "v1_monthly_backlog_gain_pct": v1_s2["contrasts_rmse"]["monthly_backlog_plus_u_vs_monthly_backlog"],
            "v2_monthly_backlog_gain_pct": v2_s2["contrasts_rmse"]["monthly_backlog_plus_u_vs_monthly_backlog"],
            "v1_frozen_plus_u_rmse": v1_s2["rmse_days"]["frozen_tree_plus_universal"],
            "v2_frozen_plus_u_rmse": v2_s2["rmse_days"]["frozen_tree_plus_universal"],
            "v1_frozen_gain_pct": v1_s2["contrasts_rmse"]["frozen_plus_u_vs_frozen"],
            "v2_frozen_gain_pct": v2_s2["contrasts_rmse"]["frozen_plus_u_vs_frozen"],
            "v1_monthly_backlog_plus_u_cpu_sec": v1_s2["mean_cpu_seconds_per_seed"]["monthly_tree_backlog_plus_universal"],
            "v2_monthly_backlog_plus_u_cpu_sec": v2_s2["mean_cpu_seconds_per_seed"]["monthly_tree_backlog_plus_universal"],
            "v2_learned_weights_seed42": v2_s2["learned_weights_seed42"],
        },
        "study3_cached_search": {},
        "study4_hwu64": {},
    }
    for ds in s3.DATASETS:
        a1 = v1_s3["datasets"][ds]
        a2 = v2_s3_ds[ds]
        comp["study3_cached_search"][ds] = {
            "sota_cal_ndcg": a1["ndcg_at_10"]["overall"]["sota_calibrated"],
            "v1_ndcg": a1["ndcg_at_10"]["overall"]["sota_calibrated_plus_universal"],
            "v2_ndcg": a2["ndcg_at_10"]["overall"]["sota_calibrated_plus_universal"],
            "v1_unseen_diff": None if a1["contrasts"]["unseen_sota_plus_u_vs_sota_cal"] is None else a1["contrasts"]["unseen_sota_plus_u_vs_sota_cal"]["mean_diff"],
            "v2_unseen_diff": None if a2["contrasts"]["unseen_sota_plus_u_vs_sota_cal"] is None else a2["contrasts"]["unseen_sota_plus_u_vs_sota_cal"]["mean_diff"],
            "v1_fit_sec": a1["cpu_timings_sec"]["universal_on_sota_fit"],
            "v2_fit_sec": a2["cpu_timings_sec"]["universal_on_sota_fit"],
            "v1_pred_sec": a1["cpu_timings_sec"]["universal_on_sota_pred"],
            "v2_pred_sec": a2["cpu_timings_sec"]["universal_on_sota_pred"],
            "fit_speedup_x": a1["cpu_timings_sec"]["universal_on_sota_fit"] / max(a2["cpu_timings_sec"]["universal_on_sota_fit"], 1e-6),
            "pred_speedup_x": a1["cpu_timings_sec"]["universal_on_sota_pred"] / max(a2["cpu_timings_sec"]["universal_on_sota_pred"], 1e-6),
            "v2_weights": a2["learned_weights"]["sota_calibrated_plus_universal"],
        }
    for enc in ("qwen", "bge"):
        e1 = v1_s4["encoders"][enc]
        e2 = v2_s4["encoders"][enc]
        comp["study4_hwu64"][enc] = {
            "logistic_base_acc": e1["acc_pct"]["logistic"],
            "v1_logistic_acc": e1["acc_pct"]["logistic_plus_universal"],
            "v2_logistic_acc": e2["acc_pct"]["logistic_plus_universal"],
            "v1_logistic_nll": e1["nll"]["logistic_plus_universal"],
            "v2_logistic_nll": e2["nll"]["logistic_plus_universal"],
            "v1_logistic_ood_auc": e1["ood_auc"]["logistic_plus_universal"],
            "v2_logistic_ood_auc": e2["ood_auc"]["logistic_plus_universal"],
            "v2_logistic_gain_pp": e2["contrasts"]["logistic_plus_u_vs_logistic"],
            "kernel_base_acc": e1["acc_pct"]["kernel_ridge"],
            "v1_kernel_acc": e1["acc_pct"]["kernel_plus_universal"],
            "v2_kernel_acc": e2["acc_pct"]["kernel_plus_universal"],
            "v1_kernel_nll": e1["nll"]["kernel_plus_universal"],
            "v2_kernel_nll": e2["nll"]["kernel_plus_universal"],
            "v1_kernel_ood_auc": e1["ood_auc"]["kernel_plus_universal"],
            "v2_kernel_ood_auc": e2["ood_auc"]["kernel_plus_universal"],
            "v2_kernel_gain_pp": e2["contrasts"]["kernel_plus_u_vs_kernel"],
            "v2_weights": v2_s4["learned_weights_seed0"][enc],
        }

    (RESULTS / "v1-vs-v2-diagnostic.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
