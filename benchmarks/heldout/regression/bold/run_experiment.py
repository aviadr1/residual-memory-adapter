"""Run the exploratory OMHC holdout benchmark on Olist and compare to saved arms.

Exploratory parameters (unchanged in the August extension):
  half_life = 7.0 days, prior_global = 50.0, prior_region = 60.0.
Evaluates the identical 65,327 orders / 304 days (2017-10-01..2018-07-31)
across seeds 42, 43, 44 and compares via paired circular 30-day block bootstrap
(10,000 draws, seed 42) against the saved olist-losses.csv.gz baselines.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

BOLD_DIR = Path(__file__).resolve().parent
REGRESSION_DIR = BOLD_DIR.parent
for p in (str(BOLD_DIR), str(REGRESSION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import forecast  # noqa: E402
import olist  # noqa: E402
import omhc  # noqa: E402
import report  # noqa: E402


LOCKED_PARAMS = dict(half_life=7.0, prior_global=50.0, prior_region=60.0, warmup_days=30)
OMHC_ARMS = ("omhc_frozen", "omhc_frozen_global", "omhc_monthly", "omhc_monthly_global")
SAVED_BASELINES = (
    "monthly", "frozen", "receipt_refit_full", "mature_refit_full",
    "receipt_refit_global", "receipt_full", "mature_full", "aft_pending", "aft_mature",
)


END = pd.Timestamp("2018-09-01")


def run(data):
    records, costs = [], []
    y = data[3]
    for seed in forecast.SEEDS:
        for arm in ("frozen", "monthly", *OMHC_ARMS):
            t, cpu = time.perf_counter(), time.process_time()
            batches = list(omhc.run_arm(
                data, seed, monthly="monthly" in arm, calibrated=arm.startswith("omhc"),
                stop=END, regional=not arm.endswith("global"), **LOCKED_PARAMS))
            costs.append(dict(seed=seed, arm=arm, seconds=time.perf_counter() - t,
                              cpu_seconds=time.process_time() - cpu))
            for day, idx, p in batches:
                err = p - y[idx]
                records.append(dict(date=str(day.date()), seed=seed, arm=arm, n=len(p),
                                    sse=err @ err, sae=abs(err).sum(), bias=err.sum()))
        print(f"Completed seed {seed}", flush=True)
    return pd.DataFrame(records), costs


def summarize(frame, original=True):
    saved = pd.read_csv(REGRESSION_DIR / "olist-losses.csv.gz")
    subset = frame[frame.date.lt("2018-08-01") == original]
    pairs = [("omhc_monthly", "monthly"), ("omhc_frozen", "monthly"),
             ("omhc_frozen", "frozen"), ("omhc_monthly", "omhc_monthly_global"),
             ("omhc_frozen", "omhc_frozen_global")]
    if original:
        keys = ["date", "seed", "arm"]
        for arm in ["frozen", "monthly"]:
            a = subset[subset.arm == arm].set_index(keys).sort_index()
            b = saved[saved.arm == arm].set_index(keys).sort_index()
            pd.testing.assert_frame_equal(a, b, rtol=1e-9, atol=1e-9)
        extra = saved[saved.arm.isin(set(SAVED_BASELINES) - {"monthly", "frozen"})]
        subset = pd.concat([subset, extra], ignore_index=True)
        pairs.extend([("omhc_monthly", "receipt_refit_full"),
                      ("omhc_monthly", "aft_pending"), ("omhc_frozen", "receipt_refit_full")])
    indexed = subset.set_index(["date", "seed", "arm"]).sort_index()
    dates = indexed.index.unique("date")
    expected = pd.MultiIndex.from_product([dates, forecast.SEEDS, sorted(subset.arm.unique())])
    if not indexed.index.equals(expected) or not np.isfinite(indexed.values).all():
        raise ValueError("Incomplete replay")
    counts = indexed.n.groupby(level="date")
    if not counts.nunique().eq(1).all() or (original and counts.first().sum() != 65327):
        raise ValueError("Inconsistent order counts")
    totals = indexed.groupby(level="arm").sum()
    metrics = pd.DataFrame(dict(rmse=np.sqrt(totals.sse / totals.n),
                                mae=totals.sae / totals.n, bias=totals.bias / totals.n))
    comparisons = {}
    for cand, ctrl in pairs:
        result = {}
        for metric, column in (("rmse", "sse"), ("mae", "sae")):
            daily = indexed[column].groupby(level=["date", "arm"]).sum().unstack()
            monthly = daily.groupby(daily.index.str[:7]).sum()
            result[metric + "_gain_pct"] = 100 * (1 - metrics.loc[cand, metric] / metrics.loc[ctrl, metric])
            if original:
                result[metric + "_ci95_pct"] = report.paired_interval(
                    daily[ctrl].values, daily[cand].values, block=30, squared=metric == "rmse")
                result["months_lower_" + metric] = int((monthly[cand] < monthly[ctrl]).sum())
        comparisons[f"{cand}_vs_{ctrl}"] = result
    return dict(orders=int(counts.first().sum()), days=len(dates),
                metrics=metrics.to_dict("index"), contrasts=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / ".cache/rma-forecast/olist.zip")
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    olist.ensure_archive(args.archive)
    data = olist.prepare(olist.source(args.archive), stop=END)
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        losses, timings = run(data)
    summary = dict(exploratory=True, parameters=LOCKED_PARAMS, original=summarize(losses),
                   august=summarize(losses, False), timings=timings)
    losses.to_csv(args.out / "omhc-losses.csv.gz", index=False, lineterminator="\n")
    (args.out / "omhc-results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
