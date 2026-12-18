"""Same pending-order correction on a different monthly forecasting model."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_experiment import BOLD_DIR, END, LOCKED_PARAMS, forecast, olist, omhc, report


class CatModel:
    def __init__(self, x, y, seed):
        self.model = CatBoostRegressor(iterations=500, depth=7, learning_rate=0.05,
                                       random_seed=seed, loss_function="RMSE", thread_count=6,
                                       allow_writing_files=False, verbose=False)
        self.model.fit(x, y)

    def predict(self, x, num_threads):
        return self.model.predict(x, thread_count=num_threads)


def run(data, seed):
    _, bought, _, y, _ = data
    issued = np.full(len(y), np.nan)
    records = []
    for day, rows, forecasts in omhc.run_arm(
            data, seed, monthly=True, calibrated=True, stop=END, **LOCKED_PARAMS,
            fit_model=CatModel, paired=True):
        start, end = bought.searchsorted([day - 37 * olist.DAY, day - 30 * olist.DAY])
        past = issued[start:end]
        shift = np.nanmean(y[start:end] - past) if np.isfinite(past).any() else 0.
        forecasts["bias"] = np.clip(forecasts["bare"] + shift, 0., 30.)
        issued[rows] = forecasts["bare"]
        for arm, p in forecasts.items():
            e = p - y[rows]
            records.append(dict(date=str(day.date()), seed=seed, arm=arm, n=len(e),
                                sse=e @ e, sae=abs(e).sum(), bias=e.sum()))
    return pd.DataFrame(records)


def summarize(frame):
    old = pd.read_csv(BOLD_DIR / "omhc-losses.csv.gz")
    frame = pd.concat([frame, old[old.arm.isin(["monthly", "omhc_monthly"])]])
    results = {}
    for name, original in [("original", True), ("august", False)]:
        group = frame[frame.date.lt("2018-08-01") == original]
        dates = sorted(group.date.unique())
        arms = sorted(["monthly", "omhc_monthly", "bare", "bias", "global_only", "regional"])
        expected = pd.MultiIndex.from_product([dates, forecast.SEEDS, arms])
        indexed = group.set_index(["date", "seed", "arm"]).sort_index()
        if not indexed.index.equals(expected) or not np.isfinite(indexed.values).all():
            raise ValueError("Unpaired losses")
        n = indexed.n.groupby(level="date")
        if not n.nunique().eq(1).all() or n.first().sum() != (65327 if original else 6512):
            raise ValueError("Unmatched order counts")
        totals = indexed.groupby(level="arm").sum()
        metrics = pd.DataFrame(dict(rmse=np.sqrt(totals.sse / totals.n),
                                    mae=totals.sae / totals.n, bias=totals.bias / totals.n))
        daily = indexed.sse.groupby(level=["date", "arm"]).sum().unstack()
        monthly = daily.groupby(daily.index.str[:7]).sum()
        contrasts = {}
        for cand, ctrl in [("regional", k) for k in arms if k != "regional"] + [("bare", "monthly")]:
            row = dict(gain_pct=100 * (1 - metrics.rmse[cand] / metrics.rmse[ctrl]),
                       months_won=int((monthly[cand] < monthly[ctrl]).sum()))
            if original:
                row["ci95_pct"] = report.paired_interval(daily[ctrl].values, daily[cand].values, block=30)
            contrasts[f"{cand}_vs_{ctrl}"] = row
        results[name] = dict(metrics=metrics.to_dict("index"), contrasts=contrasts)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=BOLD_DIR)
    args = parser.parse_args()
    olist.ensure_archive(args.archive)
    data = olist.prepare(olist.source(args.archive), stop=END)
    args.out.mkdir(exist_ok=True, parents=True)
    frames = []
    with threadpool_limits(limits=1, user_api="blas"):
        for seed in forecast.SEEDS:
            t = perf_counter()
            frames.append(run(data, seed))
            print(seed, perf_counter() - t, flush=True)
    losses = pd.concat(frames)
    output = json.dumps(summarize(losses), indent=2, allow_nan=False)
    losses.to_csv(args.out / "catboost-losses.csv.gz", index=False)
    (args.out / "catboost-results.json").write_text(output + "\n")
    print(output)
