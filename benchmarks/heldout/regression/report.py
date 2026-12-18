"""Recompute paired RMSE comparisons from forecast.py's per-batch MSEs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ARMS = {"full", "global", "small", "frozen_base", "global_fast", "global_med",
        "ridge", "all_history", "persistence", "repeat"}


def paired_interval(control, full, *, block=10, draws=10_000, squared=True):
    """Sample consecutive forecast batches, with the same paths in both arms."""
    n = len(control)
    starts = np.random.default_rng(42).integers(n, size=(draws, (n + block - 1) // block))
    indices = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    ratio = full[indices].sum(axis=1) / control[indices].sum(axis=1)
    gain = 100 * (1 - (np.sqrt(ratio) if squared else ratio))
    return np.quantile(gain, [0.025, 0.975]).tolist()


def decision(gains, lower_bounds):
    wins = int(sum(g > 0 for g in gains))
    n = int(sum(g != 0 for g in gains))
    p = binomtest(wins, n).pvalue if n else 1.
    median = float(np.median(gains))
    positive = sum(lo > 0 for lo in lower_bounds)
    return dict(wins=wins, ties=len(gains) - n, median_gain_pct=median,
                positive_intervals=positive, sign_p=p,
                confirmed=median >= 3 and positive >= 5 and p < 0.05)


def summarize(losses):
    sources = json.loads((HERE / "sources.json").read_text())
    if set(losses.columns) != ARMS | {"stream", "origin", "seed"}:
        raise ValueError("Expected every forecast arm and the stream, origin and seed")
    if set(losses.stream) != set(sources):
        raise ValueError("Expected all eight streams")
    results = {}
    for name, spec in sources.items():
        group = losses[losses.stream == name].drop(columns="stream")
        group = group.set_index(["origin", "seed"]).sort_index()
        dates = group.index.unique("origin")
        expected = pd.MultiIndex.from_product([dates, [42, 43, 44]])
        if not group.index.equals(expected) or len(dates) != spec["batches"]:
            raise ValueError(f"Incomplete or duplicated seed-batches for {name}")
        if not np.isfinite(group.values).all() or (group.values < 0).any():
            raise ValueError(f"Invalid MSE for {name}")
        pooled = group.groupby(level="origin").mean()
        rmse = np.sqrt(pooled.mean())
        seeds = np.sqrt(group.groupby(level="seed").mean())
        full = pooled.full.to_numpy()
        control = pooled["global"].to_numpy()
        results[name] = dict(
            batches=len(dates), first_origin=dates[0], last_origin=dates[-1],
            rmse=rmse.to_dict(), gain_pct=100 * (1 - rmse.full / rmse["global"]),
            gain_by_seed_pct=(100 * (1 - seeds.full / seeds["global"])).to_dict(),
            ci95_pct=paired_interval(control, full),
            exploratory_ci95_pct={
                "global_block20": paired_interval(control, full, block=20),
                "all_history": paired_interval(pooled.all_history.to_numpy(), full),
                "small": paired_interval(pooled.small.to_numpy(), full),
            },
        )
    overall = decision([r["gain_pct"] for r in results.values()],
                       [r["ci95_pct"][0] for r in results.values()])
    return dict(overall=overall, streams=results)


def summarize_olist(losses):
    """Sum order losses within days so busy days retain their weight."""
    arms = ["receipt_full", "receipt_global", "mature_full", "mature_global",
            "receipt_refit_global", "mature_refit_global", "monthly", "frozen", "quote",
            "aft_mature", "aft_pending", "receipt_refit_full", "mature_refit_full"]
    dates = pd.date_range("2017-10-01", "2018-07-31").strftime("%Y-%m-%d")
    expected = pd.MultiIndex.from_product([dates, [42, 43, 44], sorted(arms)])
    indexed = losses.set_index(["date", "seed", "arm"]).sort_index()
    if not indexed.index.equals(expected) or not np.isfinite(indexed.values).all():
        raise ValueError("Expected complete daily Olist losses")
    counts = indexed.n.groupby(level="date")
    if not counts.nunique().eq(1).all() or counts.first().sum() != 65327:
        raise ValueError("Order counts do not match")
    totals = indexed.groupby(level="arm").sum()
    metrics = pd.DataFrame(dict(rmse=np.sqrt(totals.sse / totals.n),
                                mae=totals.sae / totals.n, bias=totals.bias / totals.n))
    daily = indexed.sse.groupby(level=["date", "arm"]).sum().unstack()
    absolute = indexed.sae.groupby(level=["date", "arm"]).sum().unstack()
    monthly = daily.groupby(daily.index.str[:7]).sum()
    contrasts = {}
    for candidate, control in [
        ("receipt_full", "receipt_global"), ("mature_full", "mature_global"),
        ("mature_full", "receipt_full"), ("receipt_full", "monthly"),
        ("mature_full", "monthly"),
        ("receipt_full", "receipt_refit_global"), ("mature_full", "mature_refit_global"),
        ("aft_pending", "aft_mature"), ("aft_pending", "monthly"),
        ("receipt_refit_full", "monthly"), ("mature_refit_full", "monthly"),
        ("receipt_refit_full", "receipt_refit_global"),
        ("mature_refit_full", "mature_refit_global"),
    ]:
        gain = 100 * (1 - metrics.rmse[candidate] / metrics.rmse[control])
        ci = paired_interval(daily[control].to_numpy(), daily[candidate].to_numpy(), block=30)
        contrasts[f"{candidate}_vs_{control}"] = dict(
            gain_pct=gain, ci95_pct=ci,
            months_lower_rmse=int((monthly[candidate] < monthly[control]).sum()),
            mae_gain_pct=100 * (1 - metrics.mae[candidate] / metrics.mae[control]),
            mae_ci95_pct=paired_interval(absolute[control].to_numpy(),
                                         absolute[candidate].to_numpy(), block=30, squared=False),
        )
    return dict(orders=int(counts.first().sum()), days=len(dates),
                metrics=metrics.to_dict("index"), contrasts=contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("losses", type=Path)
    parser.add_argument("--olist", action="store_true")
    args = parser.parse_args()
    report = summarize_olist if args.olist else summarize
    print(json.dumps(report(pd.read_csv(args.losses)), indent=2, allow_nan=False))
