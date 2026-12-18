"""Recompute paired RMSE comparisons from forecast.py's per-batch MSEs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

from replay import paired_interval  # noqa: E402

ARMS = {"full", "global", "small", "frozen_base", "global_fast", "global_med",
        "ridge", "all_history", "persistence", "repeat"}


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("losses", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(pd.read_csv(args.losses)), indent=2, allow_nan=False))
