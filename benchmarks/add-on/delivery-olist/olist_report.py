"""Recompute the paired Olist comparisons from olist.py's daily losses."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from replay import paired_interval  # noqa: E402


def summarize(losses):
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
    args = parser.parse_args()
    print(json.dumps(summarize(pd.read_csv(args.losses)), indent=2, allow_nan=False))
