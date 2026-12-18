"""Post-run checks suggested by the MnM reviews. No fitting or model selection."""
import json

import numpy as np
import pandas as pd

from report import HERE, ARMS, paired_interval


def series():
    losses = pd.read_csv(HERE / "results/losses.csv.gz")
    controls = sorted(ARMS - {"full", "small"})
    results = {}
    for name, rows in losses.groupby("stream"):
        mse = rows.groupby("origin")[sorted(ARMS)].mean()
        rmse = np.sqrt(mse.mean())
        best = rmse[controls].idxmin()
        early = np.arange(len(mse)) % 10 < 5

        def gain(batch):
            return 100 * (1 - np.sqrt(batch.full.sum() / batch["global"].sum()))

        results[name] = dict(gain=gain(mse), first_five=gain(mse[early]),
                             last_five=gain(mse[~early]), best_control=best,
                             gain_vs_best=100 * (1 - rmse.full / rmse[best]))
    for name, row in results.items():
        row["mean_without"] = np.mean([r["gain"] for k, r in results.items() if k != name])
    return results


def delivery():
    original = pd.read_csv(HERE.parent / "delivery-olist/results/olist-losses.csv.gz")
    extra = pd.read_csv(HERE.parent / "delivery-pending-orders/results/omhc-losses.csv.gz")
    extra = extra[(extra.date < "2018-08-01") & (extra.arm == "omhc_monthly")]
    combined = pd.concat([original, extra], ignore_index=True)
    totals = combined.groupby([combined.date.str[:7], "arm"])[["sse", "bias", "n"]].sum()
    bias = totals.bias / totals.n
    spread = np.sqrt(totals.sse / totals.n - bias ** 2).unstack()
    daily = original.groupby(["date", "arm"]).sse.sum().unstack()
    return dict(bias_days=bias.unstack().to_dict(), spread_days=spread.to_dict(),
                months_lower_spread=spread.lt(spread.monthly, axis=0).sum().to_dict(),
                frozen_vs_monthly=dict(
                    gain_pct=100 * (1 - np.sqrt(daily.frozen.sum() / daily.monthly.sum())),
                    ci95_pct=paired_interval(daily.monthly.to_numpy(), daily.frozen.to_numpy(),
                                             block=30)))


if __name__ == "__main__":
    print(json.dumps(dict(series=series(), delivery=delivery()), indent=2, allow_nan=False))
