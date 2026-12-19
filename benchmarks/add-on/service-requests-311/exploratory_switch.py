"""Post-hoc analysis of stored daily losses. The original protocol and scores stay fixed."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = "arm5_strong"
ADD = "arm6_strong_regional"


def decide(dates, base, add):
    # At a month's first midnight, only use filings strictly before midnight 30 days ago.
    # The 90-day history must fall entirely in the evaluation period.
    use = np.zeros(len(dates), dtype=bool)
    months = dates.to_period("M")
    for month in months.unique():
        cutoff = month.start_time - pd.Timedelta(days=30)
        start = cutoff - pd.Timedelta(days=90)
        if start < dates.min():
            continue
        history = (dates >= start) & (dates < cutoff)
        if history.any() and add[history].sum() < base[history].sum():
            use[months == month] = True
    return use


def score(frame):
    # Each seed makes its own decision. Months with no eligible history use the base.
    z = frame.pivot(index=["date", "seed"], columns="arm", values="sse").sort_index()
    assert z.notna().all().all()
    z["gated"] = z[BASE]
    month_counts = []
    for seed, x in z.groupby(level="seed"):
        dates = x.index.get_level_values("date")
        use = decide(dates, x[BASE].to_numpy(), x[ADD].to_numpy())
        # Poison all immature and future losses. No current-month choice may change.
        for month in dates.to_period("M").unique():
            cutoff = month.start_time - pd.Timedelta(days=30)
            subset = dates < (month + 1).start_time
            for left, right in [(0.0, 1e20), (1e20, 0.0)]:
                u = decide(
                    dates[subset],
                    np.where(dates < cutoff, x[BASE], left)[subset],
                    np.where(dates < cutoff, x[ADD], right)[subset],
                )
                np.testing.assert_array_equal(u, use[subset])
        z.loc[x.index, "gated"] = np.where(use, x[ADD], x[BASE])
        month_counts.append(int(dates[use].to_period("M").nunique()))
    sums = z.groupby(level="date").sum()
    cols = ["arm1_plain", "arm4_regional", BASE, ADD, "gated"]
    pairs = [(1, 0), (2, 0), (3, 2), (3, 0), (4, 2), (4, 3)]
    if "arm2_bias" in sums:
        cols.append("arm2_bias")
        pairs.extend([(1, 5), (3, 5)])
    arr = sums[cols].to_numpy()
    rng = np.random.default_rng(42)
    n = len(arr)
    draws = []
    for _ in range(50):
        starts = rng.integers(n, size=(200, (n + 29) // 30, 1))
        ix = (starts + np.arange(30)).reshape(200, -1)[:, :n] % n
        draws.append(arr[ix].sum(axis=1))
    boot = np.vstack(draws)
    result = {"months_using_adapter_by_seed": month_counts}
    for a, b in pairs:
        gain = 100 * (1 - np.sqrt(arr[:, a].sum() / arr[:, b].sum()))
        ci = np.quantile(100 * (1 - np.sqrt(boot[:, a] / boot[:, b])), [0.025, 0.975])
        result[cols[a] + " vs " + cols[b]] = [float(gain), *ci.tolist()]
    return result


def recompute():
    civic = pd.read_csv(HERE / "results/civic-losses.csv.gz", parse_dates=["date"])
    olist = pd.read_csv(
        HERE.parent / "delivery-pending-orders/results/olist-strong-base-losses.csv.gz",
        parse_dates=["date"],
    )
    # August 2018 is a separate extension in the Olist protocol.
    original = olist[olist.date < "2018-08-01"]
    assert original.date.nunique() == 304
    data = {"Olist": score(original)}
    data.update({s: score(df) for s, df in civic.groupby("stream")})
    return data


if __name__ == "__main__":
    print(json.dumps(recompute(), indent=2))
