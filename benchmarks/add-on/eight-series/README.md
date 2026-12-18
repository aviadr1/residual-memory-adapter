# Do local experts help after retraining and recalibration?

**Status:** Local protocol. [What the status words mean](../README.md#studies).

For operational comparisons, see the [checkout replay](../delivery-olist/README.md),
[pending-order correction](../delivery-pending-orders/README.md), [NYISO operator comparison](../grid-load-nyiso/README.md)
and [TabReD duration benchmarks](../order-duration-tabred/README.md). The pending-order and
NYISO 2026 corrections are experimental alternatives to the default mixer.
See [Chronos-3 and EIA](../grid-load-chronos/README.md) for prediction-only adaptation of
a pretrained forecaster and archived grid forecasts.

On eight new series, full RMA had lower RMSE than the matched global mixer
on **four of eight**. Median RMSE reduction was **−0.29%**. The mean was
+1.48%, with Zurich accounting for 71% of the sum of positive gains.
Two marginal intervals excluded zero in the favorable direction. The
two-sided sign test gave p = 1.00. The [protocol](protocol.md) required
a median of at least 3%, five positive intervals and p < 0.05.

**The test missed all three targets.** Dropping Zurich leaves a mean
gain of +0.05%. Full RMA beat the best control without local experts on
one series, Zurich. Selecting the best control separately in hindsight
favors the controls. Across the first five batches after each tree refit
the median gain against the matched global mixer was +1.54%, falling to
−0.67% for batches six through ten. Partial final cycles contribute their
available batches. Even the arm called `frozen_base` refits every ten
batches. This comparison cannot establish that RMA replaces retraining.
These [post-run diagnostics](results/diagnostics.json) use the original losses.

This is a transfer test of the existing adapter on univariate forecasting
tasks. The [earlier review](../../../review/peer-review-tabular.md) used
different data, features, training budgets and comparators. The change in
median cannot be attributed to any single one of those differences.

## What was measured

Each row gives RMSE in the original target units. Positive gain means
lower RMSE for full RMA relative to the global mixer. The brackets give
paired 95% moving-block intervals. Seeds share observations and count as
one stream. [All ten arms, dates and seed results](results/results.json) and
[per-batch squared errors](results/losses.csv.gz) are included.

| Target | Batches | Global | Full | Small | Ridge | Gain % [95% interval] |
| :-- | --: | --: | --: | --: | --: | --: |
| Melbourne daily minimum temperature | 257 | 2.677 | 2.672 | 2.674 | 2.640 | +0.21 [−0.81, +1.24] |
| Seattle precipitation | 100 | 7.198 | 7.243 | 7.206 | 7.102 | −0.63 [−1.62, +0.77] |
| Spanish actual electricity price | 100 | 6.437 | 6.517 | 6.453 | 6.490 | −1.23 [−5.71, +6.20] |
| Zurich NE5 consumption | 196 | 1204.39 | 1066.13 | 1072.18 | 1357.54 | +11.48 [+2.67, +20.74] |
| US gasoline | 190 | 398.55 | 401.06 | 399.09 | 414.44 | −0.63 [−1.69, +2.72] |
| US weighted ILI | 156 | 0.5151 | 0.5244 | 0.5122 | 0.5114 | −1.81 [−8.36, +3.09] |
| Monthly sunspots | 461 | 20.104 | 19.225 | 19.853 | 18.097 | +4.37 [+0.24, +8.34] |
| Manning log page views | 204 | 0.4942 | 0.4940 | 0.4927 | 0.5216 | +0.05 [−2.53, +1.95] |

**Which comparisons matter?** Zurich's gain over the global mixer ranged
from 9.83% to 13.30% across the three seeds. Against a tree trained on
all available labels, including the calibration tail, that gain shrank to
5.89% [−1.88, +14.76]. Against the small bank it was 0.56% [−0.50, +1.79].
On sunspots, ridge had lower RMSE than full RMA. Doubling the resampling
block length to 20 batches moved the lower bound against the global mixer
to −0.04%. These sensitivity intervals were added **after** scoring.
All intervals are marginal and unadjusted for multiple comparisons.
They condition on the observed forecast paths and assume blocks capture
enough temporal dependence. Eight selected series are a small sample.

## Replay

From the repository root, run the first four commands to reproduce the
summary offline. The final two refit all models from checksum-pinned CSVs
and summarize the new run. Use one worker on memory-constrained machines.

```sh
python -m pip install -e ".[dev]"
cd benchmarks/add-on/eight-series
python report.py results/losses.csv.gz
python diagnostics.py
python forecast.py --jobs 4 --out rerun.csv
python report.py rerun.csv
```

The recorded run used Python 3.12.12, LightGBM 4.7.0, NumPy 2.5.5,
SciPy 1.18.1, pandas 3.1.2 and scikit-learn 1.10.0. The [manifest](sources.json)
pins Darts, Vega and Prophet data by commit and SHA-256. Downloads stay
in `~/.cache/rma-forecast` unless overridden with `--cache`. The protocol
was written locally before scoring. It was not independently registered.
Expected batch counts were added to the manifest after the run for replay checks.

* Each forecast covers the next 7 daily, 4 weekly or 3 monthly observations.
  The calendar is treated as known. Missing dates compress observation lags.
  For the two electricity series we retain days with 24 hourly or 96
  quarter-hourly observations. Final values become available in full at
  batch end. This idealization ignores reporting delays and data revisions.
* Global and full share the same fitted trees, withheld calibration tail
  and feature history. The runner checks exact equality of their bare and
  two recalibrated forecasts on every batch. Adding experts also changes
  the mixture weights. The small bank uses only tree neighbors, while
  the full bank additionally retrieves feature-space neighbors. This makes
  the small bank a separate implementation comparison.
* The [MnM suite check](results/mnm.json) independently recomputes the sign test
  and concentration from the eight gains. To repeat it using
  [MnM 04e382e](https://github.com/8bitgfx/mnm/tree/04e382eb0127b67f81a6e2e14337271b378c9503),
  run `python skills/mnm/scripts/audit.py suite-check --eps 0 --deltas=...`
  from that checkout, substituting the comma-separated `gain_pct` values
  from the report. The audit ID changes each run.
