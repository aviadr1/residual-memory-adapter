# Learning from orders still in transit

**Status:** Exploratory. [What the status words mean](../README.md#studies).

**In an exploratory replay of the same 65,327 Olist checkouts, a daily
delivery-rate correction reduced RMSE by 4.91% for monthly LightGBM
and 4.85% for monthly CatBoost.** We developed the correction after
examining the [original Olist comparison](../delivery-olist/README.md). Both models
used the same simulated midnight receipt cutoff on one marketplace.
Replication on another marketplace remains open.

## Does the gain survive changing models?

We kept the order dates, features, target, label cutoffs and adapter
settings fixed and ran [a second comparison](protocol-catboost.md)
with 500 depth-7 CatBoost trees. Each month's fit feeds all four
CatBoost forecasts. The simple bias control averages the most recent
seven days of newly mature errors using the original issued predictions.

| Forecast | Oct–Jul RMSE | Oct–Jul MAE | Aug RMSE |
| --- | ---: | ---: | ---: |
| Monthly LightGBM | 6.831 | 5.137 | 5.000 |
| + pending orders by region | 6.496 | 4.979 | **4.750** |
| Monthly CatBoost | 6.800 | 5.089 | 4.969 |
| + rolling bias | 6.843 | 5.325 | 5.070 |
| + global delivery rate | 6.548 | 5.052 | 4.899 |
| + pending orders by region | **6.471** | **4.962** | 4.772 |

On the original 65,327 orders the CatBoost gain was 4.85%
[0.12%, 8.74%], with lower RMSE in seven of ten months. Compared
with the global adjustment, the gain was 1.17% [0.43%, 1.90%] in
aggregate and positive in eight months. Bias moved from −0.930 to
+0.022 days. The regional correction beat rolling bias in all ten
months. In August it improved CatBoost by 3.97%. August had already
been seen with LightGBM. The two models share the same order history,
so the two intervals cannot be treated as independent evidence.

## What changes at checkout?

Fast deliveries are the first labels to arrive. Updating from those
labels alone pulled predictions too early. Instead, count how many
orders arrived yesterday and estimate how many would normally have
arrived given the age of **every** order still in transit. A parcel
that stayed in transit all day contributes exposure even though its
final duration is unknown.

[PendingOrderAdapter](../../../src/residual_memory_adapter/delivery.py) estimates survival curves in
20 groups of training predictions on a half-day grid. It treats the
30-day cap as censoring. A weekday adjustment uses training receipt
frequencies. Each midnight, compare observed deliveries with the
integrated hazard over the preceding day's exposure. Use a seven-day
half-life, shrink the global speed toward one and each destination ZIP
region toward the global speed (prior strengths 50 and 60). Adjust
duration by the change in area under the survival curve, clipping the
result to 0–30 days. At speed one the adjustment vanishes.

Rebuild the curves and recent exposure history when the tree changes.
Only fully mature cohorts train the tree. The curves use in-sample
tree predictions and the weekday adjustment is approximate. There is
no guarantee that the estimated delivery counts are unbiased. This
method needs outstanding-order records and is separate from default RMA.

## October 2017 through July 2018

| Forecast | RMSE, days | MAE, days | Bias, days |
| --- | ---: | ---: | ---: |
| Frozen tree | 6.941 | 5.212 | −0.988 |
| Frozen + daily correction | 6.560 | 5.082 | +0.206 |
| Monthly refit | 6.831 | 5.137 | −0.883 |
| Monthly + receipt-driven RMA | 6.975 | **4.936** | −2.316 |
| Monthly + global delivery rate | 6.579 | 5.082 | −0.022 |
| Monthly + regional delivery rate | **6.496** | 4.979 | −0.031 |

Using the same monthly tree, the regional correction improved RMSE
in eight of ten months (95% interval for pooled reduction +0.30% to
+8.70%). It lost in April and May. MAE improved 3.08% with a wider
interval of −1.28% to +7.63%. Relative to global speed alone, regional
speed improved RMSE by 1.26% [0.60%, 1.89%]. The frozen corrected
tree beat plain monthly refitting by 3.96% on RMSE, with an interval
of −1.34% to +8.15%.

Intervals use 10,000 paired circular 30-day block draws on daily losses
pooled across seeds 42, 43 and 44. This is roughly ten blocks in one
marketplace. They do not account for exploring multiple approaches.

## August 2018 extension

With the same settings on 6,512 additional orders, monthly RMSE went
from 5.000 to 4.750 days and MAE from 3.645 to 3.306. On the frozen
tree, RMSE worsened slightly from 4.945 to 4.948. This last month is
only one block and may have incomplete receipt logging near the archive
boundary. As in the original analysis, missing receipts score 30 days.

Across the full 335-day replay, mean single-thread CPU seconds per seed
were 0.52 for frozen, 1.14 for frozen plus correction, 4.20 for monthly
and 7.83 for monthly plus correction. Timings include training, daily
updates and prediction after common data loading. The most accurate
combination costs more. The corrected frozen tree used 27% of monthly
refit CPU time, with uncertain relative accuracy.

## Reproduce

Install the project with dev extras and run from this directory.
The [archive and features](../delivery-olist/olist.py) are shared with the first study.
The checks perturb future receipts and immature labels, test identity
at unit speed and match both original tree controls to saved losses.

```sh
python test_leakage.py
python run_experiment.py
python catboost_replay.py ~/.cache/rma-forecast/olist.zip
```

See [daily losses](results/omhc-losses.csv.gz) and [scores, contrasts and timings](results/omhc-results.json).
The [CatBoost replay](catboost_replay.py) uses the same [driver](omhc.py).
Its [daily scores](results/catboost-losses.csv.gz) and [paired comparisons](results/catboost-results.json)
are saved separately. See the [library example](../../../docs/forecast-adapters.md)
for how to attach the adjustment to a forecasting model.

## Does it beat a model given the same counts?

**Label:** `beats_strong_base`. Exploratory, because these orders were examined before.

Given the same six waiting counts, the regional correction still lowered RMSE over the original 304 days by 3.24% (95% interval 0.53% to 5.48%), with lower RMSE in nine of ten months. The read-out does not support the stated mechanism: the correction shrank the bias in all ten months, but its gain was no larger in the months where the counts-only model was most biased (rank correlation 0.10; 3.16% in the most-biased third against 3.13% in the rest). The counts alone did not reliably beat the plain monthly model (RMSE gain 2.17%, interval -2.53% to 6.33%).

<!-- strong-base:start -->
| Arm | RMSE | MAE | Bias | RMSE, August | MAE, August | Bias, August | CPU s per unit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen | 6.941 | 5.212 | -0.988 | 4.945 | 3.512 | +1.211 | 0.48 |
| arm0_frozen_regional | 6.560 | 5.082 | +0.206 | 4.948 | 3.448 | +0.854 | 1.11 |
| arm1_plain | 6.831 | 5.137 | -0.883 | 5.000 | 3.645 | +1.504 | 3.49 |
| arm4_regional | 6.496 | 4.979 | -0.031 | 4.750 | 3.306 | +0.827 | 7.32 |
| arm5_strong | 6.683 | 5.199 | +0.177 | 5.372 | 3.949 | +1.639 | 4.57 |
| arm6_strong_regional | 6.467 | 5.004 | +0.282 | 5.338 | 3.942 | +1.576 | 8.21 |

| Candidate vs control | RMSE gain, % | RMSE 95% interval | MAE gain, % | MAE 95% interval | Months lower RMSE | August RMSE gain, % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm4_regional vs arm1_plain | 4.91 | [0.30, 8.70] | 3.08 | [-1.28, 7.63] | 8 of 10 | 5.00 |
| arm5_strong vs arm1_plain | 2.17 | [-2.53, 6.33] | -1.20 | [-6.18, 3.22] | 5 of 10 | -7.44 |
| arm6_strong_regional vs arm5_strong | 3.24 | [0.53, 5.48] | 3.73 | [-0.46, 8.71] | 9 of 10 | 0.64 |
| arm4_regional vs arm5_strong | 2.81 | [0.06, 5.34] | 4.22 | [-0.55, 9.86] | 8 of 10 | 11.59 |
| arm6_strong_regional vs arm4_regional | 0.44 | [-0.40, 1.17] | -0.51 | [-1.88, 0.72] | 6 of 10 | -12.38 |
| arm0_frozen_regional vs arm1_plain | 3.96 | [-1.34, 8.15] | 1.08 | [-4.33, 6.36] | 7 of 10 | 1.04 |
| arm0_frozen_regional vs arm5_strong | 1.84 | [-1.18, 4.53] | 2.25 | [-2.77, 8.05] | 7 of 10 | 7.90 |
<!-- strong-base:end -->

Service-request streams from New York and Chicago are a separate task: see [the 311 replication](../service-requests-311/README.md).
