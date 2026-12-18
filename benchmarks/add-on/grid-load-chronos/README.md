# Can we improve a frozen Chronos-3 forecast?

**Status:** Local protocol, with a post-hoc blend. [What the status words mean](../README.md#studies).

**Past errors alone gave little improvement on Chronos-3.** They helped
substantially on the archived operator forecasts. The most useful
combination was to correct the operator independently and learn one
weight between that correction and Chronos-3. In July–November the
blend reduced median RMSE by **2.14%** [1.27%, 3.28%] over Chronos-3
already supplied with the same operator forecast. This particular
contrast was computed after seeing the comparison with the more
complex method.

**The blend missed its replication target.** On 12 different regions it
reduced median RMSE by 0.357% [−0.035%, 0.790%] and won 8 of 12. The rule
required a positive lower bound and at least 9 wins. See the
[follow-up analysis](../../../paper/add-on-adaptation/draft.md#5-follow-up-tests)
and [saved summary](results/chronos-replication-results.json).

## Matched comparisons

Forecast the next 24 UTC hours of demand across 12 US balancing
authorities from [EIA-930](https://www.eia.gov/electricity/930-content/about.html).
Each row reports the median across authorities of the percentage
reduction in RMSE against the stated control. A positive number
favors the candidate. Each 95% interval uses the same resampled weeks
for all regions, retaining spatial dependence.

| 2026 period | Candidate | Control | Lower RMSE | Median reduction [95% interval] |
| --- | --- | --- | ---: | ---: |
| Jan 1–Jun 29 | Adapted Chronos-3 | Chronos-3 | 4/12 | −0.08% [−0.29, +0.04] |
| Jan 1–Jun 29 | Adapted operator | Operator | 12/12 | +43.95% [+40.34, +47.03] |
| Jul–Nov | Adapted Chronos-3 | Chronos-3 | 1/12 | −0.06% [−0.18, +0.01] |
| Jul–Nov | Adapted operator | Operator | 11/12 | +47.62% [+44.14, +50.41] |
| Jul–Nov | Adapted Chronos-3 with operator input | Same model without correction | 6/12 | +0.07% [−0.04, +0.20] |
| Jul–Nov | Correction using model disagreement | Chronos-3 with operator input | 10/12 | +1.24% [+0.53, +2.52] |
| Jul–Nov | Correction using model disagreement | Learned blend | 1/12 | −0.23% [−1.06, −0.05] |
| Jul–Nov | Learned blend | Chronos-3 with operator input | 12/12 | +2.14% [+1.27, +3.28] |
| Jul–Nov | Learned blend | Corrected operator | 11/12 | +8.32% [+5.46, +10.96] |

The [first protocol](protocol.md) was written before scoring
January–June. After that test we wrote a [second protocol](protocol-transfer.md)
for July–November. The disagreement regression missed its target because
the simpler blend did better. The two-input comparison uses 43,504
observed hours with valid forecasts from both sources. Missing operator
forecasts are excluded there. The individual Chronos-3 comparisons use
44,008 observed hours in that period. Regional differences matter.
One region, TVA, gained less than 0.01% from the blend.

The large operator gains include persistent hourly offsets. Against
subtracting the prior week's average error separately for each hour,
the operator adapter improved median RMSE by 9.90% and 8.30% in the
two periods. Final archived reports can differ from real-time readings
in timing, definitions or revisions. We assume previous-day actuals and
all published forecasts for the upcoming UTC block are known at midnight.
The archive cannot verify these assumptions. This is a retrospective
comparison on one interconnected system. It does not establish the
same gain in production or against a live grid operator.

## Model and cost

Use [Amazon Chronos-3 Base](https://huggingface.co/amazon/chronos-3-base/tree/2c852ccdd5ca2d83b88a1d9cdb1a9072010c479e)
with no fine-tuning. Its [model card](https://huggingface.co/amazon/chronos-3-base)
gives a January 2025 training cutoff. All grid histories start later.
Each call uses 56 days of readings and the model's median output.
Joint attention is confined to simultaneous forecast origins.
A separate run supplies past and upcoming operator forecasts as a covariate.
The [adapter](../../../docs/forecast-adapters.md) updates only after
issuance. The blend weight uses the past inner product of the Chronos
residual and the difference between corrected operator and Chronos,
divided by the past squared difference. Clip to [0, 1] and discount
with a 56-day half-life.

On an RTX 3090 the initial 302 daily model calls took 42.47 seconds.
The prediction-only adapter added 0.48 seconds of CPU-side elapsed time
for all 3,624 region-days including updates. The longer 456-day run
took 71.80 seconds for the covariate model and 1.04 seconds for the
operator correction. The scalar blend itself was outside these timers.
Model loading and downloads are excluded. Other work overlapped these
runs. These are indicative costs only.

## Original eight series

The [exploratory replay](results/chronos-series-results.json) reused the original
origins and target blocks. It matched the prior all-history LightGBM
losses across all seeds. Chronos-3 alone beat the best original nonlocal
control on 7/8 series. ForecastAdapter improved Chronos-3 on just 1/8,
Seattle, and improved the refitted tree on 3/8. Do not attribute the
base model's wins to adaptation. Unlike the grid panel, these old
series may overlap pretraining. The model sees up to 1,024 history
values without cross-series attention. Corrections start empty at
the first scored origin. [Per-batch losses](results/chronos-series-losses.csv.gz)
are included.

## Reproduce

Use the repository's dev environment for scoring. The separate GPU
environment only needs Chronos and its dependencies. Run from this
directory, replacing `c3-python` with that environment's Python.
The measured run used Python 3.12, chronos-forecasting 3.0.0, torch
2.11.0+cu128 and transformers 5.27.1. The scripts check the model and
data hashes. The last 2026 file was still growing, so the extended
panel checksum covers the selected values through November. If EIA
revises these values, the recorded daily losses remain usable offline.

```sh
c3-python chronos_inputs.py ~/.cache/rma-forecast/rma
python chronos_replay.py ~/.cache/rma-forecast/rma --out results
c3-python chronos_inputs.py ~/.cache/rma-forecast/rma --extend
python chronos_transfer.py ~/.cache/rma-forecast/rma --out results
python chronos_series.py ~/.cache/rma-forecast/rma --prepare
c3-python chronos_inputs.py ~/.cache/rma-forecast/rma --series
python chronos_series.py ~/.cache/rma-forecast/rma --out results
```

`python check.py` rebuilds the [first scores](results/chronos-results.json)
and [later scores](results/chronos-transfer-results.json) from the
[first daily losses](results/chronos-losses.csv.gz) and
[later daily losses](results/chronos-transfer-losses.csv.gz).
For related work on lightweight adaptation and online correction,
see [Lee et al.](https://proceedings.mlr.press/v267/lee25ag.html)
and [EPOC](https://arxiv.org/abs/2609.30929).
