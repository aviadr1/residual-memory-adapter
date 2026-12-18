# Strong-base control protocol for pending-order delivery forecasts

Written and committed before running the control. The study stays **Exploratory** because these Olist orders were examined before. `olist_strong_base.py` refuses to run if this file is missing and records the SHA-256 of this file (with CRLF turned into LF).

## Question

Does the regional correction (`PendingOrderAdapter`) still add anything once the monthly model is given the same waiting counts?

## Hypothesis

What the daily adjustment is believed to catch that a monthly model given today's waiting counts misses:

(a) The monthly model learned what a given backlog means only from orders filed more than 30 days before its last refit, so it cannot know whether the same backlog is being cleared faster or slower now.

(b) Counts are levels, while the adjustment measures a rate against expectation: yesterday's closures compared with how many the model's own forecasts implied for every open order at its present age.

(c) It moves every day inside the month.

If that is right, arm 6 (`arm6_strong_regional`) beats arm 5 (`arm5_strong`) mainly in months where arm 5's bias is large and arm 6 shrinks it. What would count against it: if arm 6 does not beat arm 5, or its gain is unrelated to arm 5's bias, the belief is wrong and the counts alone carry the information.

Monthly hypothesis read-out on the `original` window (per calendar month `m`, sums over days and seeds): `absbias_m = |sum bias / sum n|` of `arm5_strong`; `gain_m = 100 * (1 - sqrt(sse_arm6_m / sse_arm5_m))`. Reported: `months`, `months_bias_smaller` (months where arm 6's `|bias|` is below arm 5's), `months_gain_positive` (months with `gain_m > 0`), `rank_corr_absbias_gain` (Spearman rank correlation of `absbias_m` with `gain_m`), `gain_top_third_pct` (mean `gain_m` over the `ceil(months / 3)` months with the largest `absbias_m`), and `gain_rest_pct` (mean over the remaining months). This is a read-out, not a pass rule.

## Waiting-count columns

Six causal count columns are appended last to `x` for the strong arms, in this exact order: `open_all`, `closed7_all`, `filed7_all`, `open_region`, `closed7_region`, `filed7_region`.

For row `i`, let `D_i` be midnight of `bought_i`'s calendar day:

- `open_all`: orders with `bought < D_i` and `receipt >= D_i`.
- `closed7_all`: orders with `D_i - 7d <= receipt < D_i` and `receipt < bought + 30d` (a 30-day timeout is not a closure).
- `filed7_all`: orders with `D_i - 7d <= bought < D_i`.
- `open_region`, `closed7_region`, `filed7_region`: the same counts restricted to orders in the same region as row `i`.

The six count columns are computed once with no tuning and no second attempt.

## Data, regions, and windows

Data come from `olist.prepare(olist.source(archive), stop=2018-09-01)`, with regions from `omhc.zip_region(x)` (10 regions), `start=olist.START` (`2017-10-01`), and `frozen_end=2017-08-01`. `receipt` is the recorded delivery timestamp when `bought <= closed < bought + 30 days`, else `bought + 30 days`; `y = (receipt - bought) / 1 day`, in `[0, 30]`.

Two evaluation windows over the 335 scored dates:

- `original`: dates before `2018-08-01` (304 days, 65,327 orders), scored with paired circular 30-day block bootstrap 95% intervals.
- `august`: August 2018 (`2018-08-01` through `2018-08-31`, 31 days, 6,512 orders, point metrics only, no intervals).

## Base model, adapter, and arms

Base model: monthly LightGBM (`replay.fit` unchanged), seeds `42, 43, 44`. Adapter: `PendingOrderAdapter` with locked settings untouched (`half_life=7.0`, `prior_global=50.0`, `prior_region=60.0`, `warmup_days=30`, 20 bins, 30-day cap). All forecasts are clipped to `[0, 30]`.

Eighteen units are run one after another under `threadpool_limits(1)` (seeds `42, 43, 44` across six arms):

- `frozen`: one tree trained once on rows with `bought < 2017-08-01`.
- `arm0_frozen_regional`: `frozen` plus regional `PendingOrderAdapter`.
- `arm1_plain`: monthly refit on the first scored day and on every 1st of a month on rows at least 30 days old (`bought < day - 30d`).
- `arm4_regional`: `arm1_plain` plus regional `PendingOrderAdapter`.
- `arm5_strong`: `arm1_plain` trained and queried with the six waiting-count columns appended last to `x`.
- `arm6_strong_regional`: `arm5_strong` plus regional `PendingOrderAdapter`, with exposure rebuilt from arm 5's own forecasts.

## Pairs and scoring

Daily loss rows store `date, seed, arm, n, sse, sae, bias` (with `bias` summing `pred - y`). Pooled RMSE is `sqrt(sum sse / sum n)` across all scored rows and all three seeds; RMSE gain of candidate over control in percent is `100 * (1 - RMSE_cand / RMSE_ctrl)` (and likewise MAE gain from `sum sae / sum n`). On `original`, 95% intervals come from `replay.paired_interval(control_daily, candidate_daily, block=30)` (10,000 paired circular 30-day block draws, RNG seed 42, on per-day sums added across the three seeds in date order).

Seven pairs (candidate vs control):

1. `arm4_regional` vs `arm1_plain`
2. `arm5_strong` vs `arm1_plain`
3. `arm6_strong_regional` vs `arm5_strong`
4. `arm4_regional` vs `arm5_strong`
5. `arm6_strong_regional` vs `arm4_regional`
6. `arm0_frozen_regional` vs `arm1_plain`
7. `arm0_frozen_regional` vs `arm5_strong`

## Label rule

The study label is `beats_strong_base` if the `original`-window lower bound of `arm6_strong_regional_vs_arm5_strong` `rmse_ci95_pct` is `> 0`, else `does_not_beat_strong_base`.

## Reproduction check and single-run rule

Before any output file is written, the new daily losses of `frozen`, `arm0_frozen_regional`, `arm1_plain`, and `arm4_regional` must equal the saved arms `frozen`, `omhc_frozen`, `monthly`, and `omhc_monthly` of `benchmarks/add-on/delivery-pending-orders/results/omhc-losses.csv.gz` on all 335 dates and all 3 seeds (`42, 43, 44`) within `rtol=1e-9, atol=1e-9` on `n, sse, sae, bias`; otherwise the script raises an error and writes nothing.

The control runs once with every adapter setting untouched and no tuning. No rule, setting, or protocol line changes after a score is seen, and either label is a valid result.
