# New York and Chicago 311 service-request replication

**Status:** Local protocol. [What the status words mean](../README.md#studies).

## Claim

Does the regional pending-order correction (`PendingOrderAdapter`, locked settings from Olist) transfer to a monthly LightGBM base model on three public city 311 service-request streams, and does it still help once the monthly model is given the same six waiting-count features?

**Verdict (311 replication, locked rules in [protocol.md](protocol.md)):** Weaker than Olist's 4.91%: mean gain 1.00%.

**Companion Olist strong-base control (exploratory, [protocol-strong-base.md](../delivery-pending-orders/protocol-strong-base.md)):** `beats_strong_base`.

Across 4,497,654 scored filings over 2022–2025 (48 monthly refits per stream, seeds 42, 43, 44; `nyc_hpd` has 1,456 scored dates because 5 dates had zero filings: `2024-04-11`, `2024-04-12`, `2024-04-13`, `2024-04-14`, `2024-07-13`, absent for every arm; `nyc_dep` and `chicago_sanitation` have all 1,461 dates):

- **Plain monthly LightGBM vs regional adapter (`arm4_regional` vs `arm1_plain`):** mean RMSE gain across the three streams is **+1.00%** (`nyc_hpd` −0.30% [−1.03%, +0.43%], `nyc_dep` +0.91% [−0.51%, +2.69%], `chicago_sanitation` +2.38% [+1.54%, +3.29%]). Only `chicago_sanitation` cleared the Level 1 stream bar (positive 95% lower bound and lower RMSE than `arm2_bias`).
- **Strong-base control (`arm6_strong_regional` vs `arm5_strong`):** on Olist (`beats_strong_base`), the regional correction still lowered RMSE by +3.24% [+0.53%, +5.48%] over the counts-only monthly tree. On the three 311 streams, the result was mixed: −0.70% [−1.32%, −0.10%] on `nyc_hpd`, +0.53% [−0.74%, +2.15%] on `nyc_dep`, and +0.89% [+0.27%, +1.56%] on `chicago_sanitation`. Simply adding the six waiting counts to monthly LightGBM (`arm5_strong` vs `arm1_plain`) had positive 95% lower bounds on all three city streams (+0.60%, +0.79%, +1.44%).
- **Hypothesis read-out:** the protocol stated that if the daily adjustment catches clearance-rate shifts missed by count levels, `arm6_strong_regional` should beat `arm5_strong` mainly in months where `arm5_strong` has large bias. On all three city streams, monthly gain was positively rank-correlated with `arm5_strong` absolute bias (`+0.406` on `nyc_hpd`, `+0.421` on `nyc_dep`, `+0.681` on `chicago_sanitation`), and gains were concentrated in the most-biased third of months (`+0.67%` vs `−1.10%` on `nyc_hpd`, `+0.31%` vs `−0.67%` on `nyc_dep`, `+2.86%` vs `−0.30%` on `chicago_sanitation`). However, the negative gains in the remaining two-thirds of months offset or erased the aggregate benefit on both New York streams. On Olist, the read-out did not support that mechanism (rank correlation `+0.103`; `+3.16%` in the most-biased third vs `+3.13%` in the rest).
- **Delayed closures & CPU cost:** delaying closure visibility by 1 or 3 days barely changed the gains on the two positive streams (`nyc_dep` +0.73% / +0.59%; `chicago_sanitation` +2.38% / +2.33%), so the result did not depend on same-day closure reporting. Serially on seed 42, `arm0_frozen_regional` used only 4.8%–6.2% of `arm1_plain` CPU time, but had worse RMSE than monthly refitting on all three streams (−2.08%, −0.73%, −9.02%), leaving `cpu_win_streams` empty.

## Evidence

The four lines of evidence below are kept apart and never pooled. Rows 1–3 are taken from earlier reports, except for the new Olist strong-base control added alongside this study. Row 4 is a different task: days from filing to administrative closure of city service requests, capped at 30, one record per filing; not a marketplace replication.

| Evidence row | Source / task | Outcome | Status |
| :--- | :--- | :--- | :--- |
| 1. Eight-series transfer test (negative, from earlier report) | [eight-series](../eight-series/README.md): univariate forecast transfer on 8 series | Missed all three protocol bars: 4 of 8 wins, median RMSE reduction −0.29%, sign p = 1.00. | Local protocol |
| 2. Olist completed-delivery correction (negative, from earlier report) | [delivery-olist](../delivery-olist/README.md): receipt-driven RMA on 65,327 Olist orders | Failed to beat monthly refits on RMSE either as a replacement or as an add-on (+2.11% higher RMSE for monthly + receipt RMA; −1.15% local vs global). | Local protocol, with exploratory controls |
| 3. Olist pending-order correction + new strong-base control (positive; earlier report + new control) | [delivery-pending-orders](../delivery-pending-orders/README.md): 65,327 Olist orders | Earlier report: −4.91% RMSE on monthly LightGBM and −4.85% on CatBoost. New strong-base control: `beats_strong_base` (`arm6_strong_regional` vs `arm5_strong` +3.24% [+0.53%, +5.48%]). | Exploratory |
| 4. City 311 service requests (new; different task) | This study (`nyc_hpd`, `nyc_dep`, `chicago_sanitation`): days from filing to administrative closure of city service requests, capped at 30, one record per filing; not a marketplace replication | Weaker than Olist's 4.91%: mean gain 1.00% (`nyc_hpd` −0.30%, `nyc_dep` +0.91%, `chicago_sanitation` +2.38%). | Local protocol |

<!-- tables:start -->
### `nyc_hpd`

| Arm | RMSE | MAE | Bias | Mean CPU s |
| --- | ---: | ---: | ---: | ---: |
| frozen | 7.508 | 5.185 | +0.155 | 9.64 |
| arm0_frozen_regional | 7.499 | 5.055 | -0.424 | 21.26 |
| arm1_plain | 7.347 | 5.053 | +0.204 | 417.85 |
| arm2_bias | 7.360 | 5.045 | -0.119 | 422.35 |
| arm3_global | 7.400 | 4.971 | -0.325 | 679.16 |
| arm4_regional | 7.369 | 4.947 | -0.331 | 678.26 |
| arm5_strong | 7.303 | 5.044 | +0.444 | 538.77 |
| arm6_strong_regional | 7.353 | 4.917 | -0.382 | 795.66 |
| arm1_plain_lag1 | 7.347 | 5.054 | +0.205 | 363.64 |
| arm4_regional_lag1 | 7.375 | 4.952 | -0.342 | 607.07 |
| arm1_plain_lag3 | 7.347 | 5.053 | +0.203 | 366.32 |
| arm4_regional_lag3 | 7.383 | 4.961 | -0.347 | 607.94 |

| Candidate vs control | RMSE gain, % | RMSE 95% interval | MAE gain, % | Months lower RMSE |
| --- | ---: | ---: | ---: | ---: |
| arm4_regional vs arm1_plain | -0.30 | [-1.03, 0.43] | 2.09 | 25 of 48 |
| arm2_bias vs arm1_plain | -0.17 | [-0.49, 0.14] | 0.15 | 17 of 48 |
| arm3_global vs arm1_plain | -0.73 | [-1.40, -0.06] | 1.62 | 18 of 48 |
| arm4_regional vs arm2_bias | -0.12 | [-0.74, 0.47] | 1.94 | 28 of 48 |
| arm4_regional vs arm3_global | 0.43 | [0.22, 0.65] | 0.48 | 38 of 48 |
| arm5_strong vs arm1_plain | 0.60 | [0.32, 0.90] | 0.17 | 33 of 48 |
| arm4_regional vs arm5_strong | -0.91 | [-1.62, -0.23] | 1.93 | 20 of 48 |
| arm6_strong_regional vs arm5_strong | -0.70 | [-1.32, -0.10] | 2.52 | 23 of 48 |
| arm6_strong_regional vs arm4_regional | 0.21 | [-0.22, 0.66] | 0.61 | 24 of 48 |
| arm0_frozen_regional vs arm1_plain | -2.08 | [-3.07, -1.13] | -0.05 | 11 of 48 |
| arm0_frozen_regional vs frozen | 0.11 | [-0.70, 0.88] | 2.51 | 29 of 48 |
| arm4_regional_lag1 vs arm1_plain_lag1 | -0.37 | [-1.12, 0.35] | 2.02 | 24 of 48 |
| arm4_regional_lag3 vs arm1_plain_lag3 | -0.48 | [-1.23, 0.25] | 1.82 | 23 of 48 |

### `nyc_dep`

| Arm | RMSE | MAE | Bias | Mean CPU s |
| --- | ---: | ---: | ---: | ---: |
| frozen | 6.199 | 3.558 | -0.364 | 4.79 |
| arm0_frozen_regional | 6.164 | 3.695 | +0.084 | 9.10 |
| arm1_plain | 6.119 | 3.519 | -0.194 | 183.62 |
| arm2_bias | 6.176 | 3.646 | +0.010 | 182.25 |
| arm3_global | 6.075 | 3.579 | +0.038 | 313.07 |
| arm4_regional | 6.063 | 3.569 | +0.049 | 311.34 |
| arm5_strong | 6.071 | 3.513 | -0.154 | 228.85 |
| arm6_strong_regional | 6.039 | 3.539 | -0.001 | 361.15 |
| arm1_plain_lag1 | 6.123 | 3.520 | -0.196 | 184.95 |
| arm4_regional_lag1 | 6.078 | 3.577 | +0.046 | 319.68 |
| arm1_plain_lag3 | 6.117 | 3.518 | -0.199 | 183.87 |
| arm4_regional_lag3 | 6.081 | 3.584 | +0.040 | 287.80 |

| Candidate vs control | RMSE gain, % | RMSE 95% interval | MAE gain, % | Months lower RMSE |
| --- | ---: | ---: | ---: | ---: |
| arm4_regional vs arm1_plain | 0.91 | [-0.51, 2.69] | -1.43 | 20 of 48 |
| arm2_bias vs arm1_plain | -0.94 | [-2.62, 0.10] | -3.60 | 14 of 48 |
| arm3_global vs arm1_plain | 0.73 | [-0.52, 2.31] | -1.70 | 19 of 48 |
| arm4_regional vs arm2_bias | 1.83 | [0.21, 3.51] | 2.09 | 23 of 48 |
| arm4_regional vs arm3_global | 0.18 | [-0.08, 0.45] | 0.26 | 21 of 48 |
| arm5_strong vs arm1_plain | 0.79 | [0.20, 1.60] | 0.17 | 26 of 48 |
| arm4_regional vs arm5_strong | 0.12 | [-1.49, 1.90] | -1.60 | 16 of 48 |
| arm6_strong_regional vs arm5_strong | 0.53 | [-0.74, 2.15] | -0.74 | 16 of 48 |
| arm6_strong_regional vs arm4_regional | 0.41 | [-0.15, 1.14] | 0.85 | 19 of 48 |
| arm0_frozen_regional vs arm1_plain | -0.73 | [-3.85, 2.71] | -5.00 | 6 of 48 |
| arm0_frozen_regional vs frozen | 0.56 | [-0.67, 2.17] | -3.84 | 19 of 48 |
| arm4_regional_lag1 vs arm1_plain_lag1 | 0.73 | [-0.63, 2.47] | -1.61 | 20 of 48 |
| arm4_regional_lag3 vs arm1_plain_lag3 | 0.59 | [-0.86, 2.39] | -1.87 | 17 of 48 |

### `chicago_sanitation`

| Arm | RMSE | MAE | Bias | Mean CPU s |
| --- | ---: | ---: | ---: | ---: |
| frozen | 8.324 | 5.740 | +2.119 | 9.82 |
| arm0_frozen_regional | 8.077 | 5.413 | +1.416 | 21.96 |
| arm1_plain | 7.409 | 5.057 | +1.124 | 491.68 |
| arm2_bias | 7.249 | 4.839 | +0.091 | 492.45 |
| arm3_global | 7.306 | 4.861 | +0.481 | 788.31 |
| arm4_regional | 7.232 | 4.822 | +0.476 | 791.42 |
| arm5_strong | 7.302 | 4.956 | +0.684 | 616.85 |
| arm6_strong_regional | 7.237 | 4.873 | +0.429 | 946.55 |
| arm1_plain_lag1 | 7.412 | 5.061 | +1.127 | 510.83 |
| arm4_regional_lag1 | 7.236 | 4.822 | +0.464 | 735.97 |
| arm1_plain_lag3 | 7.414 | 5.063 | +1.127 | 501.58 |
| arm4_regional_lag3 | 7.241 | 4.823 | +0.446 | 708.98 |

| Candidate vs control | RMSE gain, % | RMSE 95% interval | MAE gain, % | Months lower RMSE |
| --- | ---: | ---: | ---: | ---: |
| arm4_regional vs arm1_plain | 2.38 | [1.54, 3.29] | 4.66 | 36 of 48 |
| arm2_bias vs arm1_plain | 2.15 | [1.17, 3.22] | 4.32 | 33 of 48 |
| arm3_global vs arm1_plain | 1.39 | [0.59, 2.27] | 3.88 | 29 of 48 |
| arm4_regional vs arm2_bias | 0.24 | [-0.29, 0.80] | 0.35 | 21 of 48 |
| arm4_regional vs arm3_global | 1.01 | [0.83, 1.19] | 0.81 | 44 of 48 |
| arm5_strong vs arm1_plain | 1.44 | [0.29, 2.67] | 2.01 | 30 of 48 |
| arm4_regional vs arm5_strong | 0.96 | [0.03, 1.92] | 2.71 | 27 of 48 |
| arm6_strong_regional vs arm5_strong | 0.89 | [0.27, 1.56] | 1.66 | 27 of 48 |
| arm6_strong_regional vs arm4_regional | -0.07 | [-1.01, 0.89] | -1.07 | 22 of 48 |
| arm0_frozen_regional vs arm1_plain | -9.02 | [-12.02, -6.25] | -7.04 | 8 of 48 |
| arm0_frozen_regional vs frozen | 2.97 | [2.39, 3.60] | 5.69 | 44 of 48 |
| arm4_regional_lag1 vs arm1_plain_lag1 | 2.38 | [1.52, 3.30] | 4.73 | 35 of 48 |
| arm4_regional_lag3 vs arm1_plain_lag3 | 2.33 | [1.46, 3.27] | 4.74 | 35 of 48 |

### Delayed closures

| Stream | Lag 0 RMSE gain, % | Lag 1 RMSE gain, % | Lag 3 RMSE gain, % |
| --- | ---: | ---: | ---: |
| nyc_hpd | -0.30 | -0.37 | -0.48 |
| nyc_dep | 0.91 | 0.73 | 0.59 |
| chicago_sanitation | 2.38 | 2.38 | 2.33 |

### Serial CPU timing (seed 42)

| Stream | `arm0_frozen_regional` CPU s | `arm1_plain` CPU s | CPU ratio (`arm0` / `arm1`) | `arm0` RMSE | `arm1` RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| nyc_hpd | 12.69 | 235.16 | 0.054 | 7.499 | 7.347 |
| nyc_dep | 7.12 | 115.09 | 0.062 | 6.164 | 6.119 |
| chicago_sanitation | 14.36 | 298.72 | 0.048 | 8.077 | 7.409 |

### Hypothesis read-out (`arm6_strong_regional` vs `arm5_strong`)

| Stream | Months | Months bias smaller | Months gain > 0 | Rank corr `|bias|` vs gain | Top-third gain, % | Rest gain, % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nyc_hpd | 48 | 25 | 23 | +0.406 | 0.67 | -1.10 |
| nyc_dep | 48 | 22 | 16 | +0.421 | 0.31 | -0.67 |
| chicago_sanitation | 48 | 27 | 27 | +0.681 | 2.86 | -0.30 |

### Olist strong-base control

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
<!-- tables:end -->

Saved outputs: [civic-sources.json](results/civic-sources.json), [civic-losses.csv.gz](results/civic-losses.csv.gz), [civic-results.json](results/civic-results.json), and [civic-audit.json](results/civic-audit.json).

## How to run it again

Offline check (no network, no cache, no Olist archive):

```sh
python -m pip install -e ".[dev]"
python benchmarks/add-on/service-requests-311/check.py
```

Full rerun from the public city APIs (raw monthly `.csv.gz` downloads stay under `~/.cache/rma-forecast/civic/`):

```sh
cd benchmarks/add-on/service-requests-311
python civic.py fetch
python civic.py sources
python test_civic_leakage.py
python civic_replay.py run --workers 8
python civic_replay.py timing-check
python civic_replay.py summarize
python civic_audit.py
python check.py
```

## What is still not shown

- **Same-day visibility of closing timestamps:** the portals record a `closed_date`, but do not publish an audit trail showing whether that timestamp was visible on the calendar day it carries or entered later in a batch. The lag-1 and lag-3 runs bound modest reporting delays, not arbitrary retroactive edits.
- **Post-filing edits to input fields:** whether `complaint_type`, `descriptor`, `borough`, `sr_type`, or `ward` were ever updated after initial filing cannot be verified from a single snapshot.
- **Licence of the New York data:** New York City Open Data terms of use and licence status for `erm2-nwe9` were not legally reviewed here; only aggregate daily losses and summary JSON are committed to this repository.
- **Snapshot drift on later downloads:** both municipal portals are live databases where historical records can be amended or newly closed, so a later `civic.py fetch` will differ from the checksummed snapshot recorded in [results/civic-sources.json](results/civic-sources.json).
- **Marketplace transfer:** city 311 administrative closure times are not e-commerce delivery times; replication on a second retail marketplace remains untested.

## Exploratory monthly switch

Could a recent win tell us when to use the adapter? We tested a switch after seeing the aggregate results. At each month start, each seed separately compares squared errors over the 90 days of filings immediately before the 30-day maturity cutoff. Until a full history is available it uses the counts model. Both arms require shadow predictions.

Against counts alone this reduced Chicago RMSE by 0.79%, but raised error by 0.14% for NYC environmental requests and 0.28% for NYC housing. On Olist it gained 1.77%, less than leaving the adapter on. The switch does not justify adoption. Its bootstrap conditions on the observed choices. A separate comparison in Chicago found a 0.17% gain over the plain monthly model with rolling bias correction for the counts model with the adapter (95% interval −0.92% to +1.25%). The advantage over that simple alternative remains uncertain.

Run `python exploratory_switch.py` to recompute [switch.json](results/switch.json). Each comparison gives the RMSE reduction in percent followed by its lower and upper 95% bounds. The script checks that changing all unavailable losses leaves every decision up through the current month unchanged. The fixed verdict excludes this analysis.
