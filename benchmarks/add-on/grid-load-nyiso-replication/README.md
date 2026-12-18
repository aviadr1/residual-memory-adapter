# Multi-year replication of the 13-weight NYISO correction

**Status:** Preregistered multi-year replication (2022–2024 unseen primary; 2025–2026 extended). [What the status words mean](../README.md#studies).

We committed the protocol locally before the multiyear run. The original study had already examined 2025 and 2026. Only 2022–2024 determine the verdict. We did not register the study externally.

The study is one grid, one operator, three unseen years. The numbers below come from `results/nyiso-multiyear-results.json`; `check.py` verifies the scope tables and primary verdict statements against that file.

## Verdict

Primary verdict, delay 0. The three statements use the protocol's wording and are copied verbatim from the results file:

- 13-weight CPU win NOT proved.
- Frozen tree plus 13 weights CPU win passed the preregistered test on 2022-2024.
- Add-on win on top of monthly trees NOT proved.

### Claim 1: CPU against monthly refits (`linear_13`, key `claim_1`)

| Rule | Value | Needed | Met |
| --- | ---: | --- | --- |
| CPU ratio, pooled CPU of `linear_13` / pooled CPU of `monthly_tree` (11.70 / 42.48 s) | 0.275 | at most 0.5 | yes |
| Pooled lower bound, `linear_13` against `monthly_tree` (%) | -0.67 | at least -0.5 (non-inferior) | no |
| Pooled lower bound, `linear_13` against `monthly_tree` (%) | -0.67 | above 0 (superior; not needed for the verdict) | no |
| Pooled lower bound, `linear_13` against `frozen_tree` (%) | 0.63 | above 0 | yes |
| Per-year gains against `monthly_tree` (at least -0.5) and `frozen_tree` (above 0), 2022 to 2024 | 2022: 0.175 / 2.582, 2023: 0.174 / 1.385, 2024: -0.054 / 0.658 | every year | yes |

Status: `not_proved`. The lower bound against `monthly_tree` (-0.67%) is below the -0.5% margin, so the non-inferiority rule is not met; the upper bound (0.87%) is not below -0.5%, so the test is not refuted either. The CPU rule and the frozen-tree rule are met.

### Claim 1, secondary candidate (`frozen_tree_plus_13`, key `claim_1_tree_variant`)

| Rule | Value | Needed | Met |
| --- | ---: | --- | --- |
| CPU ratio, pooled CPU of `frozen_tree_plus_13` / pooled CPU of `monthly_tree` (12.33 / 42.48 s) | 0.290 | at most 0.5 | yes |
| Pooled lower bound, `frozen_tree_plus_13` against `monthly_tree` (%) | -0.27 | at least -0.5 | yes |
| Pooled lower bound, `frozen_tree_plus_13` against `frozen_tree` (%) | 1.11 | above 0 | yes |
| Per-year gains against `monthly_tree` (at least -0.5) and `frozen_tree` (above 0), 2022 to 2024 | 2022: 0.021 / 2.431, 2023: -0.452 / 0.766, 2024: 1.119 / 1.823 | every year | yes |

Status: `passed`. This is a secondary candidate for the same claim and is not adjusted for testing two candidates. Its pooled cost was 12.33 s against 3.81 s for the frozen tree alone and 42.48 s for the monthly tree. The 2023 margin against the monthly tree is -0.452%, just inside the -0.5% floor.

### Claim 2: add-on on top of monthly refits (`monthly_tree_plus_13`, key `claim_2`)

| Rule | Value | Needed | Met |
| --- | ---: | --- | --- |
| Pooled lower bound, `monthly_tree_plus_13` against `monthly_tree` (%) | 0.42 | above 0 | yes |
| Per-year gain against `monthly_tree` (%), 2022 / 2023 / 2024 | 1.210 / -0.027 / 1.366 | each above 0 | no |

Status: `not_proved`. The pooled gain is positive, but the 2023 gain is -0.027%, which is not above zero, so the across-year rule fails.

### Statuses at a glance

| Claim | Candidate | Status |
| --- | --- | --- |
| 1 | `linear_13` | `not_proved` |
| 1, secondary | `frozen_tree_plus_13` | `passed` |
| 2 | `monthly_tree_plus_13` | `not_proved` |

## Pooled 2022–2024 scope

1096 days, 289,344 zone-hours. CPU is the pooled figure: one back-to-back run from a fresh start, each base-model year paid once.

| Arm | MAE (MW) | Mean signed error at forecast peak (MW) | CPU seconds (pooled, s) |
| --- | ---: | ---: | ---: |
| `operator` | 54.997 | -36.99 | unmeasured |
| `bias_7d` | 44.799 | -2.09 | unmeasured |
| `frozen_tree` | 42.689 | -0.07 | 3.81 |
| `monthly_tree` | 42.072 | 0.25 | 42.48 |
| `linear_13` | 42.031 | -0.90 | 11.70 |
| `monthly_tree_plus_13` | 41.713 | 0.73 | 64.27 |
| `monthly_tree_with_13_features` | 41.610 | 0.66 | 97.88 |
| `frozen_tree_plus_13` | 41.973 | 0.84 | 12.33 |

| Candidate | Control | Gain (%) | 95% interval (%) |
| --- | --- | ---: | ---: |
| `linear_13` | `operator` | 23.58 | [21.76, 25.39] |
| `linear_13` | `bias_7d` | 6.18 | [4.99, 7.40] |
| `linear_13` | `frozen_tree` | 1.54 | [0.63, 2.46] |
| `linear_13` | `monthly_tree` | 0.10 | [-0.67, 0.87] |
| `frozen_tree_plus_13` | `frozen_tree` | 1.68 | [1.11, 2.26] |
| `frozen_tree_plus_13` | `monthly_tree` | 0.24 | [-0.27, 0.74] |
| `frozen_tree_plus_13` | `linear_13` | 0.14 | [-0.51, 0.77] |
| `monthly_tree_plus_13` | `monthly_tree` | 0.85 | [0.42, 1.29] |
| `monthly_tree_plus_13` | `monthly_tree_with_13_features` | -0.25 | [-0.80, 0.28] |
| `monthly_tree_with_13_features` | `monthly_tree` | 1.10 | [0.62, 1.59] |
| `monthly_tree` | `frozen_tree` | 1.45 | [1.09, 1.82] |
| `monthly_tree_plus_13` | `linear_13` | 0.76 | [0.14, 1.36] |

## Per-year tables

Primary years, 2022 to 2024, are unseen. 2025 and 2026 were seen in the reference study; they are reported in the same form and enter no verdict.

### 2022 (primary)

365 days, 96,360 zone-hours.

| Arm | MAE (MW) | Mean signed error at forecast peak (MW) | CPU seconds (single-year fresh start, s) |
| --- | ---: | ---: | ---: |
| `operator` | 56.398 | -37.38 | unmeasured |
| `bias_7d` | 44.057 | -1.32 | unmeasured |
| `frozen_tree` | 42.939 | 1.05 | 1.34 |
| `monthly_tree` | 41.904 | 1.07 | 13.67 |
| `linear_13` | 41.831 | 0.36 | 3.44 |
| `monthly_tree_plus_13` | 41.397 | 1.84 | 29.98 |
| `monthly_tree_with_13_features` | 41.315 | 2.24 | 33.12 |
| `frozen_tree_plus_13` | 41.895 | 2.27 | 5.30 |

| Candidate | Control | Gain (%) | 95% interval (%) |
| --- | --- | ---: | ---: |
| `linear_13` | `operator` | 25.83 | [23.04, 28.66] |
| `linear_13` | `bias_7d` | 5.05 | [3.10, 6.98] |
| `linear_13` | `frozen_tree` | 2.58 | [0.82, 4.33] |
| `linear_13` | `monthly_tree` | 0.17 | [-1.21, 1.55] |
| `frozen_tree_plus_13` | `frozen_tree` | 2.43 | [1.62, 3.28] |
| `frozen_tree_plus_13` | `monthly_tree` | 0.02 | [-0.62, 0.66] |
| `frozen_tree_plus_13` | `linear_13` | -0.15 | [-1.44, 1.12] |
| `monthly_tree_plus_13` | `monthly_tree` | 1.21 | [0.72, 1.71] |
| `monthly_tree_plus_13` | `monthly_tree_with_13_features` | -0.20 | [-1.07, 0.61] |
| `monthly_tree_with_13_features` | `monthly_tree` | 1.41 | [0.47, 2.33] |
| `monthly_tree` | `frozen_tree` | 2.41 | [1.62, 3.27] |
| `monthly_tree_plus_13` | `linear_13` | 1.04 | [-0.12, 2.19] |

### 2023 (primary)

365 days, 96,360 zone-hours.

| Arm | MAE (MW) | Mean signed error at forecast peak (MW) | CPU seconds (single-year fresh start, s) |
| --- | ---: | ---: | ---: |
| `operator` | 52.195 | -30.32 | unmeasured |
| `bias_7d` | 44.565 | -1.08 | unmeasured |
| `frozen_tree` | 42.229 | 6.50 | 1.33 |
| `monthly_tree` | 41.717 | 6.36 | 13.89 |
| `linear_13` | 41.644 | 0.84 | 3.16 |
| `monthly_tree_plus_13` | 41.728 | 4.00 | 29.30 |
| `monthly_tree_with_13_features` | 41.237 | 3.80 | 26.27 |
| `frozen_tree_plus_13` | 41.905 | 3.71 | 4.45 |

| Candidate | Control | Gain (%) | 95% interval (%) |
| --- | --- | ---: | ---: |
| `linear_13` | `operator` | 20.21 | [17.13, 23.41] |
| `linear_13` | `bias_7d` | 6.55 | [4.53, 8.56] |
| `linear_13` | `frozen_tree` | 1.38 | [-0.35, 2.98] |
| `linear_13` | `monthly_tree` | 0.17 | [-1.43, 1.63] |
| `frozen_tree_plus_13` | `frozen_tree` | 0.77 | [-0.30, 1.79] |
| `frozen_tree_plus_13` | `monthly_tree` | -0.45 | [-1.46, 0.49] |
| `frozen_tree_plus_13` | `linear_13` | -0.63 | [-1.75, 0.51] |
| `monthly_tree_plus_13` | `monthly_tree` | -0.03 | [-0.92, 0.82] |
| `monthly_tree_plus_13` | `monthly_tree_with_13_features` | -1.19 | [-2.17, -0.26] |
| `monthly_tree_with_13_features` | `monthly_tree` | 1.15 | [0.20, 2.05] |
| `monthly_tree` | `frozen_tree` | 1.21 | [0.78, 1.67] |
| `monthly_tree_plus_13` | `linear_13` | -0.20 | [-1.32, 0.96] |

### 2024 (primary)

366 days, 96,624 zone-hours.

| Arm | MAE (MW) | Mean signed error at forecast peak (MW) | CPU seconds (single-year fresh start, s) |
| --- | ---: | ---: | ---: |
| `operator` | 56.393 | -43.26 | unmeasured |
| `bias_7d` | 45.772 | -3.86 | unmeasured |
| `frozen_tree` | 42.899 | -7.73 | 1.14 |
| `monthly_tree` | 42.594 | -6.67 | 14.92 |
| `linear_13` | 42.617 | -3.89 | 5.11 |
| `monthly_tree_plus_13` | 42.012 | -3.64 | 32.55 |
| `monthly_tree_with_13_features` | 42.275 | -4.05 | 38.48 |
| `frozen_tree_plus_13` | 42.117 | -3.46 | 5.25 |

| Candidate | Control | Gain (%) | 95% interval (%) |
| --- | --- | ---: | ---: |
| `linear_13` | `operator` | 24.43 | [21.26, 27.64] |
| `linear_13` | `bias_7d` | 6.89 | [4.78, 9.12] |
| `linear_13` | `frozen_tree` | 0.66 | [-0.49, 1.86] |
| `linear_13` | `monthly_tree` | -0.05 | [-0.98, 0.94] |
| `frozen_tree_plus_13` | `frozen_tree` | 1.82 | [0.80, 3.01] |
| `frozen_tree_plus_13` | `monthly_tree` | 1.12 | [0.23, 2.08] |
| `frozen_tree_plus_13` | `linear_13` | 1.17 | [0.39, 1.99] |
| `monthly_tree_plus_13` | `monthly_tree` | 1.37 | [0.64, 2.20] |
| `monthly_tree_plus_13` | `monthly_tree_with_13_features` | 0.62 | [-0.25, 1.55] |
| `monthly_tree_with_13_features` | `monthly_tree` | 0.75 | [0.19, 1.31] |
| `monthly_tree` | `frozen_tree` | 0.71 | [0.27, 1.19] |
| `monthly_tree_plus_13` | `linear_13` | 1.42 | [0.76, 2.11] |

### 2025 (extended, seen before, not in any verdict)

365 days, 96,360 zone-hours.

| Arm | MAE (MW) | Mean signed error at forecast peak (MW) | CPU seconds (single-year fresh start, s) |
| --- | ---: | ---: | ---: |
| `operator` | 59.424 | -39.84 | unmeasured |
| `bias_7d` | 47.963 | -5.49 | unmeasured |
| `frozen_tree` | 47.137 | 2.95 | 2.08 |
| `monthly_tree` | 46.388 | 1.79 | 22.19 |
| `linear_13` | 46.087 | 0.06 | 7.30 |
| `monthly_tree_plus_13` | 45.430 | 2.56 | 41.48 |
| `monthly_tree_with_13_features` | 46.094 | 2.72 | 52.80 |
| `frozen_tree_plus_13` | 45.552 | 2.99 | 7.77 |

| Candidate | Control | Gain (%) | 95% interval (%) |
| --- | --- | ---: | ---: |
| `linear_13` | `operator` | 22.44 | [17.91, 26.94] |
| `linear_13` | `bias_7d` | 3.91 | [2.30, 5.57] |
| `linear_13` | `frozen_tree` | 2.23 | [0.43, 4.12] |
| `linear_13` | `monthly_tree` | 0.65 | [-1.01, 2.37] |
| `frozen_tree_plus_13` | `frozen_tree` | 3.36 | [2.16, 4.68] |
| `frozen_tree_plus_13` | `monthly_tree` | 1.80 | [0.74, 2.99] |
| `frozen_tree_plus_13` | `linear_13` | 1.16 | [-0.03, 2.38] |
| `monthly_tree_plus_13` | `monthly_tree` | 2.07 | [1.10, 3.14] |
| `monthly_tree_plus_13` | `monthly_tree_with_13_features` | 1.44 | [0.48, 2.55] |
| `monthly_tree_with_13_features` | `monthly_tree` | 0.63 | [0.02, 1.29] |
| `monthly_tree` | `frozen_tree` | 1.59 | [0.97, 2.29] |
| `monthly_tree_plus_13` | `linear_13` | 1.43 | [0.25, 2.66] |

### 2026 (extended, seen before, not in any verdict)

334 days, 88,176 zone-hours.

| Arm | MAE (MW) | Mean signed error at forecast peak (MW) | CPU seconds (single-year fresh start, s) |
| --- | ---: | ---: | ---: |
| `operator` | 60.241 | -32.53 | unmeasured |
| `bias_7d` | 52.951 | -3.30 | unmeasured |
| `frozen_tree` | 50.254 | 8.62 | 2.30 |
| `monthly_tree` | 49.996 | 7.63 | 26.20 |
| `linear_13` | 49.561 | -1.41 | 7.27 |
| `monthly_tree_plus_13` | 49.423 | 3.84 | 52.64 |
| `monthly_tree_with_13_features` | 49.652 | 5.49 | 50.06 |
| `frozen_tree_plus_13` | 49.624 | 3.29 | 8.88 |

| Candidate | Control | Gain (%) | 95% interval (%) |
| --- | --- | ---: | ---: |
| `linear_13` | `operator` | 17.73 | [14.61, 21.08] |
| `linear_13` | `bias_7d` | 6.40 | [5.05, 7.79] |
| `linear_13` | `frozen_tree` | 1.38 | [-0.19, 3.01] |
| `linear_13` | `monthly_tree` | 0.87 | [-0.71, 2.52] |
| `frozen_tree_plus_13` | `frozen_tree` | 1.25 | [0.30, 2.26] |
| `frozen_tree_plus_13` | `monthly_tree` | 0.74 | [-0.28, 1.81] |
| `frozen_tree_plus_13` | `linear_13` | -0.13 | [-1.33, 1.02] |
| `monthly_tree_plus_13` | `monthly_tree` | 1.15 | [0.34, 1.99] |
| `monthly_tree_plus_13` | `monthly_tree_with_13_features` | 0.46 | [-0.25, 1.23] |
| `monthly_tree_with_13_features` | `monthly_tree` | 0.69 | [0.04, 1.34] |
| `monthly_tree` | `frozen_tree` | 0.51 | [0.23, 0.82] |
| `monthly_tree_plus_13` | `linear_13` | 0.28 | [-0.96, 1.45] |

Yearly CPU figures are fresh starts for that year alone. The pooled figure is one back-to-back run that pays each base-model year once, so the add-on rows do not add up across years.

## The feature control

The feature control is `monthly_tree_with_13_features`: the same monthly tree with the 13 memory columns added as inputs. Pooled, it gained 1.10% over the monthly tree, interval [0.62, 1.59], which lies entirely above zero.
The add-on on the monthly tree gained -0.25% over that feature control, interval [-0.80, 0.28], which includes zero.

The protocol expected the correction to catch drift that starts between refits, by zone and hour of day. If a tree given the same memory does as well, the gain comes from the fresh information and not from the add-on form. Here the feature control already beats the monthly tree, so the recent errors carry signal. The add-on does not separate from that control: its point estimate is below zero and its interval includes zero. These intervals do not show that the add-on form adds anything beyond the features, and do not show that it adds nothing. They are consistent with the features explaining the gain.

## Sensitivity: delay of one day

Every release moved one day later, including training. These verdicts are computed on the delay-1 numbers and change no primary verdict.

| Claim | Delay-1 status | Same as delay 0? |
| --- | --- | --- |
| claim_1 | `not_proved` | yes |
| claim_1_tree_variant | `passed` | yes |
| claim_2 | `passed` | no |

- 13-weight CPU win NOT proved.
- Frozen tree plus 13 weights CPU win passed the preregistered test on 2022-2024.
- Add-on win on top of monthly trees passed the preregistered test on 2022-2024.

Claim 2 does not match. At delay 1 its 2023 gain is 0.005%, only just above zero, so the across-year rule passes there and fails at delay 0. The primary verdict for claim 2 stays `not_proved`.

## Deviations from protocol

After the initial run, `summarize_scope` was fixed to reject NaN and infinite values in `delay_days`. The saved loss rows contain only finite delay values, and recomputing their summaries gives the same scores and verdicts.

## Limits

- One grid: one operator's archives in one market, three unseen years.
- ZIP entry times stand in for availability. They are not a record of when a forecast was visible.
- 2025 and 2026 were seen before in the reference study.
- CPU was timed once per delay, on one machine, single-threaded. Timings carry run-to-run noise.
- Two candidates were tested for claim 1, `linear_13` as primary and `frozen_tree_plus_13` as secondary, without a multiplicity adjustment.

Disclosure, copied from the protocol:

> Before the protocol was fixed, the Lead downloaded the 2019-2026 archives, checked completeness, format and timestamps, and ran the reference feature builder over them to count usable days and time one tree fit. No forecast error, loss or score for any year was printed or viewed. 2025 and 2026 scores had been seen earlier in the reference study; 2022-2024 scores had never been computed.

## The independent audit lane

A second, independent route to the same answer uses `protocol-audit.md`, `audit.py`, `audit_check.py`, `AUDIT.md`, and its own result files `results/nyiso-multiyear-audit.json` and `results/nyiso-multiyear-audit-losses.csv.gz`. The audit imports none of this lane's code, reads its own copies of the archives, and measures no CPU. The lanes are merged, and `check.py` requires their agreement test to pass. All 190 archive hashes and all accuracy verdict booleans match; the maximum yearly MAE relative difference is 1.395e-05, pooled gain difference 0.000559 percentage points, and pooled interval endpoint difference 0.000963 percentage points. [AUDIT.md](AUDIT.md) gives the full comparison.

## Cost against the most accurate tested model

The yearly tree plus 13 weights used 12.33 CPU seconds versus 42.48 for plain monthly refits, a 71.0% saving. Its 95% interval for the MAE reduction ran from −0.27% to +0.74%, clearing the prespecified −0.5% floor. It was a secondary candidate with no adjustment for testing two candidates.

Monthly LightGBM trained with the 13 memory features scored best. Against that model the yearly hybrid used 87.4% less CPU (12.33 vs 97.88 seconds) and had **0.87% higher MAE** (95% interval 0.28% to 1.49% higher). We chose this comparison after seeing scores. It does not establish the same accuracy margin. Timing covers model work on one machine and excludes shared data preparation. The independent audit checks accuracy only.

Run `python stronger_comparison.py` for the [post-hoc comparison](results/stronger-comparison.json). It uses the same 10,000 paired seven-day block draws on both implementations' saved losses. The original verdict is unchanged.

## Reproduce and check

Run from this directory, after installing the repository with its dev extras:

```sh
python run.py --cache ~/.cache/rma-forecast/nyiso-multiyear
python check.py
```

`run.py` fetches any missing archive into the cache, checks every SHA-256 against `sources.json`, and rewrites both result files. `check.py` makes no downloads. It recomputes summaries and verdicts from the committed losses, checks the scope tables and primary verdict statements, and checks agreement with the audit lane.
