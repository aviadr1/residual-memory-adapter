# Independent NYISO audit

The audit preregistration was committed as `0a9006d3786312346d76a881df23007c682ad4e3` before this run. Git history and the worktree showed no audit result files at preflight. The offline audit suite passed seven tests and skipped the two that require result files.

`audit.py` independently rebuilt the day-by-day visibility clock, archive parsing, forecast vintage selection, actuals alignment, and all features and model schedules for the eight arms. It fits the 13 weights with a damped Newton solver and independently computes daily losses, pooled and yearly MAE, paired bootstrap intervals, and the accuracy booleans. It shares the written protocol, the LightGBM library, and the NYISO archives with the main run. This run used the separate audit cache, which already held all 190 archives, and recorded their SHA-256 digests.

The audit measures no compute time. The CPU part of claim 1 and its frozen-tree variant rests on the main run alone.

## Pooled accuracy for 2022–2024

The primary delay is 0 days. Delay 1 is a sensitivity analysis. MAEs, gains, interval endpoints, and accuracy booleans come from [the audit JSON](results/nyiso-multiyear-audit.json). Pooled MAEs, gains, and interval endpoints are rounded to six decimal places.

| Arm | Delay 0 MAE (MW) | Delay 1 MAE (MW) |
| --- | ---: | ---: |
| `operator` | 54.996764 | 54.996764 |
| `bias_7d` | 44.798580 | 45.274477 |
| `frozen_tree` | 42.689272 | 42.692270 |
| `monthly_tree` | 42.072001 | 42.190527 |
| `linear_13` | 42.031078 | 42.155806 |
| `monthly_tree_plus_13` | 41.712673 | 41.780661 |
| `monthly_tree_with_13_features` | 41.609566 | 41.721174 |
| `frozen_tree_plus_13` | 41.972816 | 41.960218 |

Positive gain means the candidate had lower MAE than the control. Intervals are the preregistered paired 95% intervals, in the same percentage units as the gain.

| Candidate | Control | Delay 0 gain (%) | Delay 0 95% interval | Delay 1 gain (%) | Delay 1 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| `linear_13` | `operator` | 23.575362 | [21.764431, 25.391930] | 23.348570 | [21.550303, 25.160720] |
| `linear_13` | `bias_7d` | 6.177654 | [4.986764, 7.396917] | 6.888365 | [5.636733, 8.223275] |
| `linear_13` | `frozen_tree` | 1.541823 | [0.633102, 2.459132] | 1.256583 | [0.326881, 2.187085] |
| `linear_13` | `monthly_tree` | 0.097268 | [-0.669643, 0.872920] | 0.082295 | [-0.730930, 0.878940] |
| `frozen_tree_plus_13` | `frozen_tree` | 1.678303 | [1.108487, 2.257483] | 1.714718 | [1.145818, 2.281586] |
| `frozen_tree_plus_13` | `monthly_tree` | 0.235750 | [-0.271385, 0.740158] | 0.545879 | [0.031084, 1.049198] |
| `frozen_tree_plus_13` | `linear_13` | 0.138617 | [-0.510156, 0.771737] | 0.463966 | [-0.157515, 1.095059] |
| `monthly_tree_plus_13` | `monthly_tree` | 0.854079 | [0.421167, 1.290479] | 0.971465 | [0.523536, 1.417821] |
| `monthly_tree_plus_13` | `monthly_tree_with_13_features` | -0.247797 | [-0.795002, 0.279778] | -0.142582 | [-0.606035, 0.316123] |
| `monthly_tree_plus_13` | `linear_13` | 0.757548 | [0.138398, 1.356735] | 0.889901 | [0.291221, 1.501247] |
| `monthly_tree_with_13_features` | `monthly_tree` | 1.099152 | [0.615992, 1.594622] | 1.112461 | [0.637840, 1.589124] |
| `monthly_tree` | `frozen_tree` | 1.445962 | [1.091262, 1.817779] | 1.175254 | [0.856791, 1.512147] |

## Accuracy rules

A value of true means the corresponding accuracy rule passed.

| Claim | Accuracy rule | Delay 0 | Delay 1 |
| --- | --- | --- | --- |
| `claim_1` | `noninferior_to_monthly_tree` | false | false |
| `claim_1` | `superior_to_monthly_tree` | false | false |
| `claim_1` | `beats_frozen_tree` | true | true |
| `claim_1` | `consistent_across_years` | true | true |
| `claim_1_tree_variant` | `noninferior_to_monthly_tree` | true | true |
| `claim_1_tree_variant` | `superior_to_monthly_tree` | false | true |
| `claim_1_tree_variant` | `beats_frozen_tree` | true | true |
| `claim_1_tree_variant` | `consistent_across_years` | true | true |
| `claim_2` | `beats_monthly_tree` | true | true |
| `claim_2` | `consistent_across_years` | false | true |
| `claim_2` | `beats_feature_control` | false | false |
| `claim_2` | `feature_control_beats_monthly_tree` | true | true |

The linear arm failed the noninferiority rule against monthly trees at both delays. The frozen-tree variant passed the noninferiority, frozen-tree improvement, and across-year consistency rules at both delays. For the primary delay, the monthly add-on passed the pooled improvement rule and failed the across-year consistency rule. It passed both rules with the one-day delay.

## Reference anchors

Delay-0 MAEs for 2026 were compared with [the reference JSON](../grid-load-nyiso/results/nyiso-2026-results.json).

| Arm | Audit MAE (MW) | Reference MAE (MW) |
| --- | ---: | ---: |
| operator | 60.240550112 | 60.240550112 |
| bias_7d | 52.950952739 | 52.950952739 |
| linear_13 | 49.560899241 | 49.560841332 |
| frozen_tree | 50.253809396 | 50.211813795 |
| monthly_tree | 49.995655943 | 50.014688338 |

The operator and seven-day bias agree to four decimals. The frozen and monthly trees differ by 0.084% and 0.038%, respectively, both within the 1% tolerance.

The linear arm is 0.000057909 MW higher than the reference, rounding to 49.5609 MW versus 49.5608 MW. A diagnostic restricted to this anchor held the audit features and targets fixed and replaced the Newton fit with the reference optimizer, SciPy L-BFGS-B with default settings. That yielded 49.560840709 MW, within 0.000000624 MW of the published reference. L-BFGS-B stopped on relative objective reduction with a gradient infinity norm of about 0.000789, while the audit's Newton fit reached about 4e-15. The different stopping criteria account for the four-decimal rounding discrepancy. The audit result uses the Newton fit committed before the run.

Both delays have 365, 365, 366, 365, and 334 scored days in 2022 through 2026, respectively. The [loss file](results/nyiso-multiyear-audit-losses.csv.gz) has 28,720 rows. All 48 archive hashes pinned in [the 2024–2025 manifest](../grid-load-nyiso/nyiso-sources.json) and all 22 pinned in [the 2026 manifest](../grid-load-nyiso/nyiso-2026-sources.json) match the corresponding audit hashes.

## Deviations from protocol

The first full run completed and produced both audit files. No fixes were made, and the diagnostic did not write or replace either result file.

## Agreement with the main run

The audit completeness and [agreement tests](audit_check.py) pass with both lanes merged. All 190 archive SHA-256 digests match. The maximum daily SAE relative difference is 0 for `operator`, `bias_7d`, `frozen_tree`, `monthly_tree`, and `monthly_tree_with_13_features`. Across all years and both delays, the maximum yearly MAE relative difference is 1.395e-05 (`linear_13`, delay 1, 2026). Across pooled contrasts and both delays, the maximum gain difference is 0.000559 percentage points and the maximum 95% interval endpoint difference is 0.000963 percentage points. All accuracy verdict booleans match. There are no agreement failures.
