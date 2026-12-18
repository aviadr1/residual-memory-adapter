# Preregistration: multi-year NYISO replication of the 13-weight correction

This file is the protocol. It is written and committed, together with `sources.json`, before any forecast error, loss or score for a day in 2022 or later has been computed from real archives. It is never edited after the first real run; the results files pin its SHA-256 (`protocol_sha256`, computed on the text with CRLF replaced by LF). Where this text and the reference code disagree, the reference code is what runs (see "Which text rules"). Every term below is a rule, not a suggestion.

## 1. Question and the two claims

Earlier, on 2025-2026 NYISO data only, a 13-number linear correction of the operator's day-ahead zonal load forecast (re-read each day from the last 7, 28 and 91 days of errors) looked cheaper than monthly tree refits at similar accuracy, and an add-on of the same kind on top of a monthly tree looked useful. That evidence came from a single year of design and test. This study asks whether it holds on three years nobody has scored, 2022-2024, with 2025-2026 reported alongside.

- **Claim 1 (less CPU than monthly refits at matching accuracy).** The 13-weight correction `linear_13` (primary candidate; verdict key `claim_1`) uses at most half the CPU of the monthly tree, is not worse than the monthly tree by more than 0.5 percent, beats the yearly frozen tree, and does so with the right sign in each of 2022, 2023 and 2024. `frozen_tree_plus_13` is a secondary candidate for the same claim (key `claim_1_tree_variant`), not adjusted for testing two.
- **Claim 2 (add-on on top of monthly refits).** `monthly_tree_plus_13` (key `claim_2`) beats the monthly tree alone, with a pooled interval that excludes zero and the right sign in each of 2022, 2023 and 2024.

All outcomes are equally acceptable: `passed`, `not_proved`, `refuted`. A pass is evidence on one grid over three years, never called a proof. No wording stronger than the result files support.

## 2. Disclosure

Before the protocol was fixed, the Lead downloaded the 2019-2026 archives, checked completeness, format and timestamps, and ran the reference feature builder over them to count usable days and time one tree fit. No forecast error, loss or score for any year was printed or viewed. 2025 and 2026 scores had been seen earlier in the reference study; 2022-2024 scores had never been computed.

## 3. Data window and the role of each year

Source: NYISO public monthly archives `YYYYMM01isolf_csv.zip` (operator load forecasts) and `YYYYMM01palIntegrated_csv.zip` (integrated actual load), every month 2019-01 through 2026-11: 190 files, 2,891 contiguous days (2019-01-01 to 2026-11-30) in both products. Their SHA-256 digests are pinned in `sources.json` (190 entries; the 70 names also pinned by the reference study carry identical digests). Raw archives are never committed.

| Years | Role |
|---|---|
| 2019, 2020 | training data only, never scored |
| 2021 | run only to supply last year's issued base forecasts for 2022; never scored |
| 2022, 2023, 2024 | primary scored years, never scored before; they alone decide the verdicts |
| 2025, 2026 | extended scored years, seen before in the reference study; reported in the same tables, never enter a verdict. 2026 ends on 2026-11-30 |

## 4. Clock

- A day is its local midnight. `cutoff(d) = d - 14 hours` (10:00 the day before).
- Forecast file for start day k is ZIP member `YYYYMMDDisolf.csv`; its time is the member's ZIP modification time, read as a naive local datetime. Actuals for day k are member `YYYYMMDDpalIntegrated.csv`.
- `release(k) = max(k + 1 day, actuals member time of k) + delay_days days`, with `delay_days` 0 (primary) or 1 (sensitivity; applies to every day, training included).
- Day k is usable for target d only if `release(k) < cutoff(d)`, strictly.

## 5. Vintages, rows and features

**Vintages.** For target d look at start days d, d-1, ..., d-6 in that order; keep those whose file time is strictly before `cutoff(d)` and that contain at least one row whose `Time Stamp` starts with d as `MM/DD/YYYY`; stop at two. Latest is the first, prior is the second, or the latest again if there is only one. None is an error. A fallback date is a d whose latest vintage is not start day d.

**Rows.** Zones are the 11 forecast columns other than `Time Stamp` and `NYISO`, sorted as Python strings (`Capitl, Centrl, Dunwod, Genese, Hud Vl, Longil, Mhk Vl, Millwd, N.Y.C., North, West`), index 0-10; actuals match on `Name == zone.upper()`. A day's rows are hour-major in forecast file order (23, 24 or 25 hours), zone-minor. A repeated hour matches actuals by occurrence in file order (actuals `Time Zone` EDT then EST). Every actual row of the day must be used exactly once.

**The 10 features** (stored as float32):

0. zone index
1. hour 0-23
2. weekday of d (Monday 0)
3. month of d
4. latest zone forecast MW
5. latest minus prior zone forecast
6. latest statewide `NYISO` forecast for that hour
7. mean of the latest zone forecast over the day's hours
8. maximum of the latest zone forecast over the day's hours
9. `bias_7d`: mean over the 7 most recent usable days (by date) of each day's zone-mean error, zeros if none

**Target.** `y = actual - latest zone forecast` (float64). Every arm predicts a correction c added to the operator forecast; its error is `c - y`. The peak hour of d is the first position of the maximum latest statewide forecast; `peak_bias` is the mean over the 11 zones of `c - y` at that position.

Features are built once per delay over all days 2019-01-01 to 2026-11-30.

## 6. The 13 memory features and the weight fit

For a target day d, a value series v (y, or an arm's issued residual) and a set H of candidate history days: history is the last 91 days by date in H with `release < cutoff(d)`. Each history day gives a 24 x 11 profile by local hour; on a 25-hour day the hour-1 slot is the mean of its two observations; on a 23-hour day the hour-2 slot is missing and ignored. 13 columns:

- column 0: feature 5 of the target row (always the vintage difference of the operator forecasts, also when v is a residual);
- then for the windows 7, 28 and 91 (the last that many history days), four columns each in this order: mean over all days and hours for the row's zone; mean over days for the row's hour and zone; median over all days and hours for the zone; median over days for the hour and zone.

**Weights.** Minimise the mean over rows of `sqrt((z.w - t)^2 + 1)` starting from zero, no intercept, no penalty (reference: scipy L-BFGS-B with defaults and the analytic gradient). A run that does not converge stops with an error; there is no fallback. A non-finite memory feature in a linear fit is an error.

## 7. Trees

LightGBM, `objective='regression_l1', learning_rate=0.05, num_leaves=31, num_threads=1, deterministic=True, force_col_wise=True, verbosity=-1, seed=42`, column 0 categorical, 100 rounds, prediction with one thread. No tuning.

## 8. Test years and the eight arms

For test year Y: S = Y-01-01, window start W(Y) = (Y-2)-01-01, test days = all days of Y in the data. A tree fitted on day f of year Y trains on every day k with `W(Y) <= k` and `release(k) < cutoff(f)`, rows in date order. (The reference 2026 design moved to each year: two preceding calendar years plus the year to date.)

The arms, in this order (`ARMS`):

1. `operator`: c = 0.
2. `bias_7d`: c = feature 9.
3. `frozen_tree`: one tree fitted on S, used all year.
4. `monthly_tree`: refitted on every test day whose day-of-month is 1 (S included).
5. `linear_13`: Z(d) = memory features with v = y and H = all days. One weight vector fitted on days k of year Y-1 with `release(k) < cutoff(S)`, target y. c = Z(d).w. No tuning.
6. `monthly_tree_plus_13` (add-on on the monthly tree): base b(k) is the `monthly_tree` forecast issued on day k under year(k)'s own protocol, for k in years Y-1 and Y. r(k) = y - b(k). R(d) = memory features with v = r and H = the days of years Y-1 and Y. Weights fitted on days k of year Y-1 with `release(k) < cutoff(S)` that already have at least 91 days of year Y-1 released before `cutoff(k)`, target r(k). c(d) = b(d) + R(d).v. Everything the weights see was issued out of sample and released before the fit.
7. `monthly_tree_with_13_features` (feature control): the monthly tree of arm 4, same schedule and training days, with the 13 columns Z(k) appended to the 10 features (23 columns, float32).
8. `frozen_tree_plus_13`: as arm 6 with base = the `frozen_tree` forecast issued under year(k)'s protocol.

Arms 6 and 8 need base forecasts of year Y-1, so 2021 is run (never scored) to supply them for 2022, and 2019 data is needed for the 2021 trees.

## 9. CPU rule

CPU is `time.process_time()` inside `threadpool_limits(limits=1)`, one thread everywhere. Shared loading and the 10-feature build are excluded for all arms. Six components are timed per year, each as one block:

- `frozen_tree`
- `monthly_tree`
- `monthly_tree_with_13_features` (its memory features included)
- `linear_13` (memory features for fit and test days, the fit, applying)
- `addon_on_monthly_tree` and `addon_on_frozen_tree` (residual memory features for fit and test days, the fit, applying; base forecasts excluded)

Nothing is cached across arms or years where it would hide cost. `operator` and `bias_7d` have no CPU figure. Two figures are derived, and they are deliberately not the same thing:

- **Single-year figure for year Y** (a fresh start for that year alone): the four plain model arms are their component; `monthly_tree_plus_13 = monthly_tree[Y] + monthly_tree[Y-1] + addon_on_monthly_tree[Y]`; `frozen_tree_plus_13 = frozen_tree[Y] + frozen_tree[Y-1] + addon_on_frozen_tree[Y]`. Reported in the per-year tables; **never used in a verdict. Single-year figures decide nothing.**
- **Pooled 2022-2024 figure** (one back-to-back run of the three years from a fresh start, each base-model year paid exactly once): plain arms are the sum of their three yearly components; `monthly_tree_plus_13 = monthly_tree[2021] + monthly_tree[2022] + monthly_tree[2023] + monthly_tree[2024] + addon_on_monthly_tree[2022] + addon_on_monthly_tree[2023] + addon_on_monthly_tree[2024]`, and `frozen_tree_plus_13` the same with the frozen components. That is four base-model years, not six: for the add-on arms the pooled figure is smaller than the sum of the three single-year figures by the 2022 and 2023 base components.

**Every verdict uses the pooled back-to-back 2022-2024 figure that pays each base-model year once.**

## 10. Scoring

- Daily loss per arm is the sum of absolute errors over the day's zone-hours (`sae`) with count `n`. MAE of a scope = sum sae / sum n. `gain_pct` of candidate A against control B = `100 * (1 - MAE_A / MAE_B)`.
- 95% interval: `paired_interval(daily_sae_B, daily_sae_A, block=7, squared=False)` from the reference `replay.py`, over the scope's days in date order. Draw scheme: `starts = numpy.random.default_rng(42).integers(n, size=(10000, ceil(n/7)))`; indices `(starts[:, :, None] + arange(7)).reshape(10000, -1)[:, :n] % n`; statistic per draw `100 * (1 - sum A / sum B)` over those indices; interval = the 0.025 and 0.975 quantiles (numpy default linear interpolation).
- Scopes: each scored year (2022-2026), and `pooled_2022_2024` (the 1,096 days 2022-01-01 to 2024-12-31 as one series).

**CONTRASTS**, as (candidate, control), in this order:

1. (linear_13, operator)
2. (linear_13, bias_7d)
3. (linear_13, frozen_tree)
4. (linear_13, monthly_tree)
5. (frozen_tree_plus_13, frozen_tree)
6. (frozen_tree_plus_13, monthly_tree)
7. (frozen_tree_plus_13, linear_13)
8. (monthly_tree_plus_13, monthly_tree)
9. (monthly_tree_plus_13, monthly_tree_with_13_features)
10. (monthly_tree_with_13_features, monthly_tree)
11. (monthly_tree, frozen_tree)
12. (monthly_tree_plus_13, linear_13)

## 11. Verdict rules

Verdicts use only the pooled 2022-2024 scope (its intervals and its pooled, back-to-back CPU) plus the per-year point gains of 2022, 2023, 2024. Write lo, hi for the pooled interval of a contrast and g_Y for a year's `gain_pct`. Thresholds: CPU ratio 0.5; non-inferiority margin -0.5 percent.

**Claim 1**, for candidate c = `linear_13` (key `claim_1`) and c = `frozen_tree_plus_13` (key `claim_1_tree_variant`):

- `cpu_ratio` = pooled CPU of c / pooled CPU of `monthly_tree`; `cpu_ok` = cpu_ratio <= 0.5
- `noninferior_to_monthly_tree` = lo(c, monthly_tree) >= -0.5
- `superior_to_monthly_tree` = lo(c, monthly_tree) > 0
- `beats_frozen_tree` = lo(c, frozen_tree) > 0
- `consistent_across_years` = for every Y in 2022, 2023, 2024: g_Y(c, monthly_tree) >= -0.5 and g_Y(c, frozen_tree) > 0
- `frozen_tree_cheaper_at_similar_accuracy` = pooled CPU of frozen_tree < pooled CPU of c, and lo(c, frozen_tree) <= 0
- `status`: `passed` if cpu_ok, noninferior_to_monthly_tree, beats_frozen_tree and consistent_across_years all hold; otherwise `refuted` if cpu_ok is false, or hi(c, monthly_tree) < -0.5, or hi(c, frozen_tree) < 0; otherwise `not_proved`.
- `statement`, with prefix P = `13-weight CPU win` for claim_1 and `Frozen tree plus 13 weights CPU win` for the variant:
  - passed: `P passed the preregistered test on 2022-2024.`
  - refuted: `P refuted.`
  - not_proved with the frozen flag true: `P NOT proved (frozen tree is cheaper at similar accuracy).`
  - not_proved otherwise: `P NOT proved.`

**Claim 2**, key `claim_2`, c = `monthly_tree_plus_13`:

- `beats_monthly_tree` = lo(c, monthly_tree) > 0
- `consistent_across_years` = g_Y(c, monthly_tree) > 0 in each of 2022, 2023, 2024
- `beats_feature_control` = lo(c, monthly_tree_with_13_features) > 0 (reported, not a condition)
- `feature_control_beats_monthly_tree` = lo(monthly_tree_with_13_features, monthly_tree) > 0 (reported, not a condition)
- `status`: `passed` if beats_monthly_tree and consistent_across_years; otherwise `refuted` if hi(c, monthly_tree) < 0; otherwise `not_proved`.
- `statement`:
  - passed: `Add-on win on top of monthly trees passed the preregistered test on 2022-2024.`
  - refuted: `Add-on win on top of monthly trees refuted.`
  - not proved: `Add-on win on top of monthly trees NOT proved.`

Statement strings use the ASCII hyphen. 2025 and 2026 are reported in the same tables and never enter a verdict.

**Delay-1 sensitivity.** The whole study is run a second time with `delay_days = 1` (every day's release is one day later, training days included), and the same verdicts are computed on its own numbers. It is a sensitivity report and changes no primary verdict. `robust_to_delay` for a claim is true when the two delays give the same status.

## 12. Readings the Lead chose where the goal left a choice

These are stated before the run so they can be questioned.

1. **What the 13-number correction is expected to do that a yearly or monthly model cannot** (the user was asked and did not answer; this is the reading taken): it re-reads the last 7, 28 and 91 days of errors every day, by zone and by hour of day, so it can follow a drift that starts between refits, while a yearly tree never moves and a monthly tree moves once a month and sees only a seven-day zone average. That is why arm 6 feeds the add-on the base model's own recent issued errors, and why arm 7 exists: if a tree given the same memory does as well, the benefit is the fresh information and not the add-on form.
   - *What the correction is expected to catch:* drift that starts between refits, per zone and hour of day.
   - *If the other likely answer is the true one* (the correction is only cheaper and not better): claim 2 is expected to come out `not_proved` and only claim 1 matters; arms and rules stay as they are.
   - *If the user instead holds that the add-on form itself must be the source of the gain:* beating the feature control (`beats_feature_control`) would have to become a condition for passing claim 2 instead of a reported comparison. That would be a protocol change and must be made before the run; it is not made here.
2. Trees train on the two preceding calendar years plus the year to date, as in the reference 2026 run, which needs data from 2019.
3. The add-on learns from the base model's own issued errors of the previous year, not from operator errors.
4. Add-on CPU for the verdict is one back-to-back run of 2022-2024 from a fresh start, which pays once for re-creating the 2021 base forecasts; single-year fresh-start figures are shown but decide nothing.
5. A pass also needs the right sign in each of the three years, because the user ruled that one big win must not carry a result.
6. `linear_13` is the primary candidate for claim 1 and `frozen_tree_plus_13` a secondary one, not adjusted for testing two.
7. The positive status word is `passed`, not `proved`.

## 13. Which text rules, and the independent audit

- The main lane runs the reference functions by import, unchanged: `cutoff`, `features`, `vintages`, `align`, `fit` from `benchmarks/add-on/grid-load-nyiso/nyiso.py`; `memory_features`, `weights` from `nyiso_transfer.py`; `paired_interval` from `benchmarks/add-on/common/replay.py`. **Where this text and the reference code disagree, the reference code is what runs.**
- An independent audit (`protocol-audit.md`, separate code in `audit.py`, which imports nothing from the reference study, `common/`, or the main lane's modules) rebuilds all eight arms, both delays and all five scored years from this text as a day-by-day as-of simulation, with its own solver and its own bootstrap using the same draw scheme. It measures no CPU. It must agree with the main lane within these tolerances:
  - the 190 archive digests equal `sources.json`;
  - same (delay, date, arm) rows with equal `n`;
  - per-day `sae` within relative 1e-9 for `operator` and 1e-5 for `bias_7d`;
  - per-year MAE within relative 1e-3 for `linear_13` and 5e-3 for each of the five tree-based arms;
  - pooled `gain_pct` within 0.05 points for (linear_13, operator) and (linear_13, bias_7d), within 0.5 points for the other ten contrasts;
  - pooled interval ends within 0.6 points;
  - every accuracy boolean in the verdicts equal to the main file's, for both delays.
- A disagreement is a finding to report and resolve, never to hide by loosening a tolerance.

### Known differences between text and reference code

Found by reading `nyiso.py`, `nyiso_transfer.py` and `replay.py` before writing. The code's behaviour is what runs.

1. The reference raises `ValueError` in cases the text is silent on: latest and prior vintages whose `Time Stamp` lists differ ("Unmatched vintages"), a day that is not 23, 24 or 25 hours or has unmatched timestamps, and a repeated actual hour whose `Time Zone` order is not EDT then EST.
2. `fit` in the reference defaults to `threads=2`; this study always uses `threads=1` (`nyiso.fit(x, y, threads=1)`), as the text says.
3. The reference `memory_features(x, y, rows, release, day)` takes history from every day in `rows` and reads values from `y`. For the add-on arms the main lane supplies the residual series as `y` and a `rows` restricted to the days of years Y-1 and Y; for `linear_13` it supplies all days. Column 0 is always `x[:, 5]` of the target row, as the text says.
4. The reference `weights` stops with `RuntimeError` on non-convergence; the text says "an error". The engine's own `ValueError` for a non-finite memory feature is not in the reference.
5. `paired_interval` returns `np.quantile` with numpy's default linear interpolation, which the text does not name; stated here.

## 14. Status of this protocol

This is a local protocol, committed to this repository before any 2022-or-later score exists. It is not registered with any outside registry. `protocol.md` and `sources.json` are committed together in one commit that contains no results. After the first real run nothing in the protocol, arms, features, hyperparameters, thresholds or code logic changes because of a score. A genuine bug found later is fixed, everything is rerun, and the change is listed under `Deviations from protocol` in the README with what changed and why. This file is never edited after the first real run.
