# New York and Chicago 311 service-request replication protocol

**Status:** Local protocol (written and committed before any city score is computed; not externally preregistered).

Task label: `days from filing to administrative closure of city service requests, capped at 30, one record per filing; not a marketplace replication`

Any change to this file after the first score voids the run: `civic_replay.py` stores the SHA-256 of this file (with CRLF turned into LF) with every unit when scoring begins, and `summarize` refuses to run on a mismatch.

## Hypothesis

What the daily adjustment is believed to catch that a monthly model given today's waiting counts misses:

(a) The monthly model learned what a given backlog means only from requests filed more than 30 days before its last refit, so it cannot know whether the same backlog is being cleared faster or slower now.

(b) Counts are levels, while the adjustment measures a rate against expectation: yesterday's closures compared with how many the model's own forecasts implied for every open request at its present age.

(c) It moves every day inside the month.

If that is right, arm 6 (`arm6_strong_regional`) beats arm 5 (`arm5_strong`) mainly in months where arm 5's bias is large and arm 6 shrinks it. Falsifier: if arm 6 does not beat arm 5, or its gain is unrelated to arm 5's bias, the belief is wrong and the counts alone carry the information.

Hypothesis read-out per calendar month `m` (sums over days and seeds): `absbias_m = |sum bias / sum n|` of `arm5_strong`; `gain_m = 100 * (1 - sqrt(sse_arm6_m / sse_arm5_m))`. Reported: `months`, months where arm 6's `|bias|` is below arm 5's (`months_bias_smaller`), months with `gain_m > 0` (`months_gain_positive`), Spearman rank correlation of `absbias_m` with `gain_m` (`rank_corr_absbias_gain`), mean `gain_m` over the third (`ceil`) of months with the largest `absbias_m` (`gain_top_third_pct`), and mean `gain_m` over the rest (`gain_rest_pct`). This is a read-out, not a pass rule.

## Streams

Dates: `START=2022-01-01` and `STOP=2026-01-01`, with scored filings satisfying `START <= created < STOP` (1,461 days, 48 monthly refits); `FIRST=2021-01-01` (first filing kept); `FROZEN_END=2021-12-02` (`START` minus 30 days).

Three public city streams, all queried with `created_date >= '2021-01-01T00:00:00'` and `< '2026-01-01T00:00:00'`:

- `nyc_hpd` and `nyc_dep`: `https://data.cityofnewyork.us/resource/erm2-nwe9.csv` with `agency='HPD'` and `agency='DEP'`, columns `unique_key, created_date, closed_date, complaint_type, descriptor, location_type, incident_zip, incident_address, borough, community_board, open_data_channel_type, latitude, longitude`.
- `chicago_sanitation`: `https://data.cityofchicago.org/resource/v6vf-nfxy.csv` with `owner_department='Streets and Sanitation'`, columns `sr_number, sr_type, origin, created_date, closed_date, street_address, zip_code, ward, community_area, latitude, longitude, duplicate, parent_sr_number`.

Chicago rows flagged `duplicate` are kept (when the flag is set is unknown, so filtering on it could select on the outcome); `duplicate` and `parent_sr_number` are only counted, never inputs.

Download: one window per calendar month (60 months per stream), `count(*)` first, then all rows; fetched rows must equal the count, else up to 5 retries with back-off, else raise an error naming stream, month, and HTTP status. Raw files live in a local gzip cache per month (`~/.cache/rma-forecast/civic/<stream>/<YYYY-MM>.csv.gz`, never committed) plus a manifest recording the SHA-256 of each month's uncompressed bytes. Requests carry a generic client name, no personal details, and no app token.

## Filings and target

Rows whose `created_date` does not parse or lies outside `[FIRST, STOP)` are dropped. `created` is the filing time floored to the second.

Address key: New York uses `incident_address` together with `incident_zip`, and Chicago uses `street_address`; each is stripped, upper-cased, and has inner runs of whitespace collapsed to one space. Rows with the same `created` and the same address key form one filing when the address is non-empty; a row with an empty address is a filing by itself. The lead row is the row with the lowest key (`unique_key` compared as an integer, `sr_number` as a string). Filings are ordered by `(created, lead key)`.

If any row of the filing has no `closed_date`, or any row has `closed_date < created`, the filing is open; otherwise `closed` is the latest `closed_date`. `receipt = closed` if `closed < created + 30 days`, else `created + 30 days` (open filings included). The target is `y = (receipt - created) / 1 day`, in `[0, 30]` (with `bought = created` and `quote` all `NaN`).

Region: for New York, the lead row's `borough` upper-cased (`BRONX` 0, `BROOKLYN` 1, `MANHATTAN` 2, `QUEENS` 3, `STATEN ISLAND` 4, anything else 5; `n_regions=6`); for Chicago, the lead row's `ward` (integer `1..50` keeps its number, anything else 0; `n_regions=51`).

## Features

All features are known at filing only (`float64`). Text columns are stripped, upper-cased, and coded by the 0-based order of first appearance in the time-sorted filings so later rows never change earlier codes; every missing or non-numeric value is `-1.0`.

- New York (13): `complaint_type` code, `descriptor` code, `n_rows`, `location_type` code, `incident_zip` number, `borough` code, `community_board` code, `open_data_channel_type` code, `latitude`, `longitude`, `hour`, `weekday` (Monday 0), `month`.
- Chicago (11): `sr_type` code, `n_rows`, `origin` code, `zip_code` number, `ward` number, `community_area` number, `latitude`, `longitude`, `hour`, `weekday` (Monday 0), `month`.

Never an input: status, resolution text, any update or due date, `duplicate`, `parent_sr_number`, `closed_date`.

Waiting counts (six columns appended last to `x` for the strong arms: `open_all`, `closed7_all`, `filed7_all`, `open_region`, `closed7_region`, `filed7_region`): for row `i`, let `D_i` be midnight of its filing day; `open_all` = filings with `bought < D_i` and `receipt >= D_i`; `closed7_all` = filings with `D_i - 7d <= receipt < D_i` and `receipt < bought + 30d` (a timeout is not a closure); `filed7_all` = filings with `D_i - 7d <= bought < D_i`; the `_region` columns count only filings of the same region.

## Arms

Base model: monthly LightGBM (`replay.fit` unchanged), seeds `42, 43, 44`. Adapter: `PendingOrderAdapter` with locked settings `half_life=7.0`, `prior_global=50.0`, `prior_region=60.0`, `warmup_days=30`, 20 bins, 30-day cap. Forecasts are clipped to `[0, 30]`.

- `frozen`: one tree trained once on rows with `bought < frozen_end`.
- `arm0_frozen_regional`: `frozen` plus regional adapter.
- `arm1_plain`: monthly refit on the first scored day and on every 1st of a month on rows at least 30 days old.
- `arm2_bias`: `arm1_plain` plus rolling mature bias: `shift` = mean of `(y - issued plain forecast)` over rows with `bought` in `[day - (37+L)d, day - (30+L)d)` that already have an issued `arm1_plain` forecast (`0.0` if none), `forecast = clip(plain + shift, 0, 30)`.
- `arm3_global`: `arm1_plain` plus adapter with global speed only.
- `arm4_regional`: `arm1_plain` plus regional adapter.
- `arm5_strong`: `arm1_plain` trained and queried with the six counts appended.
- `arm6_strong_regional`: `arm5_strong` plus regional adapter with exposure rebuilt from arm 5's own forecasts.

Lagged labels carry `_lag1` / `_lag3`. The city run executes `stream` (3) x `seed` (`42, 43, 44`) x (the eight arms at lag 0, plus `arm1_plain` and `arm4_regional` at lag 1 and lag 3) = 108 units.

## Scoring

Daily loss files record `stream, date, seed, arm, n, sse, sae, bias` (sums over that day's rows of squared error, absolute error, and signed error `pred - y`; days without rows are absent for every arm).

Gain of candidate over control in percent is `100 * (1 - RMSE_cand / RMSE_ctrl)`, with `RMSE = sqrt(sum sse / sum n)` pooled over all scored rows and all three seeds; MAE gain is computed likewise from `sum sae / sum n`; `bias = sum bias / sum n`. The 95% interval is the paired circular 30-day block bootstrap `replay.paired_interval(control_daily, candidate_daily, block=30)` (10,000 draws, generator seed 42) on per-day sums added over the three seeds in date order (`squared=False` for MAE): with `n` days, `starts = np.random.default_rng(42).integers(n, size=(10000, ceil(n / 30)))`, `idx = (starts[:, :, None] + np.arange(30)).reshape(10000, -1)[:, :n] % n`, `ratio = cand[idx].sum(axis=1) / ctrl[idx].sum(axis=1)`, gain per draw `100 * (1 - sqrt(ratio))` (no square root for MAE), and interval `np.quantile(gain, [0.025, 0.975])`.

City pairs (candidate vs control): `arm4_regional` vs `arm1_plain`; `arm2_bias` vs `arm1_plain`; `arm3_global` vs `arm1_plain`; `arm4_regional` vs `arm2_bias`; `arm4_regional` vs `arm3_global`; `arm5_strong` vs `arm1_plain`; `arm4_regional` vs `arm5_strong`; `arm6_strong_regional` vs `arm5_strong`; `arm6_strong_regional` vs `arm4_regional`; `arm0_frozen_regional` vs `arm1_plain`; `arm0_frozen_regional` vs `frozen`; `arm4_regional_lag1` vs `arm1_plain_lag1`; `arm4_regional_lag3` vs `arm1_plain_lag3`.

The companion Olist strong-base control is specified separately in `benchmarks/add-on/delivery-pending-orders/protocol-strong-base.md`.

## Decision rules

For each stream `s` with contrasts `c` and metrics `m`:

- `g[s] = arm4_regional_vs_arm1_plain rmse_gain_pct`; `mean_gain` = plain mean of the three streams.
- `kill = (g[s] <= 0 in at least 2 streams) or (mean_gain <= 0)`, on point estimates.
- `pass1[s]` = lower bound of `arm4_regional_vs_arm1_plain` `rmse_ci95_pct > 0` and `RMSE` of `arm4_regional < RMSE` of `arm2_bias`.
- `level_one = not kill and pass1[chicago_sanitation] and at least 2 streams pass and mean_gain >= 2`.
- `pass2[s]` = lower bound of `arm6_strong_regional_vs_arm5_strong` `rmse_ci95_pct > 0`; `level_two = pass2[chicago_sanitation] and at least 2 streams pass`.
- `features_match` = `RMSE` of `arm5_strong <= RMSE` of `arm4_regional` in at least 2 streams.
- `new_york_only = not kill and pass1` for both New York streams and not for Chicago.

Outcome, the first that applies: `kill`; `confirmed_add_on` (`level_one` and `level_two`); `waiting_counts_as_features` (`level_one` and `features_match`); `add_on_to_plain_only` (`level_one`); `new_york_only`; else `weaker_than_olist`.

Auxiliary flags: `same_day_streams` = streams with `g[s] > 0` and `arm4_regional_lag1_vs_arm1_plain_lag1` `rmse_gain_pct <= 0`; `same_day_only` = that list is not empty. `cpu_win_streams` = streams with `cpu_ratio_frozen_regional_vs_plain < 1` and `RMSE` of `arm0_frozen_regional <= RMSE` of `arm1_plain`.

Verdict sentences, exact text, first the outcome sentence:

- `kill` -> `The effect did not travel beyond Olist.`
- `confirmed_add_on` -> `Confirmed as an add-on to a strong model.`
- `waiting_counts_as_features` -> `Add the counts to the model; the add-on is not needed.`
- `add_on_to_plain_only` -> `The correction helps the plain monthly model but is not confirmed on top of the count features.`
- `new_york_only` -> `New York only.`
- `weaker_than_olist` -> `Weaker than Olist's 4.91%: mean gain {mean_gain:.2f}%.`

Then, if `same_day_only`: `Holds only if closures are reported the same day, which was not verified.`

**Readings of the hand-over that can be questioned:** Chicago rows flagged `duplicate` are kept and only grouped by filing (flag timing unknown); the strong base gets the same six count columns on Olist and on the city streams; delayed closures mean both the adjustment and the training cut-off run `L` days behind; and the fifth outcome `add_on_to_plain_only` is the plan's reading, not confirmed by the user.

## Delayed closures

With delayed closures of lag `L` days (`L=0` normal; `L=1` and `L=3` tested on `arm1_plain` and `arm4_regional`), everything learned from closing times is `L` days old: a monthly refit on day `day` trains on rows with `bought < day - (30+L)` days; the adapter is built from those rows; the warm-up replays `update_day(d)` for the 30 consecutive midnights ending just before `day - L`; and each scored day calls `update_day(day - L)` before predicting. In `arm2_bias`, the rolling mature bias averages over `bought` in `[day - (37+L)d, day - (30+L)d)`.

## CPU timing

Each unit runs alone under `threadpool_limits(1)`; `cpu_seconds` is the `time.process_time()` difference around tree fits, count columns, adapter updates, and predictions (data loading outside). Timing check per stream: seed `42` `arm1_plain` and `arm0_frozen_regional` are rerun alone with nothing else running, and their losses must equal the saved units exactly. `cpu_ratio_frozen_regional_vs_plain` = `arm0_frozen_regional` CPU / `arm1_plain` CPU from that check.

## Leakage gate

Run on each real stream before any score, in a window before the first scored day: `start=2021-12-05`, `stop=2021-12-15`, `cutoff=2021-12-10`, `frozen_end=2021-11-05`.

1. Receipts `>= cutoff` are replaced (half moved to just after the later of `cutoff` and filing, half at the 30-day timeout, `y` recomputed): for all eight arms at lag 0 and `arm1_plain`, `arm4_regional` at lags 1 and 3, forecasts for days `<= cutoff + L` days are bit-identical, and the six count columns of rows filed on days `<= cutoff` are bit-identical.
2. `y` of rows with `bought >= start - (30+L)` days set to `999` leaves forecasts for `start` bit-identical.
3. After the cutoff, at least one adapter arm's forecasts differ.

Any failure stops the run.

## Stop condition

A stream that cannot be fetched in full, a failed reproduction check, or a failed leakage gate stops that branch and is reported; nothing is substituted; no rule, setting, or protocol line changes after a score is seen; any outcome of the verdict is a valid result. A stream can be replaced only through a dated `## Amendments` entry written before any scoring, with the HTTP evidence.

## Amendments

None as of 2026-12-18.
