# Audit Protocol: Independent Multi-Year NYISO Replication

## Purpose

This document preregisters the independent audit lane for the multi-year NYISO load-forecast replication study (`benchmarks/add-on/grid-load-nyiso-replication/`). The audit is a second, independent route to the same accuracy answers and verdict booleans as the main study:

- It is implemented from scratch in `audit.py` from the written protocol in the contract, using only the Python standard library, `numpy`, `pandas`, `scipy`, and `lightgbm`.
- It imports and copies nothing from `benchmarks/add-on/grid-load-nyiso/`, `benchmarks/add-on/common/`, `replication.py`, `scoring.py`, or `run.py`.
- It is structured as an as-of simulation: for each target day `d`, it first computes the visible forecast start days and usable actual days via `as_of(forecast_times, actual_times, d, delay_days)` and computes every feature, history profile, model fit, and prediction for day `d` from those visible sets only.
- It fetches its own copies of the 190 monthly NYISO archives (`2019-01` through `2026-11`, `isolf` and `palIntegrated`) into its own cache (`~/.cache/rma-forecast/nyiso-multiyear-audit/`) and records their SHA-256 digests.
- It measures no CPU time; only the accuracy quantities and accuracy verdict booleans are audited.

This file is committed before any audit code computes, prints, or inspects a forecast error, loss, or score on real NYISO archives for any day in 2022 or later.

## Protocol Followed

The audit follows `protocol.md`'s rules as written in the contract:

- **Clock and visibility.** A day is its local midnight. `cutoff(d) = d - 14 hours` (10:00 the day before). A forecast file `YYYYMMDDisolf.csv` is visible for target `d` only if its ZIP modification time (read as a naive local datetime) is strictly before `cutoff(d)`. Actuals `YYYYMMDDpalIntegrated.csv` for day `k` have `release(k) = max(k + 1 day, member time) + delay_days days` (`delay_days` in `{0, 1}`), and are usable for target `d` only if `release(k) < cutoff(d)`, strictly.
- **Vintages and alignment.** For target `d`, check start days `d, d-1, ..., d-6` in order, keeping visible files containing at least one row whose `Time Stamp` starts with `d` as `MM/DD/YYYY`, stopping at two (`latest`, `prior`, or `latest` twice if only one; none is an error). Zones are the 11 forecast columns other than `Time Stamp` and `NYISO`, sorted as Python strings (`Capitl, Centrl, Dunwod, Genese, Hud Vl, Longil, Mhk Vl, Millwd, N.Y.C., North, West`), matched to actuals on `Name == zone.upper()`. Rows are hour-major in forecast file order (23, 24, or 25 hours) and zone-minor; repeated hours match actuals by occurrence in file order (EDT then EST), using every actual row of the day exactly once.
- **Features and targets.** Ten float32 features in protocol order (zone index, hour 0–23, weekday, month, latest zone forecast MW, latest minus prior zone forecast, latest statewide `NYISO` forecast, daily mean and maximum of latest zone forecast, and `bias_7d` over the 7 most recent usable days, zeros if none). Target `y = actual - latest zone forecast` (float64); error of prediction `c` is `c - y`; `peak_bias` is the mean over the 11 zones of `c - y` at the first position of the maximum latest statewide forecast.
- **Memory features and smooth absolute loss.** Thirteen columns: feature 5, then for windows 7, 28, and 91 of the last 91 usable history days in candidate set `H` (each mapped to a 24 × 11 local-hour profile, averaging the two hour-1 observations on a 25-hour day and leaving hour 2 missing on a 23-hour day), four columns per window: zone mean over days and hours, zone-hour mean over days, zone median over days and hours, and zone-hour median over days. Weights minimise the mean of `sqrt((z.w - t)^2 + 1)` from zero with no intercept and no penalty, using an independent solver checked for gradient convergence.
- **Trees and arms.** LightGBM with `objective='regression_l1'`, `learning_rate=0.05`, `num_leaves=31`, `num_threads=1`, `deterministic=True`, `force_col_wise=True`, `verbosity=-1`, `seed=42`, column 0 categorical, 100 rounds, single-threaded prediction. All eight arms (`operator`, `bias_7d`, `frozen_tree`, `monthly_tree`, `linear_13`, `monthly_tree_plus_13`, `monthly_tree_with_13_features`, `frozen_tree_plus_13`) are run for scored years 2022–2026 (with 2021 run only as the previous year for 2022's add-on base forecasts) under both `delay_days=0` and `delay_days=1`.
- **Scoring and verdicts.** Per-day `sae` and `n`, per-year and `pooled_2022_2024` MAE, the twelve `CONTRASTS` with `gain_pct = 100 * (1 - MAE_A / MAE_B)` and 95% circular 7-day block bootstrap intervals (`default_rng(42)`, 10,000 draws), and all accuracy booleans of `claim_1`, `claim_1_tree_variant`, and `claim_2` for both delays.

## Agreement Tolerances

Copied verbatim from the contract (`audit_check.py::test_agreement_with_main`):

- `archive_sha256` equals `sources.json`;
- same (delay, date, arm) rows with equal `n`;
- per-day `sae` within relative 1e-9 for `operator` and 1e-5 for `bias_7d`;
- per-year MAE within relative 1e-3 for `linear_13` and 5e-3 for the five tree-based arms;
- pooled `gain_pct` within 0.05 points for (linear_13, operator) and (linear_13, bias_7d) and within 0.5 points for the other ten;
- pooled interval ends within 0.6 points;
- every accuracy boolean in `verdicts` equal to the main file's for both delays.

A failure is a finding to report and resolve, never to hide by loosening a tolerance.

## Ambiguities Resolved

None. The audit implementation is derived solely from the written protocol in the contract without reading or copying the reference code.
