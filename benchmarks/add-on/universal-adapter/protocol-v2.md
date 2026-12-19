# Preregistered Protocol: `UniversalAdapter` v2 Evaluation & Unseen Holdouts

- **Frozen v2 commit:** `70d940c` (`src/residual_memory_adapter/adaptive.py`).
- **Frozen rule:** `src/residual_memory_adapter/adaptive.py` MUST NOT be edited after this protocol is committed. Every study uses exact default arguments with zero per-dataset tuning and zero GPU execution.

## Part A — Diagnostic v1 vs v2 Comparison (Previously Inspected Studies)

These four studies were already inspected under v1 (`7f4ce53`), so Part A is strictly a **diagnostic comparison** measuring whether the four v2 upgrades (`linear_residual`, auto-calibrated 3-scale + prediction-aware `similarity`, hierarchical slot + query-gated `entity_mean`, dual-speed Fixed-Share + exact dedup) improve accuracy, unseen-doc safety, and CPU speed over v1:
- **Study 1 (OPSD EU Grid, 10 countries):** Compare v2 vs v1 MAE and single-thread CPU.
- **Study 2 (SF 311 Abandoned Vehicles):** Compare v2 vs v1 RMSE and CPU.
- **Study 3 (Cached BGE-reranker-v2-m3 Search — NFCorpus, SciFact, FiQA):** Compare v2 vs v1 nDCG@10, **SciFact unseen-positive subgroup** (checking whether query-gated `entity_mean` eliminates the `−0.0064` dip), and **FiQA CPU fit/predict time** (checking exact dedup speedup vs v1's `43.55s`).
- **Study 4 (HWU64 Intent Routing, Qwen3-0.6B & BGE-small):** Compare v2 vs v1 accuracy, NLL, and OOD AUROC.

## Part B — Preregistered Fresh Unseen Holdouts (100% CPU-Only)

Neither dataset below has ever been scored by any adapter in this repository.

### Unseen Study 5 — 10 Disjoint European Electricity Grids (OPSD ENTSO-E, 2016–2019)
- **Countries (strictly disjoint from Study 1; completeness ≥ 98.6% across 2016–2019):** `AT, CH, CZ, DK, FI, GR, HU, IE, PT, RO`.
- **Window & Clock:** 2016 initial training; **scored unseen test window: `2017-01-01..2019-12-31`** (1,095 days), strict 1-day actuals release lag.
- **Arms (single-thread CPU timed):** `operator`, `bias_7d`, `yearly_tree`, `monthly_tree`, `yearly_tree_plus_universal_v2`, `monthly_tree_plus_universal_v2` (identical inputs & tree config to Study 1).
- **Intervals:** 10,000 paired circular 7-day block bootstrap draws keeping all 10 countries together.
- **Pass criteria:**
  - *Efficiency win:* `yearly_tree_plus_universal_v2` uses ≤ 50% of `monthly_tree` CPU time, beats `yearly_tree` (95% CI > 0), and stays within 0.5% MAE of `monthly_tree` (95% CI lower bound ≥ −0.5%).
  - *Add-on win:* `monthly_tree_plus_universal_v2` beats `monthly_tree` on MAE (95% CI lower bound > 0).

### Unseen Study 6 — Austin 311 Public Works Resolution Time (2021–2024)
- **Source:** Austin Open Data Socrata `xwdj-i9he.csv`, `sr_department_desc='Public Works'`, `sr_created_date` in `2021-01-01..2024-12-31` (~62,349 filings).
- **Deduplication:** Group rows with identical `(sr_created_date, normalized sr_location)` into one filing (rows without location stay single).
- **Target:** Days from `sr_created_date` to `sr_closed_date`, capped at `30.0` days (`NaT` or `>= 30` scored as `30.0`).
- **Window:** `2021` training/warmup (`2021-10-01..2021-12-31` causal warmup of meta-weights); **scored unseen test window: `2022-01-01..2024-12-31`** (36 monthly refits, seeds `42, 43, 44`).
- **Arms (single-thread CPU timed):**
  1. `frozen_tree`
  2. `monthly_tree`
  3. `monthly_tree_backlog` (monthly LightGBM given strictly causal global + council-district waiting counts and open ages as direct inputs — **primary strong reference**)
  4. `monthly_tree_backlog_plus_bias` (+ 7-day rolling mature bias)
  5. `frozen_tree_plus_universal_v2` (`UniversalAdapter(task="regression", clip_bounds=(0.0, 30.0))` with pending exposure + `entity_id=council_district` + `slot=dow`)
  6. `monthly_tree_backlog_plus_universal_v2` (same frozen v2 adapter on top of `monthly_tree_backlog`)
- **Intervals:** 10,000 paired circular 30-day block bootstrap draws pooled across seeds `42, 43, 44`.
- **Pass criteria:**
  - *Add-on win:* `monthly_tree_backlog_plus_universal_v2` beats `monthly_tree_backlog` on RMSE (95% CI > 0) and beats `+ rolling bias`.
  - *Zero-harm safety:* Must not degrade RMSE by more than 0.5% vs `monthly_tree_backlog`.
