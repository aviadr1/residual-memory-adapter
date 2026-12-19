# Preregistered Protocol: Frozen `UniversalAdapter` Across Four Unseen Public Domains

- **Frozen adapter commit:** `7f4ce53` (`src/residual_memory_adapter/adaptive.py`, class `UniversalAdapter`).
- **Frozen rule:** `src/residual_memory_adapter/adaptive.py` MUST NOT be edited after this protocol is committed. Every study below instantiates `UniversalAdapter` with **identical default hyperparameters** — zero dataset-specific correction code, zero per-dataset hyperparameter tuning. Only domain-level input mapping (which columns are `base`, `y`, `X`, `entity_id`, `slot`, or pending timestamps) is supplied.
- **Zero prior exposure:** None of the four datasets below has ever been used to design, tune, or score any adapter in this repository.

---

## The Four Unseen Studies

### Study 1 — European Electricity Grid Forecasting (OPSD ENTSO-E, 2016–2019)
- **Source:** Open Power System Data `time_series_60min_singleindex.csv` (2020-10-06 release).
- **Regions (selected blindly by completeness ≥ 98% and largest median load):** top 10 European grids: `DE, FR, GB_UKM, IT, ES, PL, SE, NO, NL, BE`.
- **Target:** Hourly actual load minus ENTSO-E TSO day-ahead load forecast (`actual - forecast`, in MW), evaluated by MAE (MW) and RMSE (MW) across all 10 countries.
- **Causal clock:** Daily issuance at 00:00 UTC for the next 24 hours; actuals from day `d - 2` and earlier are visible before day `d` issuance (strict 1-day release lag so no same-day leakage is possible).
- **Split:** `2016-01-01..2016-12-31` initial training; **scored unseen test window: `2017-01-01..2019-12-31`** (3 full years, 1,095 days, ~156 weekly blocks).
- **Base features (identical for trees):** country ID, UTC hour, day of week, month, forecast level, 24h forecast change, 7-day rolling country bias.
- **Arms (single-thread CPU timed via `process_time()`):**
  1. `operator`: raw ENTSO-E TSO forecast
  2. `bias_7d`: operator + 7-day rolling country mean error
  3. `yearly_tree`: LightGBM refitted once per calendar year (`2017, 2018, 2019`)
  4. `monthly_tree`: LightGBM refitted on the 1st of every month (**primary strong retrained reference**)
  5. `yearly_tree_plus_universal`: `yearly_tree` + frozen `UniversalAdapter(task="regression")` given `(entity_id=country, slot=hour)` (**tests less-CPU match/beat vs `monthly_tree`!**)
  6. `monthly_tree_plus_universal`: `monthly_tree` + frozen `UniversalAdapter(task="regression")` given `(entity_id=country, slot=hour)` (**tests riding on top of monthly refits!**)
- **Intervals:** 10,000 paired circular 7-day block bootstrap draws keeping all 10 countries together.
- **Pass criteria:**
  - *Efficiency win:* `yearly_tree_plus_universal` uses ≤ 50% of `monthly_tree` CPU time AND beats `yearly_tree` (95% CI > 0) AND stays within 0.5% MAE of `monthly_tree` (95% CI lower bound ≥ −0.5%).
  - *Add-on win:* `monthly_tree_plus_universal` beats `monthly_tree` on MAE with 95% CI lower bound > 0%.

### Study 2 — San Francisco 311 Abandoned Vehicles Resolution Time (2021–2024)
- **Source:** SF OpenData Socrata endpoint `vw6y-z8j6.csv`, filtered to `agency_responsible='DPT Abandoned Vehicles Work Queue'`, `requested_datetime` in `2021-01-01..2024-12-31` (~59,315 requests).
- **Deduplication:** Group rows with identical `(requested_datetime, normalized address)` into one filing (rows without address stay single).
- **Target:** Days from `requested_datetime` to `closed_date`, capped at `30.0` days (`NaT` or `>= 30` scored as `30.0`).
- **Causal clock:** Daily midnight cutoff; only filings aged > 30 days train trees; open/recently closed filings feed strictly causal exposure (`completed >= cutoff` censored to `NaT`).
- **Split:** `2021-01-01..2021-12-31` warmup/initial training (last 60 mature days warm up `UniversalAdapter` meta-weights causally before test day 1); **scored unseen test window: `2022-01-01..2024-12-31`** (36 monthly refits, 1,096 days).
- **Arms (3 seeds: 42, 43, 44; single-thread CPU timed):**
  1. `frozen_tree`: LightGBM trained once on 2021 mature filings
  2. `monthly_tree`: LightGBM refitted monthly on mature filings
  3. `monthly_tree_backlog`: Monthly LightGBM **given strictly causal global + district waiting-request counts as direct input features** (**primary strong reference!**)
  4. `monthly_tree_backlog_plus_bias`: `monthly_tree_backlog` + 7-day rolling mature bias
  5. `frozen_tree_plus_universal`: `frozen_tree` + frozen `UniversalAdapter(task="regression", clip_bounds=(0.0, 30.0))` with pending exposure + `(entity_id=district, slot=dow)`
  6. `monthly_tree_backlog_plus_universal`: `monthly_tree_backlog` + frozen `UniversalAdapter(task="regression", clip_bounds=(0.0, 30.0))` with pending exposure + `(entity_id=district, slot=dow)` (**tests riding on top of backlog-aware monthly refits!**)
- **Intervals:** 10,000 paired circular 30-day block bootstrap draws pooled across seeds 42, 43, 44.
- **Pass criteria:**
  - *Add-on win:* `monthly_tree_backlog_plus_universal` beats `monthly_tree_backlog` on RMSE with 95% CI lower bound > 0% (and beats `+ rolling bias`).
  - *Zero-harm safety:* If pending exposure hurts on this stream, `UniversalAdapter` must not degrade RMSE by more than 0.5% vs `monthly_tree_backlog`.

### Study 3 — Scientific Citation Search Reranking (`BEIR SciDocs`, 25,657 papers, 1,000 queries)
- **Source:** Official BEIR `scidocs.zip`. Split the 1,000 queries deterministically (SHA-256 hash of `query_id`) into `600` train / `400` test (removing any normalized query-text duplicates from train).
- **Candidates & SOTA Base:** Top-30 candidates per query from full-corpus `BAAI/bge-base-en-v1.5` cosine search (RTX 3090, FP16), scored by `BAAI/bge-reranker-v2-m3` cross-encoder (RTX 3090, FP16) + BM25 + rank features.
- **Arms (all on identical top-30 candidate lists; exact RTX 3090 GPU + 4-thread CPU timing):**
  1. `bge_dense`: frozen BGE-base cosine score
  2. `bge_logistic`: calibrated logistic head on BGE + BM25 + rank features
  3. `bge_reranker_v2_m3`: raw `BAAI/bge-reranker-v2-m3` score
  4. `sota_calibrated`: calibrated logistic head combining `bge-reranker-v2-m3` + BGE + BM25 + rank features (**primary strong SOTA reference!**)
  5. `bge_logistic_plus_universal`: `bge_logistic` + frozen `UniversalAdapter(task="binary")` given `(X=query_emb, entity_id=doc_id)` (**tests CPU-fast adapter vs GPU cross-encoder!**)
  6. `sota_calibrated_plus_universal`: `sota_calibrated` + frozen `UniversalAdapter(task="binary")` given `(X=query_emb, entity_id=doc_id)` (**tests riding on top of modern SOTA reranker!**)
  7. `sota_calibrated_plus_knn`: strong kNN memory baseline on identical stored query-document pairs.
- **Metric & Subgroups:** `trec_eval` nDCG@10 across all 400 test queries, 10,000 paired query bootstrap 95% CIs, PLUS mandatory breakdown into **(a) seen-doc queries** (≥1 test relevant doc positive in train) vs **(b) unseen-doc queries** (0 shared positive docs).
- **Pass criteria:**
  - *Add-on win:* `sota_calibrated_plus_universal` beats `sota_calibrated` overall with 95% CI lower bound > 0 AND unseen-doc nDCG@10 does not drop by more than 0.002.

### Study 4 — Multi-Domain Assistant Intent Routing (`HWU64`, 64 intents, 18 domains)
- **Source:** `NLU-Data-Home-Domain-Annotated-All.csv` (64 `(scenario, intent)` classes, deduplicated normalized utterances, stratified 70/30 pool/test split by class with fixed seed 42; additionally hold out 1 entire domain of 4 intents as out-of-scope queries for OOD abstention check!).
- **Encoders:** Frozen `Qwen3-Embedding-0.6B` and `BGE-small-en-v1.5` (RTX 3090), evaluated across 5 independent 10-shot support draws (seeds 0..4, 600 labeled training utterances per draw).
- **Arms (single-thread CPU timed):**
  1. `logistic`: L2-regularized multinomial logistic regression (`C=10`) with 5-fold OOF temperature calibration (**strong linear baseline**)
  2. `kernel_ridge`: RBF/cosine kernel ridge with 5-fold OOF temperature calibration (**strong kernel baseline**)
  3. `logistic_plus_universal`: `logistic` + frozen `UniversalAdapter(task="multiclass")` given `X=embedding`
  4. `kernel_plus_universal`: `kernel_ridge` + frozen `UniversalAdapter(task="multiclass")` given `X=embedding`
- **Intervals:** 10,000 paired class-level bootstrap draws across the 60 in-scope intents after averaging seeds.
- **Pass criteria:**
  - *Add-on win:* `+ universal` improves top-1 accuracy (95% CI > 0) and/or lowers NLL on top of calibrated `kernel_ridge` and/or `logistic` on both encoders, while maintaining or improving OOD detection AUROC (and shifting OOD probabilities less than in-scope probabilities).

---

## Overall Verdict Criteria (Universal Mechanism Test)
- **PROVED AS GENERAL MECHANISM:** Passes primary accuracy or CPU-efficiency target on **≥ 3 of 4 unseen domains**, degrades none by > 0.5%, AND automatically assigns dominant weight to the domain-appropriate memory channel on every passing study (`temporal_slot`/`entity` on EU Grid, `pending` on SF 311, `entity_sim` on SciDocs, `similarity` on HWU64).
- **PARTIAL:** Passes on 1–2 of 4 unseen domains with zero catastrophic regressions.
- **REFUTED:** Fails on 3–4 domains or causes severe regressions on unseen data.
