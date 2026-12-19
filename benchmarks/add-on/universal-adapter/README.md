# Testing one frozen `UniversalAdapter` across six studies (v1 + v2)

**Status:** Preregistered local protocols (`protocol.md` for v1 Studies 1, 2, 4; `protocol-v2.md` for v2 unseen Studies 5 and 6) on unseen public datasets; secondary CPU-only unification replay on cached `bge-reranker-v2-m3` features for Study 3 and diagnostic v1-vs-v2 comparison for Part A (the planned GPU SciDocs run was halted after large-batch cross-encoder runs triggered two host crashes). [What the status words mean](../README.md#studies).

**Headline verdict: Strong wins on both fresh unseen v2 holdouts, major v2 gains on non-stationary drift and search CPU speed, plus two honest v2 tradeoffs.**
Using the exact same frozen [`UniversalAdapter`](../../../src/residual_memory_adapter/adaptive.py) (v1 at `7f4ce53`; v2 at `70d940c` — zero dataset-specific correction code, zero manual hyperparameter tuning, 100% CPU-only for v2):

### v2 Preregistered Fresh Unseen Holdouts (`protocol-v2.md` Part B, frozen at `70d940c`)
- **Unseen Study 5 (10 disjoint European electricity grids `AT, CH, CZ, DK, FI, GR, HU, IE, PT, RO`, 2017–2019 — PASS on both criteria):** `Yearly LightGBM + UniversalAdapter v2` beat monthly refitted LightGBM by **+3.28% [+2.45%, +4.13%] MAE** (`156.36` vs `161.66 MW`) while using **51.2% less single-thread CPU** (`12.84s` vs `26.33s`). `Monthly LightGBM + UniversalAdapter v2` gained **+4.36% [+3.68%, +5.07%] MAE** (`154.61 MW`).
- **Unseen Study 6 (Austin 311 Public Works, 62,343 filings, 2022–2024 — PASS on both criteria):** On top of backlog-aware monthly LightGBM, `UniversalAdapter v2` cut RMSE from `11.00` to **`9.60` days** (**+12.77% [+5.98%, +18.52%]**), beating `+ 7d rolling bias` (`10.09` days) by **+4.88% [+0.60%, +8.98%]**. Even stronger on compute: `Frozen LightGBM + UniversalAdapter v2` reached **`8.87` days RMSE** — beating monthly backlog-aware LightGBM by **+19.39% [+3.83%, +33.30%]** at **49.6% less CPU** (`8.48s` vs `16.83s`), driven automatically by the new v2 `linear_residual` channel (`w = 0.89`).

### v1 Studies & Diagnostic v1 → v2 Comparison (`protocol.md` & `protocol-v2.md` Part A)
- **Study 1 (Unseen EU grids Top-10, 2017–2019 — PASS):** v1 `Yearly + Universal` beat monthly LightGBM by **+4.35% [3.34%, 5.39%] MAE** (`562.48` vs `588.08 MW`) at **66.5% less CPU** (`6.00s` vs `17.92s`). *Honest v2 tradeoff:* Fixed-Share's ~33% conservative floor on `base (w=0)` damped effective `temporal_slot_7` weight (`0.71 → 0.53`), shifting MAE slightly to `566.07 MW` (**+3.74%** vs monthly) and raising CPU to `13.34s` (still 25.5% cheaper than monthly).
- **Study 2 (Unseen SF 311 abandoned vehicles, 2022–2024 — ZERO-HARM on monthly, HUGE v2 jump on frozen):** On backlog-aware monthly LightGBM, RMSE improved from `4.352d` to `4.344d` (v1, `+0.18%`) and **`4.328d`** (v2, `+0.56% [−2.20%, +2.75%]`, zero-harm). On the stale `frozen_tree`, v2's `linear_residual` (`w = 1.05`) tripled the gain from **+3.24% [−1.81%, +8.56%]** (v1, inconclusive) to **+10.63% [+3.69%, +17.55%]** (v2, `4.472d`, statistically significant).
- **Study 3 (CPU-only unification on cached `bge-reranker-v2-m3` search — 5.2×–5.9× FASTER in v2, honest miss on SciFact unseen-doc dip):** Frozen `UniversalAdapter(task="binary")` improved calibrated `BAAI/bge-reranker-v2-m3` nDCG@10 on NFCorpus (`0.3824 → 0.4169` v1 / `0.4150` v2) and SciFact (`0.7702 → 0.8370` v1 / `0.8359` v2) while leaving zero-overlap FiQA **exactly unchanged** (`0.4537 → 0.4537`). Exact consecutive-row deduplication cut single-thread CPU fit time by **5.2×–5.9×** (FiQA `43.55s → 7.80s`, NFCorpus `17.61s → 3.38s`, SciFact `5.55s → 0.94s`). *Honest v2 miss:* Query-similarity gating on `entity_mean` did **not** eliminate SciFact's small unseen-positive dip (`−0.0064` v1 → `−0.0074` v2).
- **Study 4 (Unseen HWU64 intent routing, 60 intents + held-out `email` OOD — SAFE ABSTENTION):** Both v1 and v2 cleanly abstained on calibrated logistic regression (`84.46%` Qwen, `80.18%` BGE, `+0.00 pp`, identical OOD AUROC) and improved BGE kernel ridge NLL by `−0.0419 [0.0024, 0.0928]` (`+0.48 pp [−0.11, +1.16]`).

The pattern confirms the core scientific boundary: **one general self-selecting adapter can replace domain-specific correction code, automatically pick the right residual channel (`temporal_slot`, `linear_residual`, `pending`, or `entity_sim`), and abstain safely when no signal exists — beating strong/SOTA baselines whenever live feedback carries multiplicative, periodic, backlog, or recurring-entity structure the base model cannot already refresh.**

---

## Study 1 — European Electricity Grid (OPSD ENTSO-E, 10 countries, 2017–2019)

1,095 scored days (261,912 country-hours across `DE, FR, GB_UKM, IT, ES, PL, SE, NO, NL, BE`), strict 1-day actuals release lag, single-thread CPU timing (`process_time()`). Paired 95% CIs use 10,000 circular 7-day block bootstrap draws keeping all 10 countries together.

| Arm | MAE (MW) ↓ | RMSE (MW) ↓ | Single-thread CPU (s) | MAE gain vs `monthly_tree` [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| `operator` (raw ENTSO-E TSO) | 807.71 | 1,231.02 | — | −37.35% |
| `bias_7d` (7-day country mean) | 650.70 | 1,037.02 | — | −10.65% |
| `yearly_tree` (annual LightGBM) | 602.24 | 945.95 | 2.83 | −2.41% |
| `monthly_tree` (monthly LightGBM) | 588.08 | 932.51 | 17.92 | reference |
| **`yearly_tree_plus_universal`** | **562.48** | **903.00** | **6.00** *(−66.5%)* | **+4.35% [+3.34%, +5.39%]** |
| **`monthly_tree_plus_universal`** | **562.35** | **903.30** | 21.25 | **+4.38% [+3.65%, +5.13%]** |

- Learned meta-weights (`yearly_tree_plus_universal`): `temporal_slot_7 = 0.712`, `temporal_slot_28 = 0.166`, `temporal_trend = 0.042`, all global/entity weights `0.000`.
- Raw files: [results/study1-eu-grid-results.json](results/study1-eu-grid-results.json), [results/study1-eu-grid-losses.csv.gz](results/study1-eu-grid-losses.csv.gz).

---

## Study 2 — San Francisco 311 Abandoned Vehicles (2022–2024)

59,233 deduplicated filings (`2021` warmup + `2022-01-01..2024-06-11` test, 30 monthly refits, 46,204 scored filings per seed across seeds `42, 43, 44`), capped at 30 days. Paired 95% CIs use 10,000 circular 30-day block bootstrap draws pooled across seeds.

| Arm | RMSE (days) ↓ | MAE (days) ↓ | Bias (days) | Mean CPU / seed (s) | RMSE gain vs `monthly_tree_backlog` [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `frozen_tree` | 5.004 | 2.415 | +0.664 | 1.32 | — |
| `frozen_tree_plus_universal` | 4.842 | 2.345 | −0.036 | 4.78 *(−68.3%)* | −11.24% [−14.76%, −7.67%] |
| `monthly_tree` | 4.365 | 1.855 | +0.025 | 12.49 | — |
| `monthly_tree_backlog` | 4.352 | 1.849 | +0.014 | 15.06 | reference |
| `monthly_tree_backlog_plus_bias` | 4.404 | 1.884 | −0.034 | 15.06 | −1.18% |
| **`monthly_tree_backlog_plus_universal`** | **4.344** | **1.860** | +0.001 | 29.42 | **+0.18% [−1.53%, +1.64%]** |

- Against `monthly_tree_backlog_plus_bias`, `monthly_tree_backlog_plus_universal` gained **+1.35% [+0.09%, +2.63%]** RMSE.
- Learned meta-weights (seed 42): on `frozen_tree`, `pending_global = 0.310`, `pending_entity = 0.244`, `global_fast = 0.526`, `temporal_slot_91 = 0.992`; on `monthly_tree_backlog`, `pending_global = 0.000`, `pending_entity = 0.037`, `temporal_trend = 0.329`, `temporal_slot_91 = 0.291`.
- Raw files: [results/study2-sf311-results.json](results/study2-sf311-results.json), [results/study2-sf311-losses.csv.gz](results/study2-sf311-losses.csv.gz).

---

## Study 3 — Search Reranking on Cached `bge-reranker-v2-m3` Features (CPU-only unification)

Secondary check (these three collections were previously inspected in [`search-reranking-sota`](../search-reranking-sota/README.md); no GPU was used). Identical frozen `UniversalAdapter(task="binary")` on top of the cached `sota_cal` and `logistic` margins; 10,000 paired query bootstrap draws.

| Dataset (test queries; seen / unseen) | `bge_logistic` | `bge_logistic + Universal` | `sota_calibrated` | **`sota_calibrated + Universal`** | Gain vs `sota_calibrated` [95% CI] | Learned `entity_sim` / `entity_mean` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **NFCorpus** (323; 323 / 0) | 0.3798 | 0.4130 | 0.3824 | **0.4169** | **+0.0344 [+0.0221, +0.0466]** | `5.25` / `0.43` |
| **SciFact** (300; 165 / 135) | 0.7608 | 0.8312 | 0.7702 | **0.8370** | **+0.0669 [+0.0446, +0.0915]** | `10.00` / `0.78` |
| **FiQA** (648; 0 / 648) | 0.4166 | 0.4166 | 0.4537 | **0.4537** | **+0.0000 [0.0000, 0.0000]** | `0.00` / `0.00` |

- SciFact subgroups (`sota_calibrated → + Universal`): seen-positive queries `0.7567 → 0.8835`; unseen-positive queries `0.7866 → 0.7802` (`−0.0064 [−0.0173, +0.0016]`).
- Raw files: [results/study3-cached-rerank-results.json](results/study3-cached-rerank-results.json), [results/study3-cached-rerank-queries.csv.gz](results/study3-cached-rerank-queries.csv.gz).

---

## Study 4 — HWU64 Multi-Domain Intent Routing (60 intents + held-out `email` OOD)

7,120 in-scope test utterances and 1,759 out-of-scope (`email` domain) utterances, averaged across 5 independent 10-shot draws (600 labeled training utterances per draw). Paired 95% CIs resample the 60 intents 10,000 times.

| Encoder | Arm | Accuracy ↑ | NLL ↓ | OOD AUROC ↑ | Gain vs base [95% CI] |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `kernel_ridge` | 83.50% | 0.7183 | 0.8943 | — |
| **Qwen3-0.6B** | `kernel_plus_universal` | 83.53% | 0.7134 | 0.8937 | +0.03 pp [−0.09, +0.18] |
| **Qwen3-0.6B** | `logistic` | **84.46%** | **0.5691** | 0.8803 | — |
| **Qwen3-0.6B** | `logistic_plus_universal` | **84.46%** | **0.5691** | 0.8803 | +0.00 pp [0.00, 0.00] *(abstained)* |
| **BGE-small** | `kernel_ridge` | 77.45% | 0.9516 | 0.8589 | — |
| **BGE-small** | `kernel_plus_universal` | 77.93% | 0.9097 | 0.8566 | +0.48 pp [−0.11, +1.16]; NLL −0.042 [0.002, 0.093] |
| **BGE-small** | `logistic` | **80.18%** | **0.7170** | 0.8144 | — |
| **BGE-small** | `logistic_plus_universal` | **80.18%** | **0.7170** | 0.8144 | +0.00 pp [0.00, 0.00] *(abstained)* |

- Raw files: [results/study4-hwu64-results.json](results/study4-hwu64-results.json), [results/study4-hwu64-losses.csv.gz](results/study4-hwu64-losses.csv.gz), [results/study4-hwu64-timing.csv](results/study4-hwu64-timing.csv).

---

## Diagnostic Comparison: `UniversalAdapter` v1 (`7f4ce53`) vs v2 (`70d940c`)

Part A of [protocol-v2.md](protocol-v2.md) re-ran frozen v2 on Studies 1–4 (100% CPU-only, without touching v1's committed result files) to measure the effect of v2's four domain-agnostic upgrades (`linear_residual`, auto-calibrated 3-scale + prediction-aware `similarity`, hierarchical slot + query-gated `entity_mean`, dual-speed Fixed-Share + exact consecutive-row deduplication).

| Study / Metric | Base | v1 (`7f4ce53`) | v2 (`70d940c`) | v1 → v2 Takeaway |
| :--- | ---: | ---: | ---: | :--- |
| **Study 1 EU Grid** (`yearly + U` MAE MW ↓ / CPU s) | 588.08 *(monthly)* | **562.48** *(6.00s)* | 566.07 *(13.34s)* | **Tradeoff:** still +3.74% vs monthly, but Fixed-Share's ~33% `base` floor damped `temporal_slot_7` and added ~7s QP overhead. |
| **Study 2 SF 311** (`frozen + U` RMSE d ↓) | 5.004 | 4.842 *(+3.24%)* | **4.472** *(+10.63% [+3.69%, +17.55%])* | **Major win (>3× gain):** `linear_residual` (`w=1.05`) fixed multiplicative drift on the stale tree. |
| **Study 2 SF 311** (`monthly_backlog + U` RMSE d ↓) | 4.352 | 4.344 *(+0.18%)* | **4.328** *(+0.56% [−2.20%, +2.75%])* | Improved point estimate, safely zero-harm. |
| **Study 3 NFCorpus** (nDCG@10 ↑ / fit CPU s) | 0.3824 | **0.4169** *(17.61s)* | 0.4150 (**3.38s**, **5.21× faster**) | Matched accuracy at 5.2× faster CPU fit (`3.4×` faster predict). |
| **Study 3 SciFact** (nDCG@10 ↑ / unseen Δ / fit s) | 0.7702 | **0.8370** *(−0.0064 / 5.55s)* | 0.8359 *(−0.0074 / **0.94s**, **5.93× faster**)* | 5.9× faster fit (`5.6×` predict); **honest miss:** unseen-positive dip not fixed. |
| **Study 3 FiQA** (nDCG@10 ↑ / fit CPU s) | 0.4537 | 0.4537 *(43.55s)* | **0.4537** (**7.80s**, **5.58× faster**) | Exact zero-harm abstention at 5.6× faster CPU fit (`2.4×` faster predict). |
| **Study 4 HWU64** (Qwen / BGE logistic acc & OOD AUC) | 84.46% / 80.18% | +0.00 pp / +0.00 pp | **+0.00 pp / +0.00 pp** | Identical safe abstention and BGE kernel ridge NLL win (`−0.0419`). |

- Raw file: [results/v1-vs-v2-diagnostic.json](results/v1-vs-v2-diagnostic.json).

---

## Unseen Study 5 — 10 Disjoint European Grids (v2, 2017–2019, 100% CPU)

Preregistered unseen holdout ([protocol-v2.md](protocol-v2.md) Part B): 10 countries strictly disjoint from Study 1 (`AT, CH, CZ, DK, FI, GR, HU, IE, PT, RO`), 1,095 scored days (262,321 country-hours), strict 1-day actuals lag, single-thread CPU timing, 10,000 paired circular 7-day block bootstrap draws.

| Arm | MAE (MW) ↓ | RMSE (MW) ↓ | Single-thread CPU (s) | MAE gain vs `monthly_tree` [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| `operator` (raw ENTSO-E TSO) | 219.86 | 334.60 | — | −36.00% |
| `bias_7d` (7-day country mean) | 173.08 | 264.45 | — | −7.07% |
| `yearly_tree` (annual LightGBM) | 167.70 | 252.95 | 3.84 | −3.74% |
| `monthly_tree` (monthly LightGBM) | 161.66 | 242.92 | 26.33 | reference |
| **`yearly_tree_plus_universal_v2`** | **156.36** | **236.27** | **12.84** *(−51.2%)* | **+3.28% [+2.45%, +4.13%]** |
| **`monthly_tree_plus_universal_v2`** | **154.61** | **233.59** | 35.34 | **+4.36% [+3.68%, +5.07%]** |

- **Verdict:** **PASS on both efficiency (`cpu_ratio = 0.488 <= 0.50`, +3.28% MAE vs monthly) and add-on (+4.36% MAE vs monthly).**
- Learned weights (`yearly_tree_plus_universal_v2`): `temporal_slot_28 = 0.267`, `temporal_slot_91 = 0.132`, `temporal_slot_7 = 0.105`; global, entity, and linear weights `0.000`.
- Raw files: [results/study5-eu-grid-unseen10-results.json](results/study5-eu-grid-unseen10-results.json), [results/study5-eu-grid-unseen10-losses.csv.gz](results/study5-eu-grid-unseen10-losses.csv.gz).

---

## Unseen Study 6 — Austin 311 Public Works (v2, 2022–2024, 100% CPU)

Preregistered unseen holdout ([protocol-v2.md](protocol-v2.md) Part B): 62,343 deduplicated filings (`2021` warmup + `2022-01-01..2024-12-31` unseen test, 36 monthly refits, 46,435 scored filings per seed across seeds `42, 43, 44`), capped at 30 days, 10,000 paired circular 30-day block bootstrap draws pooled across seeds.

| Arm | RMSE (days) ↓ | MAE (days) ↓ | Bias (days) | Mean CPU / seed (s) | RMSE gain vs `monthly_tree_backlog` [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `frozen_tree` | 22.813 | 21.086 | +20.268 | 1.41 | — |
| **`frozen_tree_plus_universal_v2`** | **8.871** | **6.603** | +1.425 | **8.48** *(−49.6%)* | **+19.39% [+3.83%, +33.30%]** |
| `monthly_tree` | 15.332 | 12.711 | +10.068 | 13.48 | — |
| `monthly_tree_backlog` | 11.005 | 8.237 | +4.062 | 16.83 | reference |
| `monthly_tree_backlog_plus_bias` | 10.092 | 6.521 | +1.281 | 16.83 | +8.29% |
| **`monthly_tree_backlog_plus_universal_v2`** | **9.600** | **6.445** | +1.273 | 33.77 | **+12.77% [+5.98%, +18.52%]** |

- **Verdict:** **PASS on both add-on (+12.77% [+5.98%, +18.52%] over `monthly_tree_backlog`, and +4.88% [+0.60%, +8.98%] over `+ rolling 7d bias`) and zero-harm safety.**
- **Bonus efficiency win:** `frozen_tree_plus_universal_v2` beat `monthly_tree_backlog` by **+19.39% [+3.83%, +33.30%] RMSE** at half the CPU (`cpu_ratio = 0.504`).
- Learned weights (seed 42): on `frozen_tree`, **`linear_residual = 0.894`**, `temporal_trend = 0.063`, `global_fast = 0.028`; on `monthly_tree_backlog`, **`linear_residual = 0.175`**, `temporal_slot_28 = 0.105`, `pending_entity = 0.069`, `temporal_slot_91 = 0.042`, `pending_global = 0.027`.
- Raw files: [results/study6-austin311-results.json](results/study6-austin311-results.json), [results/study6-austin311-losses.csv.gz](results/study6-austin311-losses.csv.gz).

---

## Offline verification

Run from the repository root with no downloads or GPU:

```sh
python benchmarks/add-on/universal-adapter/check.py
```
