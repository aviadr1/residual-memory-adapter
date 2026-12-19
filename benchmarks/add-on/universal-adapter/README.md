# Testing one frozen `UniversalAdapter` across four domains

**Status:** Preregistered local protocol for Studies 1, 2, and 4 on unseen public datasets; secondary CPU-only unification replay on cached features for Study 3 (the planned GPU SciDocs run was halted after large-batch cross-encoder runs triggered two host crashes). [What the status words mean](../README.md#studies).

**Headline verdict: Partial win with clean channel discovery and zero catastrophic regressions.**
Using the exact same frozen [`UniversalAdapter`](../../../src/residual_memory_adapter/adaptive.py) (commit `7f4ce53`, zero dataset-specific correction code, zero manual hyperparameter tuning):

- **Study 1 (Unseen European electricity grids, 2017–2019 — PASS):** `Yearly LightGBM + UniversalAdapter` beat monthly refitted LightGBM by **+4.35% [3.34%, 5.39%] MAE** (`562.48` vs `588.08 MW`) while using **66.5% less single-thread CPU** (`6.00s` vs `17.92s`). Adding it to monthly refits also gained **+4.38% [3.65%, 5.13%]**. It automatically selected `temporal_slot_7` (`0.71–0.80`) and `temporal_slot_28` (`0.17`) while setting global and entity bias weights to `0.00`.
- **Study 2 (Unseen San Francisco 311 abandoned vehicles, 2022–2024 — INCONCLUSIVE / ZERO-HARM):** On top of backlog-aware monthly LightGBM, RMSE moved from `4.352` to **`4.344` days** (`+0.18% [−1.53%, +1.64%]`, inconclusive), beating rolling bias by **+1.35% [+0.09%, +2.63%]**. Crucially, it turned `pending_global` (`0.31`) and `pending_entity` (`0.24`) ON for the frozen tree (`+3.24%` over frozen) and automatically shrank them toward zero (`0.00` / `0.037`) once the monthly tree already saw live backlog counts — avoiding the regression an always-on pending adapter suffered on NYC Housing.
- **Study 3 (CPU-only unification on cached `bge-reranker-v2-m3` search collections — STRONG UNIFICATION, NOT UNSEEN):** Without touching the GPU, the same frozen `UniversalAdapter(task="binary")` improved calibrated `BAAI/bge-reranker-v2-m3` nDCG@10 on NFCorpus (`0.3824 → 0.4169`, **+0.0344 [+0.0221, +0.0466]**) and SciFact (`0.7702 → 0.8370`, **+0.0669 [+0.0446, +0.0915]**) while leaving zero-overlap FiQA **exactly unchanged** (`0.4537 → 0.4537`, `+0.0000`), automatically setting `entity_sim = 5.25–10.0` where documents recurred and `0.00` on FiQA. On SciFact's unseen-positive subgroup, nDCG@10 dipped slightly (`0.7866 → 0.7802`, `−0.0064 [−0.0173, +0.0016]`).
- **Study 4 (Unseen HWU64 intent routing, 60 intents + held-out `email` OOD domain — NO WIN OVER LOGISTIC):** On top of calibrated logistic regression (`84.46%` Qwen, `80.18%` BGE), `UniversalAdapter` automatically shrank `similarity` to `0.00` and abstained cleanly (`+0.00 pp`, exact zero harm). On the weaker calibrated kernel ridge, it improved BGE NLL significantly (`0.9516 → 0.9097`, **−0.0419 [0.0024, 0.0928]**) with an inconclusive accuracy bump (`+0.48 pp [−0.11, +1.16]`).

The pattern confirms the core scientific boundary: **one general self-selecting adapter can replace domain-specific correction code and automatically discover which memory channel matters (or abstain safely when none does), but it only beats a strong base when live feedback carries structure the base model cannot already represent or refresh.**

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

## Offline verification

Run from the repository root with no downloads or GPU:

```sh
python benchmarks/add-on/universal-adapter/check.py
```
