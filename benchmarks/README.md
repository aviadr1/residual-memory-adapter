# Benchmarks

Benchmarks are organized into **three epistemic tiers** so readers can immediately tell locked held-out audits apart from development suites and exploratory GPU experiments. All scripts and JSON artifacts from prior development phases are preserved with explicit caveats.

---

## Tier 1 — Held-Out Transfer Audits (`benchmarks/heldout/`)

These suites report negative and null outcomes alongside wins. Earlier locked audits committed protocols before scoring. The newer transfer and regression studies include locally written protocols and exploratory follow-ups on previously scored data. Forecast replays simulate when forecasts and outcomes became available.

| Suite | Question Tested | Outcome Summary |
| :--- | :--- | :--- |
| [Scientific search](heldout/retrieval_transfer/README.md) | Can feedback improve BGE reranking? | RMA improved nDCG@10 by 0.0589 on SciFact and 0.0291 on NFCorpus over logistic reranking. It lost on SciFact queries without a previously relevant document. |
| [Request routing](heldout/intent_transfer/README.md) | Can ten examples per intent improve Qwen and BGE classifiers? | RMA improved both class-mean and kernel classifiers on BANKING77. A cheaper local residual also improved both kernels on CLINC150 by 0.28 and 0.32 accuracy points. |
| [Aerial imagery](heldout/vision_transfer/README.md) | Does SigLIP 2 transfer across scene collections? | RMA raised frozen accuracy from 79.58% to 86.69% and had the lowest log loss. A logistic classifier reached 87.29% at lower cost. |
| [Retail and insurance](heldout/tabular_classification/README.md) | Can new labels improve LightGBM ranking? | RMA beat the frozen classifier and calibration controls on both tasks. Refitting and fitting extra trees achieved higher AUC at lower cost. |
| [Checkout delivery](heldout/regression/olist.md) | How does receipt timing affect forecasts on 65,327 Olist orders? | Standard RMA failed to beat monthly refits on RMSE either as a replacement or as an add-on. An [exploratory pending-order adapter](heldout/regression/bold/report.md) reduced monthly LightGBM RMSE by 4.91% and CatBoost RMSE by 4.85% on the same orders. |
| [Chronos-3 and EIA](heldout/regression/chronos.md) | Can we improve a frozen foundation model on 12 grid regions? | Its own errors gave little improvement. A learned blend with separately corrected forecasts reduced median RMSE by 2.14% in a post-hoc comparison. |
| [NYISO](heldout/regression/nyiso.md) | Can recent errors improve the operator's day-ahead load forecasts? | A 13-weight correction reduced MAE by 17.73% in 2026. |
| [TabReD](heldout/regression/tabred.md) | Can a small CatBoost approach the original ensemble results on two order-duration tasks? | The compact tree did so without the adapter. |
| [Regression forecasts](heldout/regression/README.md) | Does local adaptation improve retrained, recalibrated forecasts on eight new series? | Four wins, median RMSE reduction −0.29%, sign p = 1.00. |
| [`heldout/queues/`](heldout/queues/) | Can RMA find +10% more positives in fixed-capacity review queues (NYC flights, ULB card fraud, BankSim)? | **Missed target on both real datasets.** Modest `+3.9%` hits on flights; card fraud exposed a `17×` log-loss blowup under default neutral lag-tempering, motivating `lag_anchor="frozen"` (which transferred on BankSim vs. neutral RMA but did not beat frozen). |
| [`heldout/early-signals/`](heldout/early-signals/) | (a) Can `BinaryLossBudget` retain RMA gains under a hard $\ln 2$ delayed budget? (b) Can fast peer sensors beat local RMA during outages (Beijing PM2.5, ETT)? | **(a) Pass:** batch-sized ledger kept 85.5%–98.2% of raw RMA gain on transfer streams within the $\ln 2$ cap. **(b) Failed:** same-information online ridge beat peer RMA on both sensor networks. |
| [`heldout/acquisition/`](heldout/acquisition/) | Can value-of-information label acquisition cut cost by 10% (UCI SECOM, Occupancy)? | **Missed target on both archives.** Compulsory queries increased cost; follow-up skipping beat mandatory queries using simple direct risk rather than downstream group value. |

*(See also the locked financial market-budget transfer audit in [`tabular/finance/market-budget.md`](tabular/finance/market-budget.md), where a training-period constant beat budgeted RMA on 8/8 directional streams and `BinaryLossBudget` enforced the $\ln 2$ ceiling across all 16 streams.)*

---

## Tier 2 — Tabular GBDT & Finance Development Suites (`benchmarks/tabular/`)

Used heavily during adapter development and regression checks. Useful for ablations and diagnostics, but **not** independent held-out validation (see [`docs/standards-and-gaps.md`](../docs/standards-and-gaps.md)).

| Suite | Contents | Key Caveats |
| :--- | :--- | :--- |
| [`tabular/static/`](tabular/static/) | `run_preregistered_8unseen.py`, `results_preregistered_8unseen.json` (`v0.1` static GBDT holdout). | 3 wins, 5 ties ($p = 0.125$) vs. untuned base models; committed in initial commit. |
| [`tabular/streaming/`](tabular/streaming/) | Streaming GBDT classification & regression suites, retrain matrix, headroom sweeps, Gram regression holdout, and CI-verified Lean reproduction scripts (`run_mixture_switch.py`, `run_geometry_crossover.py`). | ~70% of classification LogLoss gains over bare frozen GBDT come from online Platt recalibration; `covertype` has a known file-order artifact; River/CapyMOA baselines were scored uncalibrated. Regression residual gains (1%–16% over recalibration) and the 5-stream Gram holdout ([`docs/gram-regression.md`](../docs/gram-regression.md)) are the cleanest signals. |
| [`tabular/finance/`](tabular/finance/) | Real chronological market streams (equities, crypto, FRED spreads) + CapyMOA Colab script + locked `market-budget.md` transfer audit. | Single-seed dev streams without HAR/EWMA baselines; `AMF` beats frozen on equity tail risk and `ARF` beats both frozen and RMA on FRED spreads (540 rows, 2024–2026). |
| [`tabular/falsification/`](tabular/falsification/) | Diagnostic checks (`falsification_showdown.py`, local-likelihood & adversarial-stream tests). | Internal falsification diagnostics developed alongside `online.py`. |

---

## Tier 3 — Exploratory Foundation-Model Suites (`benchmarks/foundation/`)

Single-seed GPU/Colab experiments on `RepresentationAdapter` (`src/residual_memory_adapter/universal.py`). None satisfy the multi-seed, equal-feature, and uncertainty standards in [`docs/standards-and-gaps.md`](../docs/standards-and-gaps.md) yet.

| Suite | Backbones & Tasks | Original Sub-Report Verdict & Main Audit Gaps |
| :--- | :--- | :--- |
| [`foundation/llm/`](foundation/llm/) | `FinBERT`, `ToxicBERT`, `Qwen2.5-1.5B-Instruct` | **CONDITIONAL GO.** Single-seed; FinBERT `Online Head-Only` used collapsed `pooler` while RMA used `cls`; Qwen LoRA sweep truncated mid-run; delay test pinned LoRA to non-best LR. |
| [`foundation/vlm/`](foundation/vlm/) | `CLIP ViT-B-32` (Office-Home, CIFAR-100-C, S20 swap) | **PIVOT_RECOMMENDED.** `OnlineLin_lr3e-2` and `kNN-LM` beat default U-RMA on Office-Home; S20 is a synthetic swap; missing TDA (CVPR 2024) baseline; single-seed. |
| [`foundation/tfm/`](foundation/tfm/) | `TabPFN-v2` across 8 tabular streams | **Exploratory.** `Anchored-SW (1k+1k)` wins 5/8 streams; sliding TabPFN capped at 2k rows vs. RMA's 5k; single-seed on dev datasets; needs comparison with Wang et al. (arXiv:2609.12136) on TabReD. |
| [`foundation/decision-models/`](foundation/decision-models/) | Colab JSON/HTML artifacts (`colab_phase1_*`, `colab_phase2_*`) | **Incomplete / Unreproducible.** Flagship trajectory runner code is not in-repo; `NoEarlyStop` (`44.68%`) beats all adaptive early-stopping policies. |
| [`foundation/scrutiny/`](foundation/scrutiny/) | RTX 3090 scrutiny gauntlets (Qwen2.5-3B RAG-ICL, anti-forgetting Pareto, Spike B2) | **Exploratory (PR #24).** Single-seed GPU stress tests and figure generator; see [`docs/archive/v05-triage/`](../docs/archive/v05-triage/). |
| [`foundation/socratic-killtest/`](foundation/socratic-killtest/) | Colab T4 guardrail & `Laya` kill-test artifacts (`socratic_killtest_*`) | **Exploratory (PR #25).** Killed `Laya` early-stopping (`N8`) and mapped semi-synthetic guardrail boundaries (`N9`). |
