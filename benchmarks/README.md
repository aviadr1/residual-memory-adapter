# Benchmarks

Benchmarks are organized into **three epistemic tiers** so readers can immediately tell locked held-out audits apart from development suites and exploratory GPU experiments. All scripts and JSON artifacts from prior development phases are preserved with explicit caveats.

## Add-on studies (`benchmarks/add-on/`)

Studies that put an adapter on top of an already strong model: search reranking, request routing, aerial imagery, retail and insurance classification, checkout delivery, grid load and order duration. Each has its own folder with the same parts, and each row of the [results table](add-on/README.md) carries a status, because some are protocol-first and some are exploratory.

---

## Tier 1 — Held-Out Transfer Audits (`benchmarks/heldout/`)

These audits committed their protocols before scoring and report negative and null outcomes alongside wins.

| Suite | Question Tested | Outcome Summary |
| :--- | :--- | :--- |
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
| [`foundation/scrutiny/`](foundation/scrutiny/) | RTX 3090 scrutiny gauntlets (Qwen2.5-3B RAG-ICL, anti-forgetting Pareto, Spike B2) | **Falsified / Superseded (PR #24 audit).** Live RTX 3090 reruns ([`review/peer-review-pr24-blackbox.md`](../review/peer-review-pr24-blackbox.md)) showed Spike B2's "KILLED 5/5" was an artifact of freezing unit slope `1.0 * m0`, and a calibrated linear sidecar (`a * m0 + phi @ W + b`) ties or beats `RepresentationAdapter` across all 9 audited neural benchmarks. |
| [`foundation/socratic-killtest/`](foundation/socratic-killtest/) | Colab T4 guardrail & `Laya` kill-test artifacts (`socratic_killtest_*`) | **Exploratory (PR #25).** Killed `Laya` early-stopping (`N8`); guardrail benchmarks rely on synthetic formatting templates and an unvalidated 2-model collapse-law gate ([`docs/standards-and-gaps.md`](../docs/standards-and-gaps.md) §1.4). |
