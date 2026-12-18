# Epistemic Audit, Known Gaps, and Raised Scientific Standards

**Purpose:** Document every verified gap and overstatement across the repository without erasing historical work, list missing prior work that must be cited and benchmarked, and codify the minimum scientific and reproducibility standards required before any claim enters `README.md` or a submission-ready paper.

---

## 1. Honest Gap Ledger (By Track)

### 1.1 GBDT Streaming Core (`main`, `src/residual_memory_adapter/online.py`, `benchmarks/tabular/streaming/`)
| Area | What Was Claimed | Verified Reality & Gap |
| :--- | :--- | :--- |
| **Headline `-41.7%` LogLoss** | Measured against frozen LightGBM as primary reference. | On 4 of 6 drifting classification streams, bare frozen LightGBM loses to a feature-free running label frequency (`0.71` and `0.89` LL on Insects are worse than predicting `0.5`). Roughly **70%** of the headline gain is 2-parameter online Platt recalibration. |
| **Contribution of residual memory (classification)** | Named "Residual Memory Adapter" after the 7 tree-leaf residual experts. | Removing all 7 residual experts (keeping only frozen, 2 recalibrators, and 2 unanchored escape experts) shifts 8-stream mean LogLoss from `0.3283` to `0.3332` (**+1.5%**). On Covertype and Insects, a 10-line sliding-window kNN (1,000 rows, no base model) recovers `79%–108%` of the gain over recalibration. |
| **Covertype "spatial drift"** | Largest win (`0.2322` vs ARF `0.4020`). | Known UCI file-ordering artifact: first 15,120 rows are class-balanced; the remainder jumps from 14% to 79% target class with 97.2% consecutive label autocorrelation. Also, River `AMF` (`0.2267`) beats the adapter here. |
| **Streaming SOTA comparisons (River & CapyMOA)** | Headline table shows only ARF; CapyMOA SGBT cited at "5.8× lower LogLoss". | In the repo's own files, River `AMF` wins `covertype` (`0.2267` vs `0.2322`) and `SRP` wins `insects_gradual` (`0.3789` vs `0.3853`). Both River and CapyMOA SGBT (`2.94` LL at `0.70` AUC) were scored on raw, uncalibrated probabilities clipped at `1e-6`, while the adapter includes a calibration layer. |
| **Retraining matrix ("0 material losses in 64 runs")** | Compared retrained LightGBM vs. adapter on the same retrained model. | The LightGBM arm received zero label feedback between retrains, while the adapter updated every batch. Adding a 2-parameter online recalibrator to retrained LightGBM cuts the median classification gain from `-27.9%` to `-8.7%` (concentrated on Covertype and Insects). All 16 streams are development data. |
| **Regression (`7/7` development wins)** | Beats frozen by `-3.5%` to `-49.6%`. | [Review rerun](../review/peer-review-tabular.md) found median RMSE gains of 4.9% over frozen recalibration and 3.7% over retrained recalibration. [Eight new series](../benchmarks/add-on/eight-series/README.md) gave 4 wins and −0.29% median reduction against a matched global mixer. The [Olist](../benchmarks/add-on/delivery-pending-orders/README.md) and [NYISO](../benchmarks/add-on/grid-load-nyiso/README.md) improvements use experimental task-specific corrections. On [TabReD](../benchmarks/add-on/order-duration-tabred/README.md), compact trees alone came close to the published ensembles. |
| **"Exact unlearning" (`online.py`)** | `evict(ids)` forgets rows "exactly". | `online.py` removes rows from the memory buffer exactly, **but** does not undo prior mixture-weight or drift-EMA updates; interleaved poisoning leaves up to `0.403` max probability difference (`0.123` mean) on served predictions. (`universal.py` added `exact_interleaved=True` prefix replay in PR #23, at $O(B_{\text{post}} \cdot W)$ worst-case cost.) |
| **Terminology ("SafeBayes", "Exact IRLS")** | Described as SafeBayes-tempered and 5 first-principles mathematical contributions. | Fixed $\eta = 0.15$ is standard tempered Bayes (SafeBayes learns $\eta$ from data; Grünwald & van Ommen, 2017). Replacing 1-step Newton with exact IRLS changes tabular LogLoss by $\le 0.0003$ on all 5 ablation streams. |
| **Held-out & non-development tests** | Implied general zero-harm and transfer. | Mostly null or negative: card fraud blew up **17×** (`0.144` vs frozen `0.0085`) under default MacKay lag-tempering heuristic; BankSim missed; Beijing PM2.5 & ETT lost to same-information ridge; 8 market direction instruments lost to a training-period constant; SECOM & occupancy acquisition missed `-10%` cost target; NYC flights delivered a real but modest `+3.6%` hits over recalibration. |
| **Finance suite (`benchmarks/tabular/finance/`)** | Claimed streaming baselines are "+5% to +39% worse than frozen" and bolded adapter on FRED spreads. | False on 2 of 7 rows: `AMF` (`0.5049`) beats frozen (`0.5157`) on `equity_tail_risk_alert`, and River `ARF` (`0.2703`) beats both frozen (`0.3512`) and RMA (`0.3222`) on `fred_credit_spread_macro` (540 rows from 2024–2026, not 2010–2026). Gains on other streams are small (`1%–3%`), single-seed, without CIs or HAR/EWMA volatility baselines. |
| **Static adapter & Lean proofs** | "Pre-registered zero-peeking" static benchmark; "Proven in Lean and checked in CI". | Static benchmark has 3 wins, 5 ties (`p = 0.125`) vs. untuned base models, all committed in the initial commit. Lean proofs verify textbook rational-arithmetic identities and single-expert / `FrozenAdaptiveMixture` / `BinaryLossBudget` bounds; they do **not** cover the deployed 12-expert IRLS / Fixed-Share mixer. |

### 1.2 Universal Foundation-Model Track (`paper/universal-foundation-models/draft.md`, `benchmarks/foundation/{llm,vlm,tfm}/`, PR #21 & PR #23)
| Track | Gap / Contradiction |
| :--- | :--- |
| **Abstract vs. Tables ("7/7 universal dominance")** | Contradicted by the repository's own reports: on CLIP Office-Home, `OnlineLin_lr3e-2` (`81.36% / 0.683`, `21 ms/b`) and `kNN-LM` (`81.71%`) beat `U_RMA_default` (`81.24% / 0.694`, `580 ms/b`). On TabPFN, `Anchored-SW (1k+1k)` wins 5/8 streams (`-28.9%` vs `-26.5%`) and sliding-window TabPFN was capped at 2,000 rows while RMA held 5,000. |
| **Qwen2.5-1.5B audit gaps** | Zero-shot loss (`1.54`) is worse than uniform guessing (`1.10`); recalibration provides >50% of the accuracy gain; `Online Head-Only` gets `80.87%` vs RMA `81.31%`; the LoRA sweep log (`benchmarks/foundation/llm/qwen_colab_stdout.txt`) truncates mid-run while loss is still dropping (`0.6534 -> 0.5157 -> 0.4417`); and the abstract attributes FinBERT/ToxicBERT delay results and CLIP poisoning results to Qwen. |
| **Baseline fairness & single-seed runs** | On FinBERT, `Online Head-Only` was fed the collapsed `pooler` output while RMA received pre-pooler `cls`. In the LLM delay test, LoRA was fixed at a non-best `lr=2e-4` instead of `5e-4` / `1e-3`. On CLIP S20, "3.1×–3.5× Tip-Adapter" compared an ablation variant against the weakest Tip-Adapter setting; meanwhile 1-step IRLS (`58.94%`) beat 5-step IRLS (`58.66%`) overall. Every GPU track is single-seed with no confidence intervals. |
| **"Decision-Axis Collapse Law"** | Post-hoc description of 7 table rows across 4 models, with overlapping ranges, mixed rank definitions, mismatched TabPFN embeddings, and zero out-of-sample preregistered validation. Must be treated as an **unverified hypothesis**, not a law. |
| **Verdict inflation** | Sub-reports concluded `CONDITIONAL GO` (LLM) and `PIVOT_RECOMMENDED` (VLM); downstream summaries upgraded these to `SOLID_GO_SIGNAL`, `GO`, and `#1 Frozen VLM Adapter` even where pre-stated go/no-go gates failed. |
| **`evict(exact_interleaved=True)` complexity** | PR #23 fixed interleaved exactness in `universal.py` via causal batch-prefix replay, which is **$O(B_{\text{post}} \cdot W)$** worst-case (quadratic in surviving post-eviction batches), not $O(W)$. |

### 1.3 Decision Models / "System 1.5" Track (`paper/decision-models/draft.md`, `docs/archive/v05-decision-model-program.md`, PR #20 & PR #22)
| Area | Gap / Contradiction |
| :--- | :--- |
| **Missing reproducibility code** | No committed script in the repository reproduces the flagship `Laya` early-stopping trajectory table (`benchmarks/foundation/decision-models/colab_phase2_results.json`); `notebooks/decision_model_rma_colab.ipynb` has no saved outputs. |
| **Undisclosed proxies & synthetic shifts** | Four "frozen model" streams are scikit-learn logistic regressions fit on precomputed embeddings, not the named models. The OpenSWE "localized regression" is a synthetic 85% label flip on one cluster. |
| **Omitted trivial baseline** | Claiming RMA "rescues" early stopping (`10.45% -> 42.67%` resolve rate) omits that **`NoEarlyStop` achieves `44.68%`**, higher than every adaptive early-stopping policy tested. |
| **Metric & setting drift** | Abstract reports per-metric best of v1 and v2 as "RMA v2"; tables bold plain kNN on stationary control and recalibration on early-stop precision while the abstract claims consistent outperformance; adapter hyperparameters (`meta_eta`, `meta_forgetting`) changed between runs. |

---

## 2. Prior Work & Bibliography Corrections Required

Any future manuscript from this repository must cite, engage, and (where applicable) benchmark against:

1. **Online Platt Scaling / Label-Shift Recalibration:** Gupta & Ramdas, *"Online Platt Scaling with Calibeating"* (ICML 2023); Wu et al. (2021); Bai et al. (2022) — directly anticipates the recency-weighted 2-parameter recalibration component (~70% of tabular gains).
2. **Sliding-Window kNN for Drift:** Losing, Hammer & Wersing, *"KNN Classifier with Self Adjusting Memory for Heterogeneous Concept Drift"* (SAM-kNN, ICDM 2016); Bifet et al. (2013) — must be benchmarked on streaming classification.
3. **Tree-Leaf Residual Kernels:** Breiman (2001), Lin & Jeon (2006), Brophy & Lowd (IBUG, NeurIPS 2022), Rhodes et al. (RF-GAP, TPAMI 2023), and **MoDeVa 2.0 "GBDT Leaf Kernel" (`residual_gnw`, July 2026)** — nearly identical to `StaticResidualAdapter`.
4. **Local Likelihood & Exponential-Weights Mixing:** Tibshirani & Hastie (1987); Herbster & Warmuth (Fixed-Share, 1998); Raftery et al. (Dynamic Model Averaging, 2010); Even-Dar et al. (2008); Sani et al. (2014); Joulani, György & Szepesvári (ICML 2013).
5. **Training-Free VLM Dynamic Caches:** Karmanov et al., **TDA** (*"Efficient Test-Time Adaptation of Vision-Language Models"*, CVPR 2024) — closer to U-RMA on CLIP than Tip-Adapter or kNN-LM; currently omitted.
6. **Temporal Tabular Foundation Model Adaptation:** Wang et al., *"The Anatomy and Boundary of Adaptation under Temporal Tabular Shift"* (arXiv:2609.12136, Sept 2026) and recent context-refresh studies (arXiv:2610.05352) on **TabReD** (2024).
7. **Benchmark Hygiene Literature:** Žliobaitė (2013) and Souza et al. (2020) documenting label-autocorrelation artifacts in Electricity and Covertype.
8. **Citation Cleanup:** Remove or verify `"DyGB"` (not located in primary literature); correct ModernNCA title/authors, the KDD 2026 stream paper title, and Hugging Face model/dataset organization attributions in `paper/static-gbdt/references.bib` and drafts.

---

## 3. Raised Scientific & Engineering Standards (Mandatory Going Forward)

No result or claim may be added to `README.md`, a release summary, or a paper abstract unless it passes all **10 gates**:

1. **Competitive Primary Reference:** Never headline percentage gains against a bare frozen model that loses to recent label frequency. Always report gains against **(a) online recalibration**, **(b) recalibrated periodic retraining** (tabular), and **(c) standalone frozen-anchored online Ridge residual** (neural).
2. **Equal-Feature & Equal-Calibration Fairness:** All frozen-representation comparators must receive identical embeddings $\phi(x)$ (never `pooler` for baselines and `cls` for ours). Streaming tree baselines (`River`, `CapyMOA`) must be evaluated on AUC/Brier or given an equivalent calibration layer before comparing clipped log-loss.
3. **Causal vs. Oracle Tuning Transparency:** For parametric baselines (`Online LoRA`, `ER-LoRA`), report both untruncated oracle sweeps (verify loss has passed its minimum) *and* realistic causal online LR selection. Never pin a competitor to a suboptimal LR in stress tests (e.g., delay sweeps).
4. **Real vs. Synthetic Shift Hygiene:** Clearly label every synthetic injection (`churn_burst`, `$` cashtag flip, CIFAR-100 S20 swap, OpenSWE 85% cluster flip) as *synthetic diagnostic* — never as natural drift. Drop file-order `covertype` from headline drift averages; prioritize real-timestamp industrial benchmarks (`TabReD`, `WildTime`, chronological logs).
5. **Uncertainty & Non-Duplication:** Every benchmark table requires **$\ge 3$ seeds**, **paired block-bootstrap 95% CIs**, and a cross-stream rank test. Do not count the same dataset under LightGBM, CatBoost, and XGBoost as three independent wins.
6. **100% Script-to-Table Reproducibility:** Every reported number must trace directly to a committed runner script and a complete, untruncated JSON/log artifact. Notebooks cited as executed must have committed outputs or an equivalent standalone `.py` runner.
7. **Zero Abstract–Table Contradictions:** Abstract claims must match the exact default configuration in the tables. Do not mix best-of-v1/v2 per metric, do not attribute one track's stress test to another model, and do not inflate sub-report verdicts (`CONDITIONAL GO` / `PIVOT_RECOMMENDED` stay as written).
8. **Simplicity & Pruning Discipline:** Every added expert or mechanism must survive an ablation on **held-out (non-development)** data. Prune components that add no measurable held-out benefit or introduce tail instability (such as the uncalibrated lag-tempering variance heuristic on fraud).
9. **Exact Technical Terminology:**
   - Call fixed-$\eta$ weighting **tempered Fixed-Share** (never "SafeBayes").
   - Distinguish **exact buffer eviction** (`online.py`, where meta-weights persist) from **causal prefix-replay unlearning** (`universal.py`, $O(B_{\text{post}} \cdot W)$ worst-case).
   - State the exact scope of Lean proofs (rational arithmetic, textbook/single-expert/`FrozenAdaptiveMixture`/`BinaryLossBudget` bounds — not the deployed multi-expert IRLS mixer).
10. **Preregistered Hypotheses & Negative-Result Parity:** Never call a post-hoc observation a "law." Commit prediction rules *before* running unseen backbones or datasets, and give negative/null outcomes equal visibility next to positive results.
