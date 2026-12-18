# Honest Research Proposals for Collaboration: Online Adaptation of Frozen Models Under Temporal Drift

**Prepared for:** Ofer Zivan *(Time-Series Regression Specialist)*  
**Date:** December 6, 2026  
**Repository:** `residual-memory-adapter` (post-audit state: PR #29 independent review + PR #30 Threat 1 Kill-Test)  
**Companion PDF:** [`Research_Proposals_Ofer_Zivan.pdf`](Research_Proposals_Ofer_Zivan.pdf)

---

## Executive Note: Why We Are Sharing This Honestly First

Before proposing any joint paper, we want to put the **complete, unvarnished audit record** on the table. Over the past few days, this codebase underwent a strict independent technical review ([`review/peer-review-tabular.md`](../../review/peer-review-tabular.md), [`review/reviewer-reply.md`](../../review/reviewer-reply.md)) plus a follow-up missing-baseline kill-test ([`benchmarks/foundation/scrutiny/THREAT1_KILLTEST_REPORT.md`](../../benchmarks/foundation/scrutiny/THREAT1_KILLTEST_REPORT.md)).

That audit **killed several of our original claims** — and surfaced **one surprisingly durable empirical signal right in your exact area (time-series regression)**, alongside two broader empirical/ML paper paths:

- **What died (so we do not waste your time):**
  1. Our tabular classification headline (`-41.7%` log-loss vs. frozen LightGBM): ~70% is simple 2-parameter online Platt recalibration, plain sliding-window kNN gets most of the rest, and UCI Covertype is a file-ordering artifact.
  2. Our 11-expert neural adapter (`U-RMA`) as a pure target-adaptation winner: once a missing-slope bug in an earlier ablation was fixed, a **15-line calibrated linear head (`a*m0 + W*phi + b`) beat `U-RMA` 6/6 on target NLL** (paired block-bootstrap 95% CIs excluding zero).
  3. Held-out sensor & market direction tests were **negative**: same-information online Ridge beat our adapter on **Beijing PM2.5** and **ETT** sensor outages, and a training-period constant beat adaptation on **8/8 market-direction instruments**.
  4. Post-hoc "universal dominance" and "Decision-Axis Collapse Law" claims are retired.

- **What survived independent scrutiny (and why a time-series regression specialist is essential):**
  1. **Time-Series & Tabular Regression (`7/7` wins against recalibrated retraining, median `-3.7%` RMSE; `-7.5%` to `-15.4%` on hourly/spatiotemporal streams):** In the independent reviewer's own fresh runs (`review/peer-review-tabular.md`), localized tree-leaf residual memory beat **all-data periodic retraining + 2-parameter online recalibration** on all 7 regression streams — and **survived a lagged-feature + Ridge check on Bike Sharing under 1-week label delay** (`58.31` / `54.40` RMSE vs. lagged Ridge `67.09` and retrained+lags+recal `67.01`).
  2. **The Cross-Paradigm Recalibration Confound:** Across *both* tabular GBDTs and frozen LLMs (`Qwen2.5-3B`), **70%–90%+** of gains credited to complex online adapters vanish once every comparator gets a fair 2-parameter online recalibration layer — while genuine structural exceptions remain (nonlinear localized regression residuals, black-box `m0 + phi_ext` synergy, and cross-style source retention).
  3. **Black-Box Decoupled LLM Sidecars + the Frozen-Adapter Forgetting Paradox (Gauntlet 3):** A 15-line calibrated linear sidecar using only black-box LLM logits + a 33M external embedder (`BGE-33M`) beats recalibrated `RAG-ICL` on 3/3 `Qwen2.5-3B` streams and matches white-box `cls768` on `FinBERT` (`0.4897` vs `0.4904` NLL), **yet suffers `-9.5 pp` cross-style forgetting** unless localized/gated.

Below are **three concrete, honest research proposals** ranked by fit to time-series regression, acceptance probability, and venue ceiling — each with explicit **kill criteria** so we know quickly if a direction does not hold on unseen data.

---

## Verified Evidence Baseline (Figures & Exact Numbers)

### A. Time-Series & Tabular Regression (Independent Reviewer Verification, PR #29)

![Verified Time-Series and Tabular Regression Evidence](fig_regression_evidence.png)

| Stream | Frozen + Recal | Frozen + Adapter | Retrained + Recal | Retrained + Adapter | Best Adapter vs. Best Non-Adapter | Status / Caveat |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| UK Air Quality (hourly, multi-station) | `7.320` | `6.165` (`-15.8%`) | `7.289` | `6.388` (`-12.4%`) | **`-15.4%`** | Dev stream, 1 seed; needs per-station AR lags |
| Toulouse Bikes (spatiotemporal) | `5.927` | `5.378` (`-9.3%`) | `6.479` | `5.463` (`-15.7%`) | **`-9.3%`** | Dev stream, 1 seed; needs per-station AR lags |
| Bike Sharing (hourly, 1-wk delay) | `64.17` | `58.31` (`-9.1%`) | `58.79` | `54.40` (`-7.5%`) | **`-7.5%`** | Survived reviewer's lag+Ridge check (`67.09`), 1-hr delay untested |
| NYC Taxis (temporal) | `4.627` | `4.401` (`-4.9%`) | `4.452` | `4.286` (`-3.7%`) | **`-3.7%`** | Dev stream, 1 seed |
| Elevators (shuffled control) | `2.549` | `2.454` (`-3.7%`) | `2.286` | `2.253` (`-1.5%`) | **`-1.5%`** | Stationary control (extra rows, no drift) |
| King County Houses | `133.49` | `130.96` (`-1.9%`) | `126.87` | `125.11` (`-1.4%`) | **`-1.4%`** | Small; seed variance (`1.9%`) ≈ gain |
| Online News Popularity | `0.8942` | `0.8846` (`-1.1%`) | `0.8828` | `0.8778` (`-0.6%`) | **`-0.6%`** | Negligible practical margin |
| **Held-Out Negative:** Beijing PM2.5 & ETT | — | Lost to Ridge | — | — | **Negative** | Same-information online Ridge won both sensor outages |
| **Held-Out Negative:** 8 Market Direction Streams | — | Lost to constant | — | — | **Negative** | Training-period constant won 8/8 |

### B. Frozen LLM & Encoder Kill-Test (Gauntlet 3, PR #30 — 6 Streams, Paired Block-Bootstrap 95% CIs)

![Gauntlet 3 Threat 1 Kill-Test Summary](../../benchmarks/foundation/scrutiny/fig_threat1_killtest.png)

- **Negative (`N1`–`N3`):** `CalLin_m0phi_CausalSel` (`a*m0 + W*phi + b`) beat 11-expert `U_RMA_Default` on target NLL on **6/6 streams** (95% CIs strictly excluding zero: `-0.0082` to `-0.0444`), and `PlainKNN` beat `U_RMA` on `cls768` at 28× speed. Global `CalLin_m0phi` still forgot **`-9.5 pp`** on `FinBERT -> Auditor` despite frozen weights.
- **Positive (`P1`–`P3`):** Decoupled `m0 + BGE-33M` beat recalibrated `RAG-ICL` on **3/3 Qwen2.5-3B streams**, matched white-box `cls768` on FinBERT (`0.4897` vs `0.4904`), and localized `U_RMA` preserved `+6.9` to `+10.0 pp` higher cross-style retention on `FinBERT -> Auditor`.
- **Unproven Gap:** All 6 neural streams are still shuffled-stationary or constructed policy switches — **zero real chronological drift benchmarks** yet.

---

## Proposal 1 (Direct Fit for Time-Series Regression — Highest Statistical Rigor)
### *When Does Local Residual Memory Beat Online Recalibration and Autoregressive Ridge for Frozen Time-Series Regressors?*

- **Target Venues:** *TMLR* / *International Journal of Forecasting* / *JMLR* (empirical & methodological track)
- **Why This Proposal Needs a Time-Series Regression Specialist:** Right now, our repository has an intriguing empirical contrast that we **cannot** explain rigorously without proper time-series econometrics and forecasting baselines:
  - Why did localized tree-leaf residual memory beat **recalibrated retraining** by **`-7.5%` to `-15.4%`** on UK Air Quality, Toulouse Bikes, and Bike Sharing (and beat lagged Ridge `67.09 -> 58.31 / 54.40` under 1-week label delay), **yet lose to online Ridge on Beijing PM2.5 and ETT**?
- **Three Falsifiable Scientific Hypotheses:**
  1. **Delay-Horizon vs. Autocorrelation Regime (`H1`):** Under short label delay ($\tau = 1\text{h}$) with strong linear cross-sensor coupling (PM2.5, ETT), autoregressive lags + online Ridge / RLS / Kalman residual filters dominate. Once label delay $\tau$ exceeds the fast AR decay horizon (e.g., $\tau = 168\text{h}$ on Bike Sharing, or multi-day operational settlement), global linear AR lags degrade while **covariate-conditioned local residuals** ($\hat{r}_t(x)$ in tree-leaf space) still track regime-specific nonlinear bias (rush-hour, weather-regime, or station-specific drift).
  2. **Additive Level/Scale Drift vs. Interaction Residual Drift (`H2`):** Pure mean/variance shift is solved by 2-parameter online affine recalibration ($a_t \hat{y}_0 + b_t$). Nonparametric residual correction adds value *if and only if* drift induces non-additive covariate-by-error interactions (measurable ex ante via out-of-sample residual $R^2$ over leaf/feature partitions).
  3. **Minimal 3-Expert Architecture (`H3`):** Per-expert logs show a single residual expert matches or beats our 12-expert mixer on 4/7 streams. A **3-expert model** (Frozen + Online Affine Recalibrator + 1 Local Residual Expert, paired with `BinaryLossBudget` / worst-case loss guarding and safe lag anchoring) should match the full bank while eliminating the rare-event lag-tempering instability observed on fraud.
- **Required Experimental Design (Zero Development Leakage):**
  - **Untouched real-timestamp benchmarks:** Build the **TabReD** temporal regression suite (8+ real industrial timestamped datasets never touched in development) alongside multi-station spatiotemporal streams (`UK Air Quality`, `Toulouse`, `Bike Sharing`, `Beijing PM2.5`, `ETT`) and financial volatility (`FRED` spreads / realized volatility).
  - **Proper time-series comparators:** (a) Online affine recalibration (causally selected half-life), (b) All-data periodic retraining + recalibration, (c) **Per-station AR/lagged GBDT**, (d) **Online Ridge / Recursive Least Squares / Kalman state-space residual filter**, (e) **HAR & EWMA** (for volatility series), (f) **Local Linear Forests** (Friedberg et al., 2021) / **MoDeVa leaf-kernel** (`residual_gnw`), all evaluated across **explicit label-delay sweeps** ($\tau \in \{1\text{h}, 24\text{h}, 168\text{h}\}$).
  - **Time-series valid inference:** Moving / stationary block-bootstrap 95% CIs (block length chosen from empirical residual ACF), Diebold-Mariano tests per stream, and cross-stream sign/Wilcoxon tests (counting each dataset once, never duplicating across LightGBM/CatBoost/XGBoost).
- **Honest Go / Pivot Gate:**
  - **Strong Method + Theory Paper:** Local residual correction achieves statistically significant RMSE reduction (median $\ge 3\%$ with block-bootstrap CIs excluding zero) over **retrained + recalibrated + lagged/Ridge** on untouched TabReD / delayed temporal streams, *and* the delay-regime boundary (`H1`) predicts where Ridge vs. local residuals win.
  - **Clean Pivot to Proposal 2:** If lagged AR/Ridge or online recalibration captures essentially all held-out gains on TabReD, that negative result becomes a high-impact diagnostic finding in Proposal 2 — **zero wasted work**.

---

## Proposal 2 (Highest Acceptance Probability Right Now — ~65%–75% at *TMLR / DMLR*)
### *How Much of Online Adaptation for Frozen Models Is Just 2-Parameter Recalibration — and Where Does It Fail?*

- **Target Venues:** *Transactions on Machine Learning Research (TMLR)* or *DMLR*
- **Core Thesis:** Across **both** tabular GBDTs and frozen LLMs, standard streaming benchmarks systematically overstate the benefit of complex drift adapters because base models and baselines (`River`, `CapyMOA`, bare `RAG-ICL`, uncalibrated zero-shot LLMs, unit-slope Ridge) are evaluated without an online 2-parameter recalibration layer (`Gupta & Ramdas, ICML 2023`):
  - **Tabular classification:** ~70% of headline gains over frozen LightGBM is 2-parameter online Platt scaling; plain sliding-window kNN (`SAM-kNN`) captures most of the remainder; UCI Covertype is largely a file-ordering autocorrelation artifact.
  - **Zero-shot LLMs (`Qwen2.5-3B`):** >90% of raw NLL reduction (`2.84 -> 0.223`) is 2-parameter recalibration; fixing a single frozen slope (`1.0 * m0 -> a * m0`) turns a 5/5 linear-head loss into a 6/6 win over an 11-expert kernel adapter.
  - **Where recalibration genuinely fails (the verified positive boundary):** (1) localized time-series regression residuals (Proposal 1), (2) black-box `m0 + phi_ext` synergy over recalibrated `RAG-ICL`, and (3) cross-style source retention (`FinBERT -> Auditor`) — published alongside our complete negative results (fraud lag-tempering blowup, Beijing PM2.5 / ETT sensor Ridge loss, 8/8 market direction null, early-label acquisition negative).
- **Why This Is the Safest, Highest-ROI Publication Path Today:**
  - Explicitly endorsed by the independent referee ([`review/reviewer-reply.md`](../../review/reviewer-reply.md), [`review/peer-review-tabular.md`](../../review/peer-review-tabular.md)).
  - Follows the proven template of high-citation empirical audit papers (e.g., Hammoud et al., CVPR 2023; Ghunaim et al., CVPR 2023).
  - **Structurally immune to negative results:** Whether TabReD / WildTime favor recalibration, online Ridge, or localized residual memory, the paper's contribution is mapping the exact empirical boundary honestly with valid temporal inference.
- **Work Required (~3–4 Weeks):** Build the untouched **TabReD** regression/classification runner + 1–2 real chronological text streams (`WildTime` / `JailbreaksOverTime`) + block-bootstrap CIs + positioning against `Gupta & Ramdas (ICML 2023)`, `SAM-kNN`, `Local Linear Forests`, `RanPAC`, `RAIL`, and `DuoCL`.

---

## Proposal 3 (Highest Conference Ceiling — *COLM / EMNLP / ICML / NeurIPS*, Gated by 48-Hour Kill-Test)
### *Density-Gated Black-Box Linear Sidecars vs. Recalibrated RAG-ICL and Online LoRA Under Real Chronological Drift*

- **Target Venues:** *COLM* / *EMNLP* / *ICML* / *NeurIPS* (Empirical / Methods Track)
- **Core Thesis:** Built directly on Gauntlet 3's two unpublished findings:
  1. **True Black-Box Sidecar (`m0 + external phi_ext`):** Unlike white-box frozen-head papers (`RanPAC`, `RAIL`, `F-OAL`, `DuoCL`), a 15-line calibrated linear head using only black-box LLM logprobs + a tiny 33M external embedder beats recalibrated `RAG-ICL` on 3/3 `Qwen2.5-3B` streams at a fraction of the prompt tokens and matches white-box `cls768` on FinBERT.
  2. **The Frozen-Adapter Forgetting Paradox & 1-Line Fix:** Contrary to the assumption that frozen backbones prevent forgetting, global linear sidecars (`CalLin_m0phi`) still forget **`-9.5 pp`** on formal news (`89.3% -> 79.8%`), nearly matching white-box `Online LoRA` (`78.3%`). A simple unsupervised **density/similarity gate**
     $$z(x) = a \cdot m_0(x) + g(\phi_{\text{ext}}(x)) \cdot (W \phi_{\text{ext}}(x) + b), \qquad g(\phi) \to 0 \text{ outside memory support}$$
     may recover **both** `CalLin`'s `0.490` target NLL *and* `U-RMA`'s `90%` cross-style retention with true $O(W)$ stateless unlearning and `<1 ms/query` CPU cost.
- **Mandatory 48-Hour Kill-Test BEFORE Committing:**
  - **Gate 1 (Half day):** Does density-gated `CalLin` strictly dominate `CalLin`, `U-RMA`, and `Online LoRA` simultaneously on `FinBERT (FinTwit -> Auditor)`?
  - **Gate 2 (1–2 days):** On 1–2 **untouched real-timestamped text streams** (`WildTime` HuffPost/arXiv or `JailbreaksOverTime`) with **both `Qwen2.5-3B` and `Qwen2.5-7B/14B`** under delayed labels, does `Density-Gated CalLin` still beat `RAG_ICL_Recal`, `GlobalRecal`, weekly refit, and causally tuned `Online LoRA`?
  - **If either gate fails:** Fold the honest scaling & chronological findings directly into **Proposal 2** (TMLR).

---

## Side-by-Side Comparison & Proposed Collaboration Split

| Dimension | Proposal 1: Time-Series Residual Regressors | Proposal 2: Recalibration Diagnostic Audit | Proposal 3: Black-Box Gated LLM Sidecars |
| :--- | :--- | :--- | :--- |
| **Fit to Time-Series Regression** | **Direct bullseye (10/10)** | **Strong (8/10)** — tabular TS is the core half | Moderate (5/10) — temporal drift inference |
| **Target Venue** | *TMLR / IJF / JMLR* | *TMLR / DMLR* | *COLM / EMNLP / ICML / NeurIPS* |
| **Estimated Acceptance Odds** | **55%–70%** *(if TabReD + lag checks hold)* | **65%–75%** *(robust to negative outcomes)* | **35%–50%** *(if 48h scale+drift gate passes)* |
| **Time to Submission-Ready** | 3–5 weeks | 3–4 weeks | 4–6 weeks *(after 48h gate)* |
| **Primary Scientific Risk** | Lagged AR/Ridge or TabReD nullifies residual gain | Reviewer asks for stronger positive method | `RAG_ICL_Recal` catches up at `7B–14B+` or real drift favors weekly refit |
| **Where Ofer Leads** | Delay/AR regime theory (`H1–H2`), state-space/Kalman/HAR/EWMA/lag baselines, ACF-valid block-bootstrap & Diebold-Mariano testing | Statistical methodology, TabReD temporal regression protocol, rigorous negative-result diagnosis | Temporal drift evaluation protocol, delay modeling, uncertainty quantification |
| **What We Bring Ready Today** | Reproducible Python package, RTX 3090 + tabular harness, Lean-checked `BinaryLossBudget`, all PR #29 review scripts | Complete audited tabular + LLM codebases, 7 regression & 6 LLM streams already verified | Full GPU harness (`Qwen`, `FinBERT`, `LoRA`, `RAG-ICL`), Gauntlet 3 codebase + 95% CI pipeline |

### Recommended First Conversation / Next 72 Hours
1. **Pick the anchor track:** Decide whether you are most excited to co-lead **Proposal 1** (deep time-series regression + delay/AR boundary on TabReD & spatiotemporal series) or **Proposal 2** (the broader TMLR diagnostic audit that absorbs Proposal 1's regression study cleanly either way).
2. **Design the TabReD + delay-sweep protocol together BEFORE running:** Freeze the exact dataset list, per-station AR/Ridge/Kalman/HAR baselines, delay grid ($\tau \in \{1\text{h}, 24\text{h}, 168\text{h}\}$), and block-bootstrap ACF rule upfront so the study is cleanly preregistered with zero post-hoc peeking.
3. **In parallel (48h GPU check on our side):** Run the 1-line density-gate + `WildTime` / `Qwen-7B` check for Proposal 3 so we know with hard numbers whether Proposal 3 is live or gets folded into Proposal 2.
