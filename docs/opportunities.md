# Immediate Next Steps, Research Opportunities, and ROI Triage

**Status:** Active Post-Audit Roadmap (synced with PR #29 [`review/peer-review-tabular.md`](../review/peer-review-tabular.md), [`review/reviewer-reply.md`](../review/reviewer-reply.md), and the live RTX 3090 Threat-1 audit [`review/peer-review-pr24-blackbox.md`](../review/peer-review-pr24-blackbox.md))  
**Scope:** Replaces pre-audit hypotheses with concrete, immediately executable next steps grounded in verified evidence, separating what survived scrutiny from what is retired.

---

## 1. Honest Triage After PR #29 and the Live RTX 3090 Audit

### Retired Directions (Do Not Invest Further)
- **Retired — 11-expert Pseudo-Huber IRLS `RepresentationAdapter` ("U-RMA") as a neural method paper:** Live RTX 3090 reruns ([`review/peer-review-pr24-blackbox.md`](../review/peer-review-pr24-blackbox.md)) triggered Threat 1 across all 9 audited neural benchmarks (`CLIP` Office-Home/S20/C100-C, `ToxicBERT` internal & `BGE-33M`, `Qwen2.5-3B` CivilComments clean & 15% noise + FinTwit, `FinBERT` internal & `BGE-33M`). Once a simple convex linear sidecar `z = a * m0 + phi @ W + b` gets a learnable temperature `a`, `URMA_Default` has **0 statistically significant target-NLL wins** and loses significantly on `CLIP` (3/3), `ToxicBERT BGE-33M`, `Qwen2.5-3B` 15% label noise, `Qwen2.5-3B` FinTwit, and `FinBERT` FinTwit.
- **Retired — PR #24 Spike B2 ("Ridge-Anchor Trap KILLED 5/5"):** Proven to be an artifact of freezing `a = 1.0` (`spike_b2_clean.py` line 134).
- **Retired — GBDT classification "residual memory" headline:** ~70% of the headline LogLoss drop over frozen LightGBM is 2-parameter online Platt recalibration, and removing all 7 tree-leaf residual experts moves 8-stream mean LogLoss by only `+1.5%` (`0.3283 -> 0.3332`).
- **Retired — PR #20/#22/#25 `Laya` early-stopping & "System 1.5" draft:** `NoEarlyStop` (`44.68%`) beats all adaptive early-stopping policies, PR #25 independently killed `Laya` (`N8`), and earlier trajectories lacked committed runner code.
- **Retired — Post-hoc "Decision-Axis Collapse Law" framing:** Rested on 7 rows from 4 models (and later 2 guardrail models in PR #25); calling it a "law" is unsustainable without preregistered validation across $\sim 10$ unseen models.
- **Retired — TabPFN-specific residual memory paper:** Crowded by Wang et al. (arXiv:2609.12136, Sept 2026) and context-refresh studies (arXiv:2610.05352) on TabReD, while `Anchored-SW` already beat U-RMA on 5/8 streams.
- **Retired — Strawman comparisons:** Never compare against gradient-ascent unlearning (compare against checkpoint replay / SISA / S3T at equal exactness), never claim LoRA breaks multi-tenant serving (cite S-LoRA / Punica / vLLM multi-LoRA), and never headline NLL gains against a miscalibrated zero-shot model (`2.99` vs. constant base rate `0.269`).

### What Actually Survives Scrutiny
1. **Tabular regression residuals + online recalibration diagnostic (`peer-review-tabular.md`):** On the 7 tabular regression development streams, local residual experts add a **1%–16% (median 4.9%) RMSE reduction** over online global recalibration and a **median 3.7% RMSE reduction** over periodic all-data retraining plus recalibration — and held on Bike Sharing under weekly-delay lag features (`review/scripts/bike_lag_check.py`). Paired with `BinaryLossBudget` / `FrozenAdaptiveMixture` (Lean 4 proved $\ln 2$ excess cap) and the negative held-out audits, this is the **strongest, cleanest evidence in the repository today**.
2. **Decoupled black-box sidecar *paradigm* `(m0, phi_ext)` using a simple convex calibrated linear head (`a * m0 + phi_ext @ W + b`):** On `Qwen2.5-3B`, fusing black-box verbalizer logits `m0` with a 33M external embedder `phi_BGE` significantly beats `Global_Recal`, `Linear_PhiOnly` (FinTwit), and causally recalibrated `RAG-ICL` at zero extra LLM prompt tokens — **and** a stateless convex linear sidecar (`a * m0 + phi @ W + b`) naturally gives true $O(W)$ exact window refit without meta-weight contamination, with `l2_reg` directly tracing the adaptation–retention Pareto frontier. *(Must still be validated on untouched real-timestamp streams against RAIL/RanPAC/OCRR/kNNGuard.)*

---

## 2. Immediate Next Steps (Next 2–3 Weeks, In Priority Order)

Do these **before** drafting or revising any paper manuscript. Every item has an explicit pass/kill gate.

### Step 1 (Highest Priority — Decides the Tabular Paper): Held-Out Tabular Regression Confirmation (`peer-review-tabular.md` #1–#3)
1. **Run $\ge 8$ untouched real-timestamp regression streams** (e.g., **TabReD** regression splits, never used in development) comparing:
   - `Frozen GBDT`, `Constant_BaseRate`, `Global_Recal` (fast + slow), `Retrain + Global_Recal` (all-data refit + online recalibration), `3-Expert RMA` (frozen + recal + 1 residual expert), and `Full RMA` (+ `regression_mixture="gram"`).
2. **Add per-station lag features + online ridge forecaster** on `Toulouse_Bikes` and `UK_Air_Quality_PM10` (matching `review/scripts/bike_lag_check.py`), and explain why same-information ridge won the held-out Beijing PM2.5 / ETT sensor audit.
3. **Add paired block-bootstrap 95% CIs within every stream and a cross-stream sign/rank test** (counting each dataset once, never tripling counts across LightGBM/CatBoost/XGBoost).
   - **Pass gate:** Paired block-bootstrap CIs exclude zero on a majority of unseen TabReD streams with median gain $\ge 3\%$ over `Retrain + Global_Recal`.
   - **Kill gate:** Gains shrink to noise on held-out timestamps (as on the sensor audit) → publish the honest diagnostic + negative-results paper without claiming a general regression win.

### Step 2 (Immediate Library Safety & Simplification — 2–3 Days)
1. **Make `lag_anchor="frozen"` the default in `ResidualMemoryAdapter` (`online.py`)** (or remove the neutral-anchor lag-tempering heuristic that caused the `17×` LogLoss blowup on European card fraud), then rerun card fraud and BankSim to confirm zero material regressions vs. frozen.
2. **Expose a clean, standalone `CalibratedLinearSidecar` (`z = a * m0 + phi @ W + b`)** in `src/residual_memory_adapter/` (with optional causal Hedge over `(half_life, l2_reg)` and exact stateless $O(W)$ window eviction), reflecting what actually won the RTX 3090 audit.
3. **Test a 3-expert tabular regression configuration** (frozen, 1 recalibrator, 1 residual expert) against the 12-expert bank on held-out streams (`peer-review-tabular.md` #4) and prune dead experts if the 3-expert version matches.
4. **Update the tabular regression benchmark suite** to replace the handicapped 4k-window `Wt-Retrain` baseline with all-data `Retrain + Global_Recal` (`peer-review-tabular.md` #7).

### Step 3 (Decides Whether a Neural Black-Box Sidecar Paper Exists — 1–2 Weeks)
Test the **simplified** calibrated linear sidecar (`a * m0 + phi_ext @ W + b`) + `Calibrated_kNN_Sidecar` on **untouched real-timestamp streams** (zero synthetic relabeling, zero template wrapping):
1. **Benchmarks:** `JailbreaksOverTime` (arXiv:2504.19440), `Wild-Time` (Yao et al., NeurIPS 2022), `Amazon Reviews 2023` chronological splits, and `CaMiT` (NeurIPS 2025 D&B), evaluated under **realistic label delay** (Csaba et al., NeurIPS 2024: $D \in \{0, 5, 20\}$ batches).
2. **Fair comparators (same causal tuning rule for all):** `Constant_BaseRate`, `Global_Recal`, `Linear_PhiOnly`, `CalibratedLinearSidecar`, `CalibratedKNNSidecar`, **RAIL** (NeurIPS 2024) / **RanPAC** (NeurIPS 2023) / **OCRR** & **kNNGuard** (2026), recalibrated `RAG-ICL`, and (where weights are accessible) causally tuned **S-LoRA / ER-LoRA** + **checkpoint-replay unlearning (SISA / S3T)** at equal exactness.
3. **Pass gate:** `CalibratedLinearSidecar` beats `Global_Recal`, `Linear_PhiOnly`, and recalibrated `RAG-ICL` with paired block-bootstrap 95% CIs excluding zero across a majority of untouched chronological streams, while matching or Pareto-dominating causally tuned LoRA on retention, latency, and exact window refit cost.
4. **Kill gate:** On real chronological text/multimodal shifts, either `Global_Recal` / `Linear_PhiOnly` matches the sidecar, or causally tuned S-LoRA with checkpoint replay dominates cleanly → retire the neural paper track and focus on Opportunity 1 (Tabular) and Opportunity 3 (Software).

---

## 3. Ranked Research Opportunities & Dispassionate ROI Matrix

### Opportunity 1 (Strongest Evidence Today — Recommended Primary Target): Tabular Recalibration, Regression Residuals, and Loss-Budget Diagnostic Paper
- **Target venue:** **TMLR** or **DMLR** (venues that value empirical rigor, careful ablations, and negative results over novelty theater).
- **Core thesis:**
  1. ~70% of frozen tabular classification drift gains come from 2-parameter online Platt recalibration (positioned cleanly against Gupta & Ramdas, ICML 2023, and SAM-kNN, Losing et al. 2016).
  2. Where local residual correction *genuinely* adds value: temporal regression streams with short-term structure (`+1%–16%`, median `3.7%` vs. retrained+recalibrated on dev streams — contingent on Step 1 TabReD confirmation; positioned against Local Linear Forests and MoDeVa 2.0 `residual_gnw`).
  3. Where adaptation fails (first-class negative results): held-out fraud queues (`17×` lag-tempering trap and `lag_anchor="frozen"` fix), peer sensor networks (same-information ridge wins), financial direction (training constant wins 8/8), and value-of-information acquisition.
  4. `FrozenAdaptiveMixture` and `BinaryLossBudget` (Lean 4 proved $\ln 2$ cumulative excess log-loss cap) as the operational safety mechanism when deployment cannot trust unconstrained adaptation.

### Opportunity 2 (High Upside, Unconfirmed on Untouched Chronological Data): "Embarrassingly Simple" Black-Box Logit Sidecars (`a * m0 + phi_ext @ W + b`)
- **Target venue:** **ICML / NeurIPS / ICLR / MLSys / COLM** *(only if Step 3 passes on untouched real-timestamp streams)*.
- **Core thesis (pivoted to simplicity after Threat 1):** For black-box API / quantized / multi-tenant LLMs where hidden states and weights are inaccessible, a **15-line convex calibrated linear sidecar** combining black-box verbalizer logits `m0` with a frozen 33M external embedder `phi_ext` beats recalibrated `RAG-ICL`, `Global_Recal`, and `phi_ext`-only at zero extra prompt tokens, traces the adaptation–retention frontier via a single `l2_reg` knob, handles 15% label noise better than kNN or IRLS, and supports genuine $O(W)$ exact window eviction via stateless convex refit.
- **Hard requirement:** Must differentiate clearly from RAIL (NeurIPS 2024), OCRR (2026), and kNNGuard (2026) on **real chronological streams with label delay**.

### Opportunity 3 (Solid Secondary Output): Lean, Honest Open-Source Library & Software Note
- **Target venue:** **JMLR MLOSS** or **JOSS** (after Step 2 cleanup).
- **Scope:** Clean CPU library for wrapping frozen GBDTs (`ResidualMemoryAdapter`, `FrozenAdaptiveMixture`, `BinaryLossBudget` with Lean 4 CI checks) plus the pared-down `CalibratedLinearSidecar` for `(m0, phi)` predictors, with honest documentation of exact eviction boundaries and latency.

### Opportunity 4 (Optional Mechanistic Follow-Up — Only If Preregistered at Scale): Representation Geometry & Layer-Depth Selection
- Only pursue if preregistered on an immutable commit hash across **$\sim 10$ unseen pretrained backbones** (`DeBERTa-v3`, `Llama-3.2`, `SigLIP`, `DINOv2`, etc.) and shown to beat a trivial **200-label linear probe across layers** ([`review/reviewer-reply.md`](../review/reviewer-reply.md) §5).

| Path | Target Venue | Est. Acceptance Odds | Effort | Recommendation |
| :--- | :--- | :---: | :---: | :--- |
| **Do Not Pursue:** PR #24 / v0.5–v0.6 U-RMA draft, Spike B2, `Laya`, or "Universal 4-Paradigm" drafts | NeurIPS / ICML / ICLR | `< 5%` | High | **Stop.** Contradicted by live RTX 3090 audit and PR #29. |
| **Opportunity 1:** Tabular Recalibration, Regression Residuals & Loss-Budget Diagnostic Paper *(after Step 1 TabReD confirmation)* | TMLR / DMLR | `65%–80%` | Med (2–3 wks) | **Primary immediate track.** Strongest existing evidence; lowest risk. |
| **Opportunity 2:** Simple Black-Box Logit Sidecar (`a * m0 + phi_ext @ W + b`) *(only if Step 3 passes on untouched chronological streams)* | NeurIPS / ICML / MLSys / COLM | `35%–55%` *(if Step 3 passes)* | Med–High (4–6 wks) | **Pivot to simplicity.** Drop 11-expert U-RMA framing; run Step 3 kill-test first. |
| **Opportunity 3:** Pared-down Library + Lean-Verified Budget Wrapper | JMLR MLOSS / JOSS | `70%+` | Low (1–2 wks) | **Execute Step 2 now** regardless of paper track. |
| **Opportunity 4:** Preregistered Layer-Depth Diagnostic ($\sim 10$ unseen models) | Workshop / Track | `25%–40%` | Med | **Defer** unless it beats a 200-label probe. |
