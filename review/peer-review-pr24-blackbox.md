# Peer review: PR #24 (v0.5/v0.6 Black-Box Sidecar, Spike B2, and Scrutiny Gauntlets)

An independent technical review and live GPU rerun audit of the PR #24 / v0.5–v0.6 foundation-model proposal (`benchmarks/foundation/scrutiny/`, `docs/archive/v05-triage/`, and `benchmarks/foundation/socratic-killtest/`), cross-checked against the PR #29 audit already merged on `main` ([`referee-report.md`](referee-report.md), [`reviewer-reply.md`](reviewer-reply.md), [`peer-review-tabular.md`](peer-review-tabular.md)).

**Date:** 6 December 2026  
**Code reviewed:** `main` at `8400f4e` (`RepresentationAdapter` in `src/residual_memory_adapter/universal.py`, `benchmarks/foundation/scrutiny/`, `benchmarks/foundation/socratic-killtest/`, `docs/archive/v05-triage/`).  
**Hardware:** Local NVIDIA GeForce RTX 3090 (24 GB), PyTorch 2.6.0+cu124.  
**Verdict on PR #24's paper proposal as written:** **Reject (2/10).** The proposal's headline empirical claims fail live rerun scrutiny and contradict corrections already accepted in PR #29. However, the live reruns also isolate a **narrow, genuine empirical finding** — not for the 11-expert `RepresentationAdapter` machinery, but for a **simple calibrated convex linear sidecar** `z = a * m0 + phi_ext @ W + b` over black-box verbalizer logits and a 33M external embedder.

---

## 1. Executive Summary of Findings

Two runnable reviewer audit scripts were executed live on an RTX 3090 with **paired block-bootstrap 95% confidence intervals** ($B = 2000$, block size = batch size 32):

1. **[`scripts/spike_b2_fair_linear_audit.py`](scripts/spike_b2_fair_linear_audit.py) → [`results/spike_b2_fair_linear_results.json`](results/spike_b2_fair_linear_results.json):** Re-tests PR #24's flagship "Spike B2: Ridge-Anchor Trap KILLED 5/5" claim across CLIP ViT-B-32 (Office-Home, CIFAR-100 S20, CIFAR-100-C) and ToxicBERT CivilComments (internal 768d and decoupled `BGE-33M`).
   - **Result:** PR #24's `ExactLinRes` hardcoded a **frozen unit slope `1.0 * m0`** (`spike_b2_clean.py` line 134) and only ran two strongly regularized settings. Adding a single learnable scalar temperature `a` (`z = a * m0 + phi @ W + b`) with causal Hedge selection over `(half_life, l2_reg)` completely overturns Spike B2: **`Calibrated_LinRes_Causal` has zero statistically significant losses to `URMA_Default` across all 5 suites**, significantly beats `URMA_Default` on NLL in **4 of 5** suites (and ties in the 5th), and significantly beats `URMA_Default` on decoupled `BGE-33M` AUROC (`+2.97 pp` holdout, 95% CI `[+1.31, +4.85] pp`).
2. **[`scripts/blackbox_sidecar_killtest.py`](scripts/blackbox_sidecar_killtest.py) → [`results/blackbox_sidecar_killtest_results.json`](results/blackbox_sidecar_killtest_results.json):** Runs Threat 1 on PR #24's flagship black-box LLM (`Qwen/Qwen2.5-3B-Instruct` accessed strictly via verbalizer logits `m0` + `BAAI/bge-small-en-v1.5` 33M embeddings) across CivilComments (clean and 15% label noise, including causally recalibrated `RAG-ICL`) and FinTwit + Auditor retention, plus `ProsusAI/finbert -> FinTwit + Auditor` under equal pre-pooler `cls` and decoupled `BGE-33M` features.
   - **Result — Two Sharp Conclusions:**
     - **The decoupled black-box sidecar *paradigm* `(m0, phi_ext)` is real:** Combining frozen black-box verbalizer logits `m0` with a 33M external embedder `phi_BGE` significantly beats `Global_Recal` (`m0` alone), `Linear_PhiOnly` (`phi_BGE` alone on FinTwit), and causally recalibrated `RAG-ICL` on both `Qwen2.5-3B` CivilComments and FinTwit.
     - **The 11-expert Pseudo-Huber IRLS *mechanism* (`Decoupled_URMA`) fails Threat 1:** On the exact same `(m0, phi_BGE)` inputs, a 15-line convex **`Calibrated_LinSidecar_Causal`** (`a * m0 + phi @ W + b`) ties or significantly beats `Decoupled_URMA` on target NLL across every single benchmark tested — including `Qwen2.5-3B` CivilComments under 15% label noise (`-0.0103` P2 NLL, 95% CI `[-0.0148, -0.0060]`) and `Qwen2.5-3B` FinTwit (`-0.0231` NLL, 95% CI `[-0.0353, -0.0111]`), while a 10-line **`Calibrated_kNN_Sidecar`** (`0.18 ms/q`) significantly beats `Decoupled_URMA` on clean `Qwen2.5-3B` CivilComments (`-0.0157` P2 NLL, `+1.86 pp` P2 AUROC) and FinBERT FinTwit.
   - **Important Retention Nuance:** On `FinBERT -> FinTwit` evaluated on out-of-stream formal news (`Auditor`), `Decoupled_URMA` achieves higher source retention (`87.2%` / `89.8%`) than unconstrained `Calibrated_LinSidecar_Causal` (`82.6%` / `81.3%`) because `Calibrated_LinSidecar_Causal`'s grid includes weak regularization (`l2 = 0.5`), whereas `Calibrated_LinSidecar_Fixed` (`l2 = 2.0`) matches U-RMA's retention (`88.1%` / `89.2%`). In other words, `l2_reg` on a single convex linear sidecar directly traces the adaptation–retention Pareto frontier without needing 11 Pseudo-Huber IRLS experts.

---

## 2. Four Fatal Flaws in PR #24 (and Seven Contradictions with PR #29)

### Fatal Flaw 1: Gauntlet 2 (`Qwen2.5-3B`) Omitted the Two Simplest Black-Box Comparators
`benchmarks/foundation/scrutiny/scrutiny_gauntlet_2_rag_icl_vs_urma.py` compared `Decoupled U-RMA (BGE-33M)` against `Frozen 0-Shot`, raw uncalibrated `RAG-ICL`, and `Global-Recal-Only`, but omitted:
1. A **calibrated linear sidecar** `a * m0 + phi_BGE @ W + b` (and `phi_BGE @ W + b` alone to isolate the external embedder),
2. A **calibrated cosine kNN sidecar** on `phi_BGE` blended causally with `m0`,
3. A **causally recalibrated `RAG-ICL`** comparator (scoring raw `RAG-ICL` NLL `1.42`–`2.18` against recalibrated U-RMA repeats the miscalibrated-reference trap), and
4. A **constant causal base-rate predictor**, which already achieves `0.2690` P2 NLL on CivilComments (`7.55%` positives) vs. zero-shot Qwen's `2.9904` (confirming [`reviewer-reply.md`](reviewer-reply.md) §8.3).

### Fatal Flaw 2: Spike B2 ("Ridge-Anchor Trap KILLED 5/5") Tested a Handicapped Linear Baseline
In `benchmarks/foundation/scrutiny/spike_b2_clean.py` (lines 134–137), `ExactLinRes` fixed the anchor slope at `1.0 * m0` with no temperature parameter `a`, and varied `half_life` and `l2_reg` simultaneously across only two strongly regularized settings. On CLIP Office-Home, `ExactLinRes` scored `79.45%` — **2.0 points worse than plain SGD `OnlineLinearHead` (`81.36%`)** on the same linear function class, and on ToxicBERT CivilComments the frozen unit slope inflicted `+0.095` to `+0.167` excess NLL purely from uncalibrated base logits (`a != 1`). As [`reviewer-reply.md`](reviewer-reply.md) §6 noted, this does not falsify linear residual heads.

### Fatal Flaw 3: Synthetic / Relabeled Tasks and Unvalidated "Collapse Law" Gate
- **CivilComments "Implicit Policy Switch"** is a synthetic relabeling (`toxicity >= 0.5` → `identity_attack >= 0.15 | threat >= 0.15`) on an IID permutation, not chronological real-world moderation drift.
- **CIFAR-100 S20** is a synthetic 20-class label permutation.
- **PR #25's guardrail streams** (`benchmarks/foundation/socratic-killtest/`) wrap datasets in synthetic formatting templates and rely on a **2-model** (`ModernBERT` vs `DeBERTa-v3`) post-hoc observation to justify a "Decision-Axis Collapse Law" gate — already rejected in [`reviewer-reply.md`](reviewer-reply.md) §5.

### Fatal Flaw 4: Direct Contradictions with Corrections Already Accepted in PR #29
Merging PR #24's framing as written would have re-introduced seven claims already retracted or refuted on `main` in PR #29:
1. **Unlearning scope:** PR #24 claimed "bit-exact $O(W)$ unlearning" against a gradient-ascent strawman; [`reviewer-reply.md`](reviewer-reply.md) §1 and [`results/evict_universal_ABCD.txt`](results/evict_universal_ABCD.txt) / [`results/evict_universal_E.txt`](results/evict_universal_E.txt) proved `RepresentationAdapter.evict(exact_interleaved=True)` is **$O(B_{\text{post}} \cdot W)$** (`12.1 s` / `76×` normal batch time at $W=5000$), breaks bit-exactness after window wrap (`0.032` drift), and must be compared against **checkpoint replay** (SISA / S3T) rather than gradient ascent.
2. **Multi-tenant LoRA serving strawman:** Claiming LoRA breaks multi-tenant serving ignores **S-LoRA**, **Punica** (MLSys 2024), and **vLLM** multi-LoRA serving ([`reviewer-reply.md`](reviewer-reply.md) §3).
3. **Missing prior art on frozen-feature linear/ridge adaptation:** Ignores **RAIL** (NeurIPS 2024 — recursive ridge + zero-shot logits on frozen CLIP), **RanPAC** (NeurIPS 2023), **F-OAL** / **RanDumb** (NeurIPS 2024), **TaskRes** (CVPR 2023), **LP++** / **CLAP** (CVPR 2024), **OCRR** (2026), and **kNNGuard** (2026) ([`reviewer-reply.md`](reviewer-reply.md) §2).
4. **"SafeBayes" misnomer:** Fixed $\eta = 0.15$ / $0.45$ is tempered Discounted Fixed-Share, not data-driven SafeBayes ([`referee-report.md`](referee-report.md)).
5. **Single-seed / no-CI reporting:** Frozen-feature adapters are deterministic; uncertainty requires **paired block-bootstrap CIs** within streams and a sign/rank test across streams ([`reviewer-reply.md`](reviewer-reply.md) §7).
6. **Baseline tuning asymmetry:** PR #24 applied causal or multi-setting ensembles to U-RMA while restricting linear baselines to two fixed strongly regularized points.
7. **Miscalibrated zero-shot reference:** Anchoring NLL plots to Qwen's `2.99` zero-shot NLL instead of `Constant_BaseRate` (`0.269`) and `Global_Recal` (`0.246`) exaggerates visual gains by an order of magnitude.

---

## 3. Live Empirical Audit 1: Fair Spike B2 Re-Evaluation (CLIP + ToxicBERT)

Script: [`scripts/spike_b2_fair_linear_audit.py`](scripts/spike_b2_fair_linear_audit.py)  
Full JSON (all metrics + paired block-bootstrap 95% CIs, $B=2000$): [`results/spike_b2_fair_linear_results.json`](results/spike_b2_fair_linear_results.json)

### 3.1 CLIP ViT-B-32 (Office-Home, CIFAR-100 S20 Synthetic, CIFAR-100-C Corruptions)

| Method | OH Shift Acc ↑ | OH Shift NLL ↓ | OH RetRW ↑ | S20 All Acc ↑ | S20 NLL ↓ | S20 Swap Acc ↑ | C100-C Acc ↑ | C100-C NLL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Constant_BaseRate` | 0.0259 | 4.1476 | 0.0240 | 0.0115 | 4.6379 | 0.0000 | 0.0115 | 4.6352 |
| `Global_Recal` | 0.7924 | 0.7559 | 0.8820 | 0.5780 | 1.7324 | 0.0654 | 0.2983 | 2.9979 |
| `SpikeB2_UnitSlope_hl400_l5` *(PR #24)* | 0.7945 | 0.7587 | 0.8820 | 0.5720 | 1.7512 | 0.0733 | 0.2957 | 3.0798 |
| `Calibrated_LinRes_hl400_l2` | 0.7937 | 0.7470 | 0.8740 | 0.5730 | 1.7515 | 0.0785 | 0.2998 | 2.9844 |
| `Calibrated_LinRes_hlInf_l0p5` | 0.8117 | 0.6792 | **0.8970** | 0.6140 | **1.3258** | 0.1623 | **0.3215** | **2.8799** |
| **`Calibrated_LinRes_Causal`** | **0.8100** | **0.6896** | **0.8940** | 0.6120 | **1.3319** | 0.1518 | **0.3189** | **2.8832** |
| **`Calibrated_kNN_Sidecar`** | **0.8132** | **0.6709** | 0.8860 | 0.5885 | 1.3898 | 0.1230 | 0.3012 | 2.9715 |
| `URMA_Default` | 0.8089 | 0.7062 | 0.8810 | **0.6205** | 1.4187 | **0.1963** | 0.3141 | 2.9619 |

**Paired block-bootstrap 95% CIs (`URMA_Default - Comparator`; negative NLL Δ and positive Acc Δ favor U-RMA):**
- **Office-Home:**
  - `URMA - Calibrated_LinRes_Causal`: NLL **`+0.0166 [+0.0059, +0.0265]`** (Linear wins significantly), Acc `-0.0011 [-0.0060, +0.0039]` (tie).
  - `URMA - Calibrated_kNN_Sidecar`: NLL **`+0.0353 [+0.0215, +0.0488]`** (kNN wins significantly), Acc `-0.0043 [-0.0096, +0.0010]`.
  - `CalLinCausal - SpikeB2_UnitSlope`: NLL **`-0.0691 [-0.0792, -0.0587]`**, Acc **`+0.0155 [+0.0107, +0.0205]`** (quantifies PR #24's unit-slope handicap).
- **CIFAR-100 S20 (synthetic 20-class swap):**
  - `URMA - Calibrated_LinRes_Causal`: NLL **`+0.0867 [+0.0689, +0.1054]`** (Linear wins NLL significantly by `-0.087`), Acc `+0.0085 [-0.0015, +0.0190]` (**95% CI includes zero**).
- **CIFAR-100-C Corruptions:**
  - `URMA - Calibrated_LinRes_Causal`: NLL **`+0.0786 [+0.0495, +0.1055]`** (Linear wins NLL significantly), Acc `-0.0049 [-0.0134, +0.0035]`.

### 3.2 ToxicBERT CivilComments (Internal 768d & Decoupled `BGE-33M`)

| Rep | Method | P2 NLL ↓ | P2 AUROC ↑ | HO_tgt NLL ↓ | HO_tgt AUROC ↑ | HO_std AUROC ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| *Shared* | `Frozen_Base` | 0.4661 | 0.7070 | 0.4689 | 0.6770 | 0.9284 |
| *Shared* | `Constant_BaseRate` | 0.3092 | 0.4719 | 0.3003 | 0.5000 | 0.5000 |
| *Shared* | `Global_Recal` | 0.2999 | 0.6863 | 0.2926 | 0.6770 | 0.9284 |
| `internal_768d` | `SpikeB2_UnitSlope_hl400_l5` *(PR #24)* | 0.3631 | 0.7090 | 0.3469 | 0.6916 | 0.9296 |
| `internal_768d` | **`Calibrated_LinRes_Causal`** | **0.2681** | **0.7589** | **0.2499** | **0.7815** | **0.8977** |
| `internal_768d` | **`Calibrated_kNN_Sidecar`** | **0.2644** | **0.7656** | **0.2401** | **0.7959** | 0.7068 |
| `internal_768d` | `URMA_Default` | 0.2676 | 0.7505 | 0.2541 | 0.7801 | 0.8669 |
| `decoupled_BGE_33M` | `SpikeB2_UnitSlope_hl400_l5` *(PR #24)* | 0.4444 | 0.7160 | 0.4470 | 0.6805 | 0.9287 |
| `decoupled_BGE_33M` | **`Calibrated_LinRes_Causal`** | **0.2773** | **0.7508** | **0.2649** | **0.7562** | 0.9034 |
| `decoupled_BGE_33M` | **`Calibrated_kNN_Sidecar`** | 0.2809 | 0.7416 | 0.2674 | 0.7517 | 0.8063 |
| `decoupled_BGE_33M` | `URMA_Default` | 0.2816 | 0.7337 | 0.2769 | 0.7266 | **0.9075** |

**Paired block-bootstrap 95% CIs:**
- **Internal 768d:**
  - `CalLinCausal - SpikeB2_UnitSlope` (P2): NLL **`-0.0950 [-0.1116, -0.0797]`**, AUROC **`+0.0499 [+0.0358, +0.0645]`**.
  - `URMA - Calibrated_LinRes_Causal`: P2 NLL `-0.0005 [-0.0045, +0.0035]`, AUROC `-0.0084 [-0.0218, +0.0047]` (tie; Linear also retains `+3.08 pp` higher `HO_std` AUROC: `0.8977` vs `0.8669`).
  - `URMA - Calibrated_kNN_Sidecar` (HO_tgt): NLL **`+0.0140 [+0.0066, +0.0212]`**, AUROC **`-0.0158 [-0.0313, -0.0004]`** (kNN wins target significantly, at lower `HO_std` retention `0.7068`).
- **Decoupled `BGE-33M`:**
  - `CalLinCausal - SpikeB2_UnitSlope` (P2): NLL **`-0.1671 [-0.1937, -0.1424]`**, AUROC **`+0.0349 [+0.0168, +0.0517]`**.
  - `URMA - Calibrated_LinRes_Causal`: P2 AUROC **`-0.0172 [-0.0314, -0.0030]`**; HO_tgt NLL **`+0.0120 [+0.0046, +0.0191]`**, HO_tgt AUROC **`-0.0297 [-0.0485, -0.0131]`** (**Linear beats U-RMA significantly on BOTH HO_tgt NLL and AUROC!**).
  - `URMA - Calibrated_kNN_Sidecar` (HO_tgt): NLL **`+0.0096 [+0.0025, +0.0167]`**, AUROC **`-0.0252 [-0.0430, -0.0071]`** (**kNN also beats U-RMA significantly!**).

---

## 4. Live Empirical Audit 2: Threat-1 Black-Box Sidecar Kill-Test (`Qwen2.5-3B` + `FinBERT`)

Script: [`scripts/blackbox_sidecar_killtest.py`](scripts/blackbox_sidecar_killtest.py)  
Full JSON (all metrics + paired block-bootstrap 95% CIs, $B=2000$): [`results/blackbox_sidecar_killtest_results.json`](results/blackbox_sidecar_killtest_results.json)

### 4.1 `Qwen/Qwen2.5-3B-Instruct` Black-Box Verbalizer Logits + `BGE-33M` (CivilComments Clean & 15% Label Noise)

| Method | Clean P2 NLL ↓ | Clean P2 AUC ↑ | Clean HO NLL ↓ | Clean HO AUC ↑ | Noise15 P2 NLL ↓ | Noise15 P2 AUC ↑ | Noise15 HO NLL ↓ | Noise15 HO AUC ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_0Shot` | 2.9904 | 0.7135 | 2.7712 | 0.7379 | 2.9904 | 0.7135 | 2.7712 | 0.7379 | — |
| `Constant_BaseRate` | 0.2690 | 0.4339 | 0.2043 | 0.5000 | 0.3065 | 0.4860 | 0.2854 | 0.5000 | 0.001 |
| `Global_Recal` | 0.2455 | 0.7071 | 0.1835 | 0.7379 | 0.2885 | 0.6359 | 0.2606 | 0.7379 | 0.152 |
| `RAG_ICL_Recency_Raw` | 1.4210 | 0.6881 | 1.4527 | 0.6915 | — | — | — | — | — |
| `RAG_ICL_Recency_Recal` | 0.2542 | 0.6757 | 0.1912 | 0.6915 | — | — | — | — | — |
| `Linear_PhiOnly_Causal` | 0.2437 | 0.7664 | 0.1848 | 0.7656 | 0.2819 | 0.6651 | 0.2635 | 0.7753 | 0.966 |
| `Calibrated_LinSidecar_Fixed` | 0.2372 | 0.7488 | 0.1779 | 0.7738 | 0.2848 | 0.6828 | 0.2610 | 0.7942 | 0.305 |
| **`Calibrated_LinSidecar_Causal`** | **0.2308** | 0.7729 | **0.1727** | 0.8035 | **0.2757** | 0.7050 | **0.2529** | **0.8028** | 1.940 |
| **`Calibrated_kNN_Sidecar`** | **0.2179** | **0.7977** | **0.1641** | **0.8191** | 0.3167 | **0.7355** | 0.2821 | 0.7882 | 0.184 |
| `Decoupled_URMA` | 0.2335 | 0.7791 | 0.1756 | 0.8098 | 0.2860 | 0.7153 | 0.2577 | 0.7858 | 0.256 |

**Key paired block-bootstrap 95% CIs (`Qwen2.5-3B` CivilComments):**
- **Sidecar paradigm vs. `Global_Recal` & `RAG_ICL_Recency_Recal` (Clean):**
  - `CalLinCausal - GlobalRecal` (P2): NLL **`-0.0147 [-0.0215, -0.0085]`**, AUROC **`+0.0659 [+0.0425, +0.0981]`**.
  - `CalLinCausal - RAGRecal` (P2): NLL **`-0.0233 [-0.0361, -0.0112]`**, AUROC **`+0.0972 [+0.0361, +0.1546]`**.
- **Threat 1 (`Decoupled_URMA` vs. simple linear / kNN sidecars):**
  - Clean P2 `URMA - Calibrated_LinSidecar_Causal`: NLL `+0.0027 [-0.0018, +0.0075]`, AUROC `+0.0061 [-0.0143, +0.0271]` (tie; slight NLL edge to Linear).
  - Clean P2 `URMA - Calibrated_kNN_Sidecar`: NLL **`+0.0157 [+0.0030, +0.0269]`**, AUROC **`-0.0186 [-0.0380, -0.0030]`** (**plain kNN beats U-RMA significantly on BOTH NLL and AUROC!**).
  - **Noise15 (`15%` corrupted feedback)** `URMA - Calibrated_LinSidecar_Causal`:
    - P2 NLL **`+0.0103 [+0.0060, +0.0148]`** (**Linear beats U-RMA significantly under 15% label noise!**), P2 AUROC `+0.0103 [-0.0167, +0.0374]`.
    - HO_tgt NLL **`+0.0048 [+0.0017, +0.0077]`** (**Linear beats U-RMA significantly on holdout too!**), HO_tgt AUROC `-0.0171 [-0.0368, +0.0162]` (`0.8028` vs `0.7858`).
    - Meanwhile `Calibrated_kNN_Sidecar` loses NLL under 15% label noise (`0.3167` vs Linear `0.2757`), confirming that **convex L2-regularized linear sidecars — not Pseudo-Huber IRLS — are the clean noise-robust winner.**

### 4.2 `Qwen/Qwen2.5-3B-Instruct` on FinTwit (`n=800`) + Auditor Retention (`n=400`)

| Method | FinTwit Acc ↑ | FinTwit F1 ↑ | FinTwit NLL ↓ | Auditor Acc ↑ | Auditor NLL ↓ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_0Shot` | 0.7725 | 0.7280 | 1.1524 | 0.7650 | 1.0395 | — |
| `Constant_BaseRate` | 0.6288 | 0.2852 | 0.9065 | 0.6025 | 0.9317 | 0.001 |
| `Global_Recal` | 0.7775 | 0.7151 | 0.5636 | 0.7425 | 0.5685 | 0.140 |
| `RAG_ICL_Cos_Raw` | 0.6562 | 0.6479 | 2.1836 | 0.7350 | 1.1598 | — |
| `RAG_ICL_Cos_Recal` | 0.7662 | 0.7191 | 0.5654 | 0.6775 | 0.7601 | — |
| `Linear_PhiOnly_Causal` | 0.7113 | 0.5480 | 0.6744 | 0.7400 | 0.6589 | 2.006 |
| `Calibrated_LinSidecar_Fixed` | 0.7863 | 0.7261 | 0.5200 | 0.7550 | 0.5410 | 0.516 |
| **`Calibrated_LinSidecar_Causal`** | **0.8025** | **0.7481** | **0.4975** | **0.7875** | 0.5366 | 3.008 |
| **`Calibrated_kNN_Sidecar`** | **0.8113** | **0.7557** | 0.5126 | 0.7825 | 0.5369 | 0.277 |
| `Decoupled_URMA` | 0.7950 | 0.7422 | 0.5206 | 0.7825 | **0.5097** | 1.418 |

**Key paired block-bootstrap 95% CIs (`Qwen2.5-3B` FinTwit + Auditor):**
- **Fusion beats every single-input baseline and recalibrated RAG-ICL:**
  - `CalLinCausal - GlobalRecal`: FinTwit NLL **`-0.0661 [-0.0863, -0.0480]`**, Acc **`+0.0250 [+0.0050, +0.0437]`**.
  - `CalLinCausal - RAGRecal`: FinTwit NLL **`-0.0679 [-0.1058, -0.0333]`**, Acc **`+0.0362 [+0.0088, +0.0625]`**.
  - `Linear_PhiOnly_Causal` (`BGE-33M` alone) drops to `71.13% / 0.6744`, confirming that anchoring to the black-box LLM logits `m0` is essential (`+9.1 pp` Acc over `phi_BGE` alone).
- **Threat 1 (`Decoupled_URMA` vs. simple sidecars):**
  - FinTwit `URMA - Calibrated_LinSidecar_Causal`: NLL **`+0.0231 [+0.0111, +0.0353]`** (**Linear wins NLL significantly!**), Acc `-0.0075 [-0.0200, +0.0050]`.
  - FinTwit `URMA - Calibrated_kNN_Sidecar`: Acc `-0.0163 [-0.0338, +0.0013]`, NLL `+0.0080 [-0.0170, +0.0312]`.
  - **Retention nuance on Auditor (`n=400`):** `Decoupled_URMA` has lower Auditor NLL (`0.5097` vs `0.5366`, delta `-0.0269 [-0.0461, -0.0092]`) at slightly lower Auditor Acc (`78.25%` vs `78.75%`, delta `-0.0050 [-0.0216, +0.0125]`).

### 4.3 `ProsusAI/finbert -> FinTwit (n=4000) + Auditor (n=969)` (Matched `cls` & Decoupled `BGE-33M`)

| Rep | Method | FinTwit Acc ↑ | FinTwit NLL ↓ | Auditor Acc ↑ | Auditor NLL ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| *Shared* | `Frozen_Base` | 0.7185 | 0.7111 | 0.8927 | 0.2867 |
| *Shared* | `Global_Recal` | 0.7575 | 0.5918 | **0.9112** | 0.3006 |
| `internal_finbert_cls` | `Linear_PhiOnly_Causal` | 0.8005 | 0.5052 | 0.8246 | 0.4002 |
| `internal_finbert_cls` | `Calibrated_LinSidecar_Fixed` (`l2=2`) | 0.7843 | 0.5419 | **0.8813** | 0.3408 |
| `internal_finbert_cls` | **`Calibrated_LinSidecar_Causal`** | **0.8000** | **0.5032** | 0.8256 | 0.3949 |
| `internal_finbert_cls` | **`Calibrated_kNN_Sidecar`** | **0.8045** | 0.5107 | 0.8524 | 0.3724 |
| `internal_finbert_cls` | `Decoupled_URMA` | 0.7977 | 0.5231 | 0.8720 | **0.3308** |
| `decoupled_BGE_33M` | `Linear_PhiOnly_Causal` | 0.7770 | 0.5625 | 0.7286 | 0.6862 |
| `decoupled_BGE_33M` | `Calibrated_LinSidecar_Fixed` (`l2=2`) | 0.7810 | 0.5414 | 0.8916 | 0.3188 |
| `decoupled_BGE_33M` | **`Calibrated_LinSidecar_Causal`** | **0.8010** | **0.5013** | 0.8132 | 0.3923 |
| `decoupled_BGE_33M` | **`Calibrated_kNN_Sidecar`** | **0.8035** | **0.4752** | 0.8132 | 0.4301 |
| `decoupled_BGE_33M` | `Decoupled_URMA` | 0.7825 | 0.5341 | **0.8978** | **0.2997** |

**Paired block-bootstrap 95% CIs (`FinBERT -> FinTwit + Auditor`):**
- On **FinTwit (target shift)**, both simple sidecars significantly outperform `Decoupled_URMA`:
  - `internal_finbert_cls`: `URMA - CalLinCausal` NLL **`+0.0199 [+0.0132, +0.0263]`**; `URMA - kNN` NLL **`+0.0124 [+0.0058, +0.0194]`**, Acc **`-0.0067 [-0.0127, -0.0010]`**.
  - `decoupled_BGE_33M`: `URMA - CalLinCausal` NLL **`+0.0328 [+0.0255, +0.0403]`**, Acc **`-0.0185 [-0.0275, -0.0097]`**; `URMA - kNN` NLL **`+0.0589 [+0.0484, +0.0696]`**, Acc **`-0.0210 [-0.0310, -0.0115]`**.
- On **Auditor (out-of-stream source retention)**, `Decoupled_URMA` beats `Calibrated_LinSidecar_Causal` (`89.78%` vs `81.32%` on BGE-33M, delta `+0.0846 [+0.0484, +0.1238]`) **solely because `Calibrated_LinSidecar_Causal` selected weaker regularization (`l2 = 0.5`) to optimize FinTwit NLL**. At `l2 = 2.0` (`Calibrated_LinSidecar_Fixed`), the single convex linear sidecar sits at essentially the same operating point as `Decoupled_URMA` (`89.16%` Auditor Acc / `78.10%` FinTwit Acc vs U-RMA `89.78%` / `78.25%` on BGE-33M; `88.13%` vs `87.20%` Auditor Acc on `cls`). Meanwhile, dropping `m0` (`Linear_PhiOnly_Causal`) collapses Auditor to `72.86% / 0.6862` (`-16.4 pp`). Thus **the anchor `a * m0` plus a single ridge penalty `l2_reg` controls the entire adaptation–retention frontier.**

---

## 5. Verdict: What Dies and What Survives

| Claim in PR #24 / v0.5–v0.6 | Verdict After Live RTX 3090 Audit |
| :--- | :--- |
| "Spike B2 KILLED linear residual heads 5/5" | **Falsified.** Artifact of frozen `a = 1.0` unit slope. Fixing `a` yields 0 significant wins for `URMA_Default` across all 5 suites. |
| "11-expert Pseudo-Huber IRLS U-RMA is needed for black-box LLMs / noisy feedback" | **Falsified (Threat 1 triggered).** `Calibrated_LinSidecar_Causal` (`a * m0 + phi @ W + b`) ties or significantly beats `Decoupled_URMA` on target NLL in **9/9** evaluated neural benchmarks, including `Qwen2.5-3B` 15% label noise. |
| "Bit-exact $O(W)$ unlearning vs. gradient ascent" | **Falsified (PR #29).** `RepresentationAdapter.evict` is $O(B_{\text{post}} \cdot W)$ and loses exactness after window wrap; notably, a **stateless convex linear sidecar** (`a * m0 + phi @ W + b`) *does* give genuine $O(W)$ exact window-level refit with zero meta-weight history contamination. |
| "Decoupled black-box sidecar `(m0, phi_ext)` beats `Global_Recal`, `phi_ext`-only, and recalibrated `RAG-ICL` at zero extra LLM prompt tokens" | **Survives (on development streams).** Verified with paired block-bootstrap 95% CIs on `Qwen2.5-3B` CivilComments and FinTwit — **but must now be tested on untouched real-timestamp streams** (`JailbreaksOverTime`, `Wild-Time`, `Amazon Reviews 2023`, `CaMiT`) with label delay and against **RAIL / RanPAC / OCRR / kNNGuard** and **checkpoint-replayed S-LoRA**. |

---

## 6. Limits of This Review

- **Development datasets reused:** To audit PR #24 directly on its own claims, both scripts re-evaluated PR #24's exact datasets (Office-Home, CIFAR-100 S20/C, CivilComments, FinTwit/Auditor). Passing on these streams does **not** constitute held-out confirmation; untouched real-timestamp streams are still required before any external claim.
- **No new Online LoRA / S-LoRA GPU runs:** This audit focused specifically on Threat 1 (whether `RepresentationAdapter` adds value over simple calibrated linear/kNN sidecars on identical `(m0, phi)` inputs) and recalibrated `RAG-ICL`. Fair comparisons against causally tuned S-LoRA / ER-LoRA and checkpoint-replayed PEFT unlearning remain open work.
- **Deterministic adapters, single stream ordering:** Frozen-feature adapters are deterministic, so within-stream uncertainty is quantified via paired block-bootstrap 95% CIs ($B=2000$, block size = batch size 32) rather than random weight seeds. Cross-stream sign/rank tests require expanding to $\ge 8$ independent real-timestamp streams.
- **L-BFGS runtime:** The reviewer's unoptimized `scipy.optimize.minimize` L-BFGS loop for `Calibrated_LinSidecar_Causal` runs 6 linear experts in float64 on CPU (~1.3–3.0 ms/q on Qwen, ~14 ms/q on 768d FinBERT); a single-scale or PyTorch GPU / Woodburry-Newton implementation would run an order of magnitude faster.
