# Gauntlet 3: Threat 1 Missing-Baseline Kill-Test (`Qwen2.5-3B` & `FinBERT`)

**Runner:** [`scrutiny_gauntlet_3_threat1_killtest.py`](../../../benchmarks/foundation/scrutiny/scrutiny_gauntlet_3_threat1_killtest.py)  
**Complete Artifact:** [`results/scrutiny_3_threat1_killtest.json`](../../../benchmarks/foundation/scrutiny/results/scrutiny_3_threat1_killtest.json)  
**Figure Generator:** [`generate_threat1_figure.py`](../../../benchmarks/foundation/scrutiny/generate_threat1_figure.py)  
**Protocol:** Strictly causal online evaluation (`batch_size = 32`), identical `(phi, m0, y_obs)` across all frozen-feature methods, paired block-bootstrap 95% CIs (`B = 1,000`, block size `32`), auditing **Threat 1** from [`docs/opportunities.md`](../../../docs/opportunities.md) and **Section 5–6** of [`review/reviewer-reply.md`](../../../review/reviewer-reply.md) (PR #29).

![Gauntlet 3 Threat 1 Kill-Test Summary](fig_threat1_killtest.png)

---

## Self-Sustained Plain-English Conclusions (Read This First)

If you read nothing else in this PR, here is the complete, unfiltered takeaway:

1. **The 11-expert `RepresentationAdapter` (`U_RMA_Default`) lost the pure target-adaptation test.** Once we replaced PR #24's buggy linear baseline (`1.0 * m0 + W*phi + b`, which froze the slope at `1.0`) with a properly calibrated 15-line convex linear head (`CalLin_m0phi`: `a * m0 + W * phi + b` with learnable temperature `a` and bias `b`, selected causally over 6 `(half_life, l2)` settings), **`CalLin_m0phi` beat `U_RMA_Default` on target NLL on ALL 6 of 6 streams** (every 95% CI excludes zero), ran **1.1×–3.6× faster**, and gives **exact `O(W)` stateless unlearning** without Fixed-Share prefix replay. **PR #24's Spike B2 claim ("Ridge-Anchor Trap KILLED 5/5") is formally retracted.**
2. **However, the black-box decoupled sidecar idea (`m0 + external phi_ext`) genuinely works — and beats recalibrated `RAG-ICL` and single-source baselines.** Giving `RAG-ICL` the exact same online Platt/temperature recalibration layer (`RAG_ICL_Recal`) still leaves it significantly worse than both `CalLin_m0phi` and `U_RMA_Default` on all 3 Qwen2.5-3B streams. Likewise, neither `m0` alone (`GlobalRecal`) nor `phi_ext` alone (`CalLin_PhiOnly`, `PlainKNN`) matches combining `m0 + phi_ext`. On FinBERT FinTwit, a 33M external BGE embedder + pure black-box logits (`0.4897` NLL, `80.55%` Acc) matches white-box FinBERT `cls768` (`0.4904` NLL, `80.47%` Acc) to four decimal places — and beats white-box `Online LoRA` (`0.5388` NLL, `79.75%` Acc) with zero target-model gradient access.
3. **Why localized kernel memory (`U_RMA_Default`) is not completely obsolete:** On `FinBERT -> FinTwit`, `CalLin_m0phi`'s global linear weights `W * phi` **leak onto formal news (`Auditor`)**, dropping retention by **`-8.2` to `-9.5 pp`** (`89.27% -> 79.77%–81.11%`) — almost as bad as `Online LoRA` (`78.33%`). By contrast, `U_RMA_Default`'s localized kernel holds formal-news accuracy at **`89.78%–90.61%`** (`+9.5` to `+10.0 pp` above `CalLin_CausalSel`), and **strictly Pareto-dominates matched-regularization `CalLin_hl400_l2_2` on both axes** (lower FinTwit NLL *and* higher Auditor Acc *and* lower Auditor NLL).
4. **What is STILL NOT proven:** All 6 streams here are still shuffled-stationary or constructed-policy development streams — **zero real chronological timestamped drift** (`WildTime`, `JailbreaksOverTime`, `Amazon Reviews 2023`) has been tested yet. Do **not** draft a main-track paper until that untouched chronological test runs.

---

## Part 1: NEGATIVE & FALSIFIED RESULTS (Published Explicitly First)

Every failure, retraction, and boundary condition observed in Gauntlet 3 is listed plainly below:

| # | Falsified Claim / Hypothesis | Verified Negative Result (with 95% CIs) | Direct Consequence |
| :-: | :--- | :--- | :--- |
| **N1** | **Spike B2 ("Ridge-Anchor Trap KILLED 5/5" in PR #24)** | **RETRACTED.** Spike B2 froze `a = 1.0` on `m0` and over-regularized. Fixing `a` to be learnable (`CalLin_m0phi_CausalSel`) **beats `U_RMA_Default` on target NLL on `6/6` streams**, with every paired block-bootstrap 95% CI strictly excluding zero (`-0.0082` to `-0.0444` NLL). | Retire the 11-expert bank as a default for pure single-domain target adaptation; promote `CalLin_m0phi` (`a*m0 + W*phi + b`) as the primary baseline. |
| **N2** | **"11-expert U-RMA beats simple kNN on matched internal features & noisy moderation"** | **FALSIFIED on 2 streams.** On matched FinBERT pre-pooler `cls768` (Stream 6), **`PlainKNN_k32_nodecay`** (`0.5127` FT NLL, `79.87%` Acc, `0.156 ms/q`) beats `U_RMA_Default` (`0.5231` FT NLL, `79.77%` Acc, `4.426 ms/q`) while running **`28×` faster**. On `Qwen3B CivilComments 15% Noise` (Stream 2), **`PlainKNN_k32_hl400`** (`0.2740` P2 NLL) and **`PlainKNN_k32_nodecay`** (`0.2630`) beat `U_RMA_Default` (`0.2861`, CI `+0.0121 [+0.0063, +0.0176]`), though `U_RMA` leads on `HO_tgt` AUC (`0.7845` vs `0.6951`). | Do not claim the 11-expert kernel bank universally beats plain kNN on stationary or noisy streams. |
| **N3** | **"Global linear sidecar (`CalLin_m0phi`) avoids forgetting because the base model is frozen"** | **FALSIFIED on FinBERT -> Auditor.** Even with frozen FinBERT weights and a decoupled embedder (`BGE-33M`), global linear weights `W * phi` leak globally onto formal news, causing **`-9.50 pp`** forgetting (`89.27% -> 79.77%`, AU NLL `0.4632`) — nearly identical to white-box `Online LoRA` (`78.33%`). Same pattern on `MiniLM-22M` (`-8.16 pp`) and `cls768` (`-8.98 pp`). | Freezing the base model does **not** automatically prevent cross-style forgetting if the adapter is a global hyperplane `W * phi`. |
| **N4** | **"Localized kernel retention advantage holds on Qwen3B FinTwit -> Auditor too"** | **NULL / NO ACCURACY ADVANTAGE on Qwen3B.** On Stream 3 (`Qwen3B`, zero-shot frozen Auditor Acc is only `76.50%`), `CalLin_m0phi_CausalSel` matches `U_RMA_Default` on Auditor accuracy (`79.00%` vs `79.00%`, diff `0.00 pp [-1.75, +1.75]`), while beating `U_RMA` on FinTwit (`0.4840` vs `0.5222` NLL, `81.13%` vs `79.50%` Acc). `U_RMA` only retains a smaller Auditor NLL advantage (`0.5094` vs `0.5497`). | Localized retention mainly matters when the base model is already **specialized** on the source style (e.g., FinBERT at `89.3%` formal news), not when the base model is weak zero-shot on both styles. |
| **N5** | **"Frozen base-model gains are genuine without calibration control"** | **CONFIRMED CONFOUND.** On `Qwen3B CivilComments` (Streams 1–2), frozen NLL is `2.84–3.00` (worse than a coin flip `0.693`), while `LabelOnly_cum` gets `0.2643` / `0.2946` and `GlobalRecal_hl400` gets `0.2460` / `0.2938`. Over **90%** of the raw NLL drop from `2.84 -> 0.223` is simple 2-parameter recalibration. | Always measure real sidecar gains above `GlobalRecal` and `LabelOnly`, never above bare uncalibrated zero-shot LLMs. |
| **N6** | **"Gauntlet 3 establishes real temporal drift adaptation"** | **NOT TESTED.** All 6 streams are shuffled-stationary (`FinTwit`) or author-constructed policy switches (`CivilComments`). Zero real chronological drift benchmarks (`WildTime`, `JailbreaksOverTime`, `Amazon Reviews 2023`) were run here. | PR #24's `v05-paper-proposal.md` remains **archived / superseded**; no paper drafting until untouched chronological drift runs complete. |

---

## Part 2: POSITIVE & SURVIVING RESULTS (Strictly Bounded)

Only claims that survived every single missing baseline (`LabelOnly`, `GlobalRecal`, `CalLin_m0phi`, `CalLin_PhiOnly`, `PlainKNN`, `Blend(Recal+kNN)`, and `RAG_ICL_Recal`) with 95% CIs excluding zero:

| # | Surviving Finding | Verified Evidence (Exact Numbers & 95% CIs) | Boundary / Qualification |
| :-: | :--- | :--- | :--- |
| **P1** | **Black-box sidecar (`m0 + phi_ext`) beats recalibrated `RAG-ICL` (`RAG_ICL_Recal`) on 3/3 Qwen3B streams** | Even after giving `RAG-ICL` the exact same online Platt/temperature recalibration layer: **Civil Clean:** `RAG_ICL_Recal` `0.2544` NLL / `0.6746` P2 AUC vs `CalLin` **`0.2231 / 0.7896`** and `U_RMA` `0.2339 / 0.7771` (`U_RMA - RAG_ICL_Recal`: `-0.0205 [-0.0354, -0.0073]` NLL, `+0.1026 [+0.0400, +0.1690]` P2 AUC). **Civil 15% Noise:** `RAG_ICL_Recal` `0.2955 / 0.6270` vs `CalLin` **`0.2779 / 0.7150`** (`U_RMA - RAG_ICL_Recal`: `-0.0094 [-0.0154, -0.0040]` NLL, `+0.0879 [+0.0277, +0.1387]` AUC). **FinTwit:** `RAG_ICL_Recal` `0.5651` FT NLL / `76.50%` FT Acc / `67.75%` AU Acc vs `CalLin` **`0.4840 / 81.13% / 79.00%`** (`U_RMA - RAG_ICL_Recal`: `-0.0429 [-0.0778, -0.0116]` FT NLL, `+11.25 pp [+7.10, +16.00]` AU Acc). | Tested on `Qwen2.5-3B-Instruct` with `k=5` retrieved shots; larger frontier LLMs (`70B+`) may exploit ICL better. |
| **P2** | **Black-box `m0` + external `phi_ext` are genuinely synergistic (and match white-box `cls768` on FinBERT)** | Combining `a * m0 + W * phi_ext + b` decisively beats both halves alone (`GlobalRecal` and `CalLin_PhiOnly` / `PlainKNN`) on all 6 streams: e.g., **Qwen3B FinTwit** `0.4840` vs `0.5659` (`GlobalRecal`), `0.7379` (`PhiOnly`), `0.7245` (`PlainKNN`), `0.5630` (`Blend`); **FinBERT BGE-33M** `0.4897` vs `0.5920`, `0.6066`, `0.6063`, `0.5688`. On FinBERT FinTwit, decoupled **`BGE-33M` (`0.4897` / `80.55%`)** matches white-box **`cls768` (`0.4904` / `80.47%`)** and beats white-box Online LoRA (`0.5388` / `79.75%` from Gauntlet 1A) with zero target access. | Closely related to `RAIL` (Xu et al., NeurIPS 2024), `RanPAC` (McDonnell et al., NeurIPS 2023), and `F-OAL` (Zhuang et al., NeurIPS 2024) — must cite and position against them. |
| **P3** | **Localized kernel memory (`U_RMA_Default`) preserves a strictly better high-retention Pareto frontier on specialized source models (`FinBERT -> Auditor`)** | On `FinBERT (FinTwit -> Auditor)`: `U_RMA_Default` beats `CalLin_CausalSel` on Auditor retention by **`+10.01 pp [+5.37, +14.76]`** (`89.78%` vs `79.77%`, AU NLL `0.2997` vs `0.4632`) on `BGE-33M`, **`+9.49 pp [+5.06, +14.04]`** (`90.61%` vs `81.11%`) on `MiniLM-22M`, and **`+6.91 pp [+3.72, +9.94]`** (`87.20%` vs `80.29%`) on `cls768`. Crucially, on both decoupled embedders, `U_RMA_Default` **strictly dominates matched-regularization `CalLin_hl400_l2_2` and `CalLin_nodecay_l2_10` on BOTH axes simultaneously** (lower FT NLL, higher AU Acc, and lower AU NLL). | Worth testing whether a 1-line cosine/Mahalanobis density gate on `CalLin` (`a * m0 + g(phi) * (W * phi + b)`) captures this exact retention frontier without an 11-expert bank. |

---

## Part 3: Complete Results Across All 6 Streams (Zero Omitted Baselines)

*Every row below is generated programmatically from [`results/scrutiny_3_threat1_killtest.json`](../../../benchmarks/foundation/scrutiny/results/scrutiny_3_threat1_killtest.json). Reference from Gauntlet 1A on the exact same FinBERT FinTwit (`n=4,000`) + Auditor (`n=969`) split: Frozen Base `0.7111` FT NLL / `71.85%` FT Acc / `0.2867` AU NLL / `89.27%` AU Acc; White-Box Online LoRA `0.5388` FT NLL / `79.75%` FT Acc / `0.5302` AU NLL / `78.33%` AU Acc.*

#### Stream 1 — Qwen2.5-3B CivilComments Policy Switch (Clean: P1=256, P2=768, HO=320)

| Method | P2 NLL ↓ | P2 AUROC ↑ | P2 ECE ↓ | HO_tgt AUC ↑ | HO_std AUC ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_Base` | `2.9961` | `0.7118` | `0.5385` | `0.7332` | `0.6749` | `0.000` |
| `LabelOnly_hl400` | `0.2690` | `0.4371` | `0.0025` | `0.5000` | `0.5000` | `0.000` |
| `LabelOnly_cum` | `0.2687` | `0.4231` | `0.0046` | `0.5000` | `0.5000` | `0.000` |
| `GlobalRecal_hl400` | `0.2460` | `0.7049` | `0.0106` | `0.7332` | `0.6749` | `0.023` |
| `GlobalRecal_nodecay` | `0.2458` | `0.7067` | `0.0071` | `0.7332` | `0.6749` | `0.029` |
| `CalLin_m0phi_nodecay_l2_0.5` | **`0.2231`** | `0.7896` | `0.0183` | `0.8053` | `0.8129` | `0.420` |
| `CalLin_m0phi_nodecay_l2_2` | `0.2335` | `0.7648` | `0.0158` | `0.7934` | `0.7516` | `0.260` |
| `CalLin_m0phi_nodecay_l2_10` | `0.2424` | `0.7253` | `0.0059` | `0.7553` | `0.6951` | `0.157` |
| `CalLin_m0phi_hl400_l2_0.5` | `0.2267` | `0.7838` | `0.0148` | `0.8030` | `0.7772` | `0.303` |
| `CalLin_m0phi_hl400_l2_2` | `0.2376` | `0.7482` | `0.0076` | `0.7708` | `0.7111` | `0.191` |
| `CalLin_m0phi_hl400_l2_10` | `0.2439` | `0.7149` | `0.0132` | `0.7442` | `0.6859` | `0.148` |
| `CalLin_m0phi_CausalSel` | **`0.2231`** | `0.7896` | `0.0183` | `0.8053` | `0.8129` | `0.246` |
| `CalLin_PhiOnly_nodecay_l2_2` | `0.2492` | `0.7645` | `0.0242` | `0.7504` | `0.8642` | `0.081` |
| `CalLin_PhiOnly_hl400_l2_2` | `0.2560` | `0.7418` | `0.0131` | `0.7527` | `0.8554` | `0.088` |
| `PlainKNN_k32_hl400` | `0.2312` | `0.7649` | `0.0140` | `0.6996` | `0.8530` | `0.072` |
| `PlainKNN_k32_nodecay` | `0.2283` | `0.7726` | `0.0188` | `0.6906` | `0.8281` | `0.065` |
| `Blend_Recal_Plus_KNN` | `0.2312` | `0.7649` | `0.0140` | `0.6996` | `0.8530` | `0.095` |
| `RAG_ICL_Raw` | `1.4248` | `0.6898` | `0.2385` | `0.6921` | `0.6833` | `0.000` |
| `RAG_ICL_Recal` | `0.2544` | `0.6746` | `0.0109` | `0.6921` | `0.6833` | `0.042` |
| `U_RMA_Default` | `0.2339` | `0.7771` | `0.0266` | `0.8086` | `0.7768` | `0.255` |

**Paired Block-Bootstrap 95% CIs (`U_RMA_Default` minus Baseline; positive NLL = Baseline beats U-RMA, negative NLL = U-RMA beats Baseline):**
- `URMA_minus_GlobalRecal_hl400`: P2 NLL `-0.0121 [-0.0202, -0.0048]` | P2 AUC `+0.0723 [+0.0411, +0.1112]` | HO_tgt AUC `+0.0753 [+0.0076, +0.1606]`
- `URMA_minus_CalLin_m0phi_CausalSel`: P2 NLL `+0.0108 [+0.0033, +0.0186]` | P2 AUC `-0.0125 [-0.0373, +0.0119]` | HO_tgt AUC `+0.0033 [-0.0442, +0.0777]`
- `URMA_minus_CalLin_m0phi_nodecay_l2_0.5`: P2 NLL `+0.0108 [+0.0033, +0.0186]` | P2 AUC `-0.0125 [-0.0373, +0.0119]` | HO_tgt AUC `+0.0033 [-0.0442, +0.0777]`
- `URMA_minus_Blend_Recal_Plus_KNN`: P2 NLL `+0.0027 [-0.0056, +0.0105]` | P2 AUC `+0.0122 [-0.0257, +0.0467]` | HO_tgt AUC `+0.1090 [-0.0559, +0.3255]`
- `URMA_minus_PlainKNN_k32_hl400`: P2 NLL `+0.0027 [-0.0056, +0.0105]` | P2 AUC `+0.0122 [-0.0257, +0.0467]` | HO_tgt AUC `+0.1090 [-0.0559, +0.3255]`
- `URMA_minus_RAG_ICL_Recal`: P2 NLL `-0.0205 [-0.0354, -0.0073]` | P2 AUC `+0.1026 [+0.0400, +0.1690]` | HO_tgt AUC `+0.1165 [+0.0029, +0.2993]`

#### Stream 2 — Qwen2.5-3B CivilComments Policy Switch (15% Label Noise: P1=256, P2=768, HO=320)

| Method | P2 NLL ↓ | P2 AUROC ↑ | P2 ECE ↓ | HO_tgt AUC ↑ | HO_std AUC ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_Base` | `2.9961` | `0.7118` | `0.5385` | `0.7332` | `0.6749` | `0.000` |
| `LabelOnly_hl400` | `0.3066` | `0.4860` | `0.0869` | `0.5000` | `0.5000` | `0.000` |
| `LabelOnly_cum` | `0.2946` | `0.4977` | `0.0685` | `0.5000` | `0.5000` | `0.000` |
| `GlobalRecal_hl400` | `0.2938` | `0.6322` | `0.0871` | `0.7332` | `0.6749` | `0.019` |
| `GlobalRecal_nodecay` | `0.2822` | `0.6395` | `0.0716` | `0.7332` | `0.6749` | `0.018` |
| `CalLin_m0phi_nodecay_l2_0.5` | **`0.2593`** | `0.7427` | `0.0761` | `0.7913` | `0.9111` | `0.401` |
| `CalLin_m0phi_nodecay_l2_2` | `0.2696` | `0.7088` | `0.0824` | `0.7967` | `0.8466` | `0.273` |
| `CalLin_m0phi_nodecay_l2_10` | `0.2784` | `0.6664` | `0.0726` | `0.7771` | `0.7428` | `0.154` |
| `CalLin_m0phi_hl400_l2_0.5` | `0.2742` | `0.7252` | `0.0946` | `0.8109` | `0.8690` | `0.338` |
| `CalLin_m0phi_hl400_l2_2` | `0.2849` | `0.6830` | `0.0995` | `0.7926` | `0.7925` | `0.208` |
| `CalLin_m0phi_hl400_l2_10` | `0.2915` | `0.6492` | `0.0897` | `0.7560` | `0.7107` | `0.151` |
| `CalLin_m0phi_CausalSel` | `0.2779` | `0.7150` | `0.0919` | `0.7926` | `0.7925` | `0.254` |
| `CalLin_PhiOnly_nodecay_l2_2` | `0.2764` | `0.6641` | `0.0759` | `0.7652` | `0.9311` | `0.097` |
| `CalLin_PhiOnly_hl400_l2_2` | `0.2930` | `0.6292` | `0.0858` | `0.7759` | `0.9239` | `0.078` |
| `PlainKNN_k32_hl400` | `0.2740` | `0.7062` | `0.0774` | `0.6951` | `0.8157` | `0.085` |
| `PlainKNN_k32_nodecay` | `0.2630` | `0.7267` | `0.0661` | `0.6674` | `0.7861` | `0.062` |
| `Blend_Recal_Plus_KNN` | `0.2762` | `0.7164` | `0.0855` | `0.7276` | `0.8377` | `0.104` |
| `RAG_ICL_Raw` | `1.4948` | `0.6912` | `0.2641` | `0.6674` | `0.6567` | `0.000` |
| `RAG_ICL_Recal` | `0.2955` | `0.6270` | `0.0893` | `0.6674` | `0.6567` | `0.030` |
| `U_RMA_Default` | `0.2861` | `0.7149` | `0.1032` | `0.7845` | `0.8409` | `0.272` |

**Paired Block-Bootstrap 95% CIs (`U_RMA_Default` minus Baseline; positive NLL = Baseline beats U-RMA, negative NLL = U-RMA beats Baseline):**
- `URMA_minus_GlobalRecal_hl400`: P2 NLL `-0.0077 [-0.0130, -0.0027]` | P2 AUC `+0.0828 [+0.0442, +0.1235]` | HO_tgt AUC `+0.0513 [-0.0173, +0.1328]`
- `URMA_minus_CalLin_m0phi_CausalSel`: P2 NLL `+0.0082 [+0.0034, +0.0148]` | P2 AUC `-0.0001 [-0.0323, +0.0274]` | HO_tgt AUC `-0.0080 [-0.0372, +0.0258]`
- `URMA_minus_CalLin_m0phi_nodecay_l2_0.5`: P2 NLL `+0.0268 [+0.0189, +0.0360]` | P2 AUC `-0.0278 [-0.0541, -0.0005]` | HO_tgt AUC `-0.0068 [-0.0759, +0.0936]`
- `URMA_minus_Blend_Recal_Plus_KNN`: P2 NLL `+0.0099 [+0.0051, +0.0147]` | P2 AUC `-0.0015 [-0.0339, +0.0288]` | HO_tgt AUC `+0.0569 [-0.0499, +0.2049]`
- `URMA_minus_PlainKNN_k32_hl400`: P2 NLL `+0.0121 [+0.0063, +0.0176]` | P2 AUC `+0.0087 [-0.0267, +0.0462]` | HO_tgt AUC `+0.0894 [-0.0462, +0.2704]`
- `URMA_minus_RAG_ICL_Recal`: P2 NLL `-0.0094 [-0.0154, -0.0040]` | P2 AUC `+0.0879 [+0.0277, +0.1387]` | HO_tgt AUC `+0.1172 [-0.0122, +0.3115]`

#### Stream 3 — Qwen2.5-3B FinTwit (n=800) + Auditor Holdout (n=400), External BGE-33M

| Method | FT NLL ↓ | FT Acc ↑ | FT F1 ↑ | AU NLL ↓ | AU Acc ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_Base` | `1.1569` | `77.12%` | `0.7248` | `1.0455` | `76.50%` | `0.000` |
| `LabelOnly_hl400` | `0.9065` | `62.88%` | `0.2852` | `0.9318` | `60.25%` | `0.001` |
| `LabelOnly_cum` | `0.9063` | `62.88%` | `0.2852` | `0.9349` | `60.25%` | `0.000` |
| `GlobalRecal_hl400` | `0.5659` | `77.75%` | `0.7151` | `0.5683` | `74.75%` | `0.051` |
| `GlobalRecal_nodecay` | `0.5652` | `77.62%` | `0.7134` | `0.5670` | `74.75%` | `0.045` |
| `CalLin_m0phi_nodecay_l2_0.5` | **`0.4840`** | `81.13%` | `0.7597` | `0.5497` | `79.00%` | `0.863` |
| `CalLin_m0phi_nodecay_l2_2` | `0.5114` | `79.37%` | `0.7364` | `0.5299` | `78.00%` | `0.749` |
| `CalLin_m0phi_nodecay_l2_10` | `0.5458` | `78.12%` | `0.7189` | `0.5471` | `75.50%` | `0.407` |
| `CalLin_m0phi_hl400_l2_0.5` | `0.4907` | `80.63%` | `0.7529` | `0.5378` | `78.25%` | `0.908` |
| `CalLin_m0phi_hl400_l2_2` | `0.5216` | `78.50%` | `0.7248` | `0.5394` | `75.50%` | `0.613` |
| `CalLin_m0phi_hl400_l2_10` | `0.5519` | `78.00%` | `0.7176` | `0.5572` | `75.25%` | `0.394` |
| `CalLin_m0phi_CausalSel` | **`0.4840`** | `81.13%` | `0.7597` | `0.5497` | `79.00%` | `0.656` |
| `CalLin_PhiOnly_nodecay_l2_2` | `0.7379` | `67.00%` | `0.4149` | `0.6900` | `72.50%` | `0.324` |
| `CalLin_PhiOnly_hl400_l2_2` | `0.7650` | `64.50%` | `0.3369` | `0.7298` | `68.00%` | `0.421` |
| `PlainKNN_k32_hl400` | `0.7271` | `68.63%` | `0.4923` | `0.6832` | `70.50%` | `0.061` |
| `PlainKNN_k32_nodecay` | `0.7245` | `69.25%` | `0.5142` | `0.6829` | `71.50%` | `0.072` |
| `Blend_Recal_Plus_KNN` | `0.5630` | `78.12%` | `0.7142` | `0.5608` | `74.00%` | `0.112` |
| `RAG_ICL_Raw` | `2.1906` | `65.62%` | `0.6479` | `1.1751` | `73.50%` | `0.000` |
| `RAG_ICL_Recal` | `0.5651` | `76.50%` | `0.7163` | `0.7714` | `67.75%` | `0.138` |
| `U_RMA_Default` | `0.5222` | `79.50%` | `0.7414` | `0.5094` | `79.00%` | `2.375` |

**Paired Block-Bootstrap 95% CIs (`U_RMA_Default` minus Baseline; positive NLL = Baseline beats U-RMA, positive AU Acc = U-RMA retains better):**
- `URMA_minus_GlobalRecal_hl400`: FT NLL `-0.0437 [-0.0593, -0.0292]` | FT Acc `+1.75 pp` | AU Acc `+4.25 pp [+2.50, +6.50]`
- `URMA_minus_CalLin_m0phi_CausalSel`: FT NLL `+0.0383 [+0.0209, +0.0559]` | FT Acc `-1.63 pp` | AU Acc `+0.00 pp [-1.75, +1.75]`
- `URMA_minus_CalLin_m0phi_nodecay_l2_0.5`: FT NLL `+0.0383 [+0.0209, +0.0559]` | FT Acc `-1.63 pp` | AU Acc `+0.00 pp [-1.75, +1.75]`
- `URMA_minus_Blend_Recal_Plus_KNN`: FT NLL `-0.0408 [-0.0561, -0.0217]` | FT Acc `+1.38 pp` | AU Acc `+5.00 pp [+3.50, +6.52]`
- `URMA_minus_PlainKNN_k32_hl400`: FT NLL `-0.2049 [-0.2513, -0.1519]` | FT Acc `+10.87 pp` | AU Acc `+8.50 pp [+5.25, +11.46]`
- `URMA_minus_RAG_ICL_Recal`: FT NLL `-0.0429 [-0.0778, -0.0116]` | FT Acc `+3.00 pp` | AU Acc `+11.25 pp [+7.10, +16.00]`

#### Stream 4 — FinBERT FinTwit (n=4,000) + Auditor Holdout (n=969), Decoupled BGE-33M

| Method | FT NLL ↓ | FT Acc ↑ | FT F1 ↑ | AU NLL ↓ | AU Acc ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_Base` | `0.7111` | `71.85%` | `0.6668` | `0.2867` | `89.27%` | `0.000` |
| `LabelOnly_hl400` | `0.8892` | `64.60%` | `0.2679` | `0.9674` | `57.69%` | `0.000` |
| `LabelOnly_cum` | `0.8891` | `64.60%` | `0.2679` | `0.9635` | `57.69%` | `0.001` |
| `GlobalRecal_hl400` | `0.5920` | `75.72%` | `0.6829` | `0.3026` | `91.33%` | `0.170` |
| `GlobalRecal_nodecay` | `0.5921` | `75.90%` | `0.6843` | `0.2987` | `91.23%` | `0.167` |
| `CalLin_m0phi_nodecay_l2_0.5` | **`0.4895`** | `80.55%` | `0.7369` | `0.4632` | `79.77%` | `3.055` |
| `CalLin_m0phi_nodecay_l2_2` | `0.5105` | `79.77%` | `0.7267` | `0.3851` | `82.15%` | `2.907` |
| `CalLin_m0phi_nodecay_l2_10` | `0.5485` | `78.17%` | `0.7079` | `0.3230` | `87.62%` | `1.603` |
| `CalLin_m0phi_hl400_l2_0.5` | `0.5108` | `79.33%` | `0.7223` | `0.3593` | `84.11%` | `2.941` |
| `CalLin_m0phi_hl400_l2_2` | `0.5414` | `78.10%` | `0.7069` | `0.3188` | `89.16%` | `1.554` |
| `CalLin_m0phi_hl400_l2_10` | `0.5733` | `76.72%` | `0.6938` | `0.3047` | `91.12%` | `0.782` |
| `CalLin_m0phi_CausalSel` | `0.4897` | `80.55%` | `0.7369` | `0.4632` | `79.77%` | `2.140` |
| `CalLin_PhiOnly_nodecay_l2_2` | `0.6066` | `75.65%` | `0.6140` | `0.6716` | `72.96%` | `1.447` |
| `CalLin_PhiOnly_hl400_l2_2` | `0.6942` | `69.93%` | `0.4427` | `0.7461` | `66.56%` | `0.913` |
| `PlainKNN_k32_hl400` | `0.6601` | `74.15%` | `0.5906` | `0.7750` | `64.40%` | `0.103` |
| `PlainKNN_k32_nodecay` | `0.6063` | `77.38%` | `0.6602` | `0.6751` | `69.76%` | `0.091` |
| `Blend_Recal_Plus_KNN` | `0.5688` | `77.25%` | `0.6918` | `0.3810` | `90.71%` | `0.273` |
| `U_RMA_Default` | `0.5341` | `78.25%` | `0.7224` | `0.2997` | `89.78%` | `3.721` |

**Paired Block-Bootstrap 95% CIs (`U_RMA_Default` minus Baseline; positive NLL = Baseline beats U-RMA, positive AU Acc = U-RMA retains better):**
- `URMA_minus_GlobalRecal_hl400`: FT NLL `-0.0578 [-0.0678, -0.0478]` | FT Acc `+2.53 pp` | AU Acc `-1.55 pp [-2.58, -0.41]`
- `URMA_minus_CalLin_m0phi_CausalSel`: FT NLL `+0.0444 [+0.0351, +0.0545]` | FT Acc `-2.30 pp` | AU Acc `+10.01 pp [+5.37, +14.76]`
- `URMA_minus_CalLin_m0phi_nodecay_l2_0.5`: FT NLL `+0.0446 [+0.0353, +0.0544]` | FT Acc `-2.30 pp` | AU Acc `+10.01 pp [+5.37, +14.76]`
- `URMA_minus_Blend_Recal_Plus_KNN`: FT NLL `-0.0347 [-0.0427, -0.0257]` | FT Acc `+1.00 pp` | AU Acc `-0.93 pp [-1.80, +0.00]`
- `URMA_minus_PlainKNN_k32_hl400`: FT NLL `-0.1260 [-0.1442, -0.1067]` | FT Acc `+4.10 pp` | AU Acc `+25.39 pp [+16.70, +33.93]`

#### Stream 5 — FinBERT FinTwit (n=4,000) + Auditor Holdout (n=969), Decoupled MiniLM-22M

| Method | FT NLL ↓ | FT Acc ↑ | FT F1 ↑ | AU NLL ↓ | AU Acc ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_Base` | `0.7111` | `71.85%` | `0.6668` | `0.2867` | `89.27%` | `0.000` |
| `LabelOnly_hl400` | `0.8892` | `64.60%` | `0.2679` | `0.9674` | `57.69%` | `0.000` |
| `LabelOnly_cum` | `0.8891` | `64.60%` | `0.2679` | `0.9635` | `57.69%` | `0.001` |
| `GlobalRecal_hl400` | `0.5920` | `75.72%` | `0.6829` | `0.3026` | `91.33%` | `0.122` |
| `GlobalRecal_nodecay` | `0.5921` | `75.90%` | `0.6843` | `0.2987` | `91.23%` | `0.120` |
| `CalLin_m0phi_nodecay_l2_0.5` | `0.5194` | `79.00%` | `0.7174` | `0.5017` | `78.22%` | `2.535` |
| `CalLin_m0phi_nodecay_l2_2` | **`0.5183`** | `79.15%` | `0.7186` | `0.4057` | `81.11%` | `2.303` |
| `CalLin_m0phi_nodecay_l2_10` | `0.5444` | `78.43%` | `0.7099` | `0.3294` | `87.10%` | `0.947` |
| `CalLin_m0phi_hl400_l2_0.5` | `0.5268` | `78.67%` | `0.7137` | `0.3799` | `83.59%` | `2.025` |
| `CalLin_m0phi_hl400_l2_2` | `0.5399` | `78.35%` | `0.7085` | `0.3239` | `87.93%` | `1.152` |
| `CalLin_m0phi_hl400_l2_10` | `0.5687` | `77.00%` | `0.6947` | `0.3048` | `91.02%` | `0.896` |
| `CalLin_m0phi_CausalSel` | `0.5203` | `78.95%` | `0.7161` | `0.4057` | `81.11%` | `1.643` |
| `CalLin_PhiOnly_nodecay_l2_2` | `0.6416` | `73.50%` | `0.5777` | `0.8279` | `67.39%` | `1.242` |
| `CalLin_PhiOnly_hl400_l2_2` | `0.7049` | `69.63%` | `0.4440` | `0.8178` | `63.26%` | `0.836` |
| `PlainKNN_k32_hl400` | `0.7217` | `70.00%` | `0.4871` | `0.8338` | `62.44%` | `0.327` |
| `PlainKNN_k32_nodecay` | `0.6601` | `74.32%` | `0.6015` | `0.7617` | `68.94%` | `0.349` |
| `Blend_Recal_Plus_KNN` | `0.5817` | `76.75%` | `0.6832` | `0.3875` | `89.99%` | `0.449` |
| `U_RMA_Default` | `0.5372` | `77.92%` | `0.7132` | `0.2995` | `90.61%` | `5.012` |

**Paired Block-Bootstrap 95% CIs (`U_RMA_Default` minus Baseline; positive NLL = Baseline beats U-RMA, positive AU Acc = U-RMA retains better):**
- `URMA_minus_GlobalRecal_hl400`: FT NLL `-0.0548 [-0.0624, -0.0469]` | FT Acc `+2.20 pp` | AU Acc `-0.72 pp [-1.65, +0.21]`
- `URMA_minus_CalLin_m0phi_CausalSel`: FT NLL `+0.0168 [+0.0079, +0.0249]` | FT Acc `-1.03 pp` | AU Acc `+9.49 pp [+5.06, +14.04]`
- `URMA_minus_CalLin_m0phi_nodecay_l2_2`: FT NLL `+0.0189 [+0.0113, +0.0262]` | FT Acc `-1.23 pp` | AU Acc `+9.49 pp [+5.06, +14.04]`
- `URMA_minus_Blend_Recal_Plus_KNN`: FT NLL `-0.0445 [-0.0513, -0.0367]` | FT Acc `+1.18 pp` | AU Acc `+0.62 pp [-0.72, +1.86]`
- `URMA_minus_PlainKNN_k32_hl400`: FT NLL `-0.1845 [-0.2051, -0.1638]` | FT Acc `+7.93 pp` | AU Acc `+28.17 pp [+18.50, +38.18]`

#### Stream 6 — FinBERT FinTwit (n=4,000) + Auditor Holdout (n=969), Matched Internal Pre-Pooler `cls768`

| Method | FT NLL ↓ | FT Acc ↑ | FT F1 ↑ | AU NLL ↓ | AU Acc ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_Base` | `0.7111` | `71.85%` | `0.6668` | `0.2867` | `89.27%` | `0.000` |
| `LabelOnly_hl400` | `0.8892` | `64.60%` | `0.2679` | `0.9674` | `57.69%` | `0.000` |
| `LabelOnly_cum` | `0.8891` | `64.60%` | `0.2679` | `0.9635` | `57.69%` | `0.000` |
| `GlobalRecal_hl400` | `0.5920` | `75.72%` | `0.6829` | `0.3026` | `91.33%` | `0.103` |
| `GlobalRecal_nodecay` | `0.5921` | `75.90%` | `0.6843` | `0.2987` | `91.23%` | `0.098` |
| `CalLin_m0phi_nodecay_l2_0.5` | **`0.4903`** | `80.47%` | `0.7335` | `0.4445` | `80.29%` | `3.272` |
| `CalLin_m0phi_nodecay_l2_2` | `0.5148` | `79.33%` | `0.7189` | `0.4041` | `82.66%` | `2.725` |
| `CalLin_m0phi_nodecay_l2_10` | `0.5496` | `77.95%` | `0.7054` | `0.3517` | `87.00%` | `1.278` |
| `CalLin_m0phi_hl400_l2_0.5` | `0.5133` | `79.80%` | `0.7256` | `0.3933` | `83.90%` | `3.102` |
| `CalLin_m0phi_hl400_l2_2` | `0.5419` | `78.40%` | `0.7095` | `0.3408` | `88.13%` | `2.566` |
| `CalLin_m0phi_hl400_l2_10` | `0.5724` | `77.02%` | `0.6958` | `0.3085` | `90.61%` | `1.392` |
| `CalLin_m0phi_CausalSel` | `0.4904` | `80.47%` | `0.7335` | `0.4445` | `80.29%` | `2.389` |
| `CalLin_PhiOnly_nodecay_l2_2` | `0.5181` | `79.55%` | `0.7180` | `0.3986` | `83.08%` | `2.070` |
| `CalLin_PhiOnly_hl400_l2_2` | `0.5472` | `78.35%` | `0.7006` | `0.3622` | `87.00%` | `1.382` |
| `PlainKNN_k32_hl400` | `0.5471` | `79.23%` | `0.7148` | `0.4806` | `82.56%` | `0.156` |
| `PlainKNN_k32_nodecay` | `0.5127` | `79.87%` | `0.7289` | `0.3573` | `86.38%` | `0.156` |
| `Blend_Recal_Plus_KNN` | `0.5467` | `79.15%` | `0.7143` | `0.4166` | `85.66%` | `0.259` |
| `U_RMA_Default` | `0.5231` | `79.77%` | `0.7285` | `0.3308` | `87.20%` | `4.426` |

**Paired Block-Bootstrap 95% CIs (`U_RMA_Default` minus Baseline; positive NLL = Baseline beats U-RMA, positive AU Acc = U-RMA retains better):**
- `URMA_minus_GlobalRecal_hl400`: FT NLL `-0.0689 [-0.0785, -0.0597]` | FT Acc `+4.05 pp` | AU Acc `-4.13 pp [-6.40, -2.06]`
- `URMA_minus_CalLin_m0phi_CausalSel`: FT NLL `+0.0326 [+0.0246, +0.0401]` | FT Acc `-0.70 pp` | AU Acc `+6.91 pp [+3.72, +9.94]`
- `URMA_minus_CalLin_m0phi_nodecay_l2_0.5`: FT NLL `+0.0327 [+0.0248, +0.0402]` | FT Acc `-0.70 pp` | AU Acc `+6.91 pp [+3.72, +9.94]`
- `URMA_minus_Blend_Recal_Plus_KNN`: FT NLL `-0.0237 [-0.0290, -0.0183]` | FT Acc `+0.63 pp` | AU Acc `+1.55 pp [+0.21, +2.68]`
- `URMA_minus_PlainKNN_k32_hl400`: FT NLL `-0.0240 [-0.0348, -0.0146]` | FT Acc `+0.55 pp` | AU Acc `+4.64 pp [+2.68, +6.55]`

---

## Part 4: Concrete Next Steps (Decision Gates)

1. **Test a 1-line density-gated linear sidecar (`a * m0 + g(phi) * (W * phi + b)`):** Check whether gating `CalLin_m0phi` by cosine/Mahalanobis proximity to the adaptation memory recovers both `CalLin`'s `0.490` target NLL *and* `U-RMA`'s `90%` Auditor retention without an 11-expert bank.
2. **Run untouched real-timestamped drift (`WildTime`, `JailbreaksOverTime`, `Amazon Reviews 2023`):** Per [`review/reviewer-reply.md`](../../../review/reviewer-reply.md) Section 7, benchmark `LabelOnly`, `GlobalRecal`, `CalLin_m0phi`, `Density-Gated CalLin`, `PlainKNN`, `RAG_ICL_Recal`, `U_RMA_Default`, and causally tuned `Online LoRA / ER-LoRA` under realistic label delay before making any paper submission decision.
3. **Keep documentation synced with PR #29 standards:** This PR updates [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md), [`docs/archive/v05-triage/README.md`](../../../docs/archive/v05-triage/README.md), and [`benchmarks/foundation/scrutiny/README.md`](../../../benchmarks/foundation/scrutiny/README.md) to reflect the Spike B2 retraction and Gauntlet 3 outcome.
