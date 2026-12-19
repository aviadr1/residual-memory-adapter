<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/wordmark-dark.png">
    <img alt="Residual Memory Adapter" src="assets/brand/wordmark-light.png" width="420">
  </picture>
</p>

<p align="center">
  <b>Removable residual-memory adapters and loss-budget wrappers for frozen predictors.</b><br>
  Wrap frozen LightGBM, CatBoost, XGBoost, or representation-exposing models with online recalibration,<br>
  recent error memory, instant rollback, and opt-in formal binary log-loss budgets.
</p>

<p align="center">
  <a href="https://github.com/aviadr1/residual-memory-adapter/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/aviadr1/residual-memory-adapter/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/aviadr1/residual-memory-adapter/actions/workflows/theory.yml"><img alt="Lean proofs" src="https://github.com/aviadr1/residual-memory-adapter/actions/workflows/theory.yml/badge.svg"></a>
  <img alt="v0.6.0-dev" src="https://img.shields.io/badge/version-0.6.0--dev-111214">
  <a href="https://colab.research.google.com/github/aviadr1/residual-memory-adapter/blob/main/notebooks/rma_streaming_benchmark.ipynb"><img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-111214"></a>
</p>

---

## Project Status

**[When to use RMA](docs/when-to-use-rma.md)** compares it with refitting, recalibration and simpler corrections. It also lists the [next experiments worth running](docs/when-to-use-rma.md#what-to-improve-next).

This repository combines a tested CPU library for adapting frozen GBDTs, a small set of Lean 4 machine-checked proofs for loss-budget and single-expert bounds, locked held-out transfer audits, and exploratory foundation-model research.

An independent technical audit reviewed all tracks and documented substantial baseline, framing, and reproducibility gaps in earlier drafts (full ledger and 10 mandatory standards in [`docs/standards-and-gaps.md`](docs/standards-and-gaps.md)):

- **What the evidence supports**
  - `FrozenAdaptiveMixture` (immediate feedback) and `BinaryLossBudget` (arbitrary settlement order) enforce a proved $\ln 2$ cumulative binary log-loss excess cap against the frozen model, checked in Lean 4 and CI ([`theory/README.md`](theory/README.md)).
  - On [three unseen years of NYISO load](benchmarks/add-on/grid-load-nyiso-replication/README.md), a yearly LightGBM correction plus 13 residual weights met the half-percent MAE tolerance using **71% less model CPU** than plain monthly refits. Against the best tested monthly tree, it used 87% less CPU with 0.87% higher MAE. That second comparison was exploratory.
  - With [backlog counts already in the monthly tree](benchmarks/add-on/service-requests-311/README.md), the pending-order adapter lowered RMSE by 3.24% on Olist and 0.89% in Chicago sanitation. The NYC housing result was worse and the NYC environmental result inconclusive.
  - [Fast memory on calibrated BGE-reranker-v2-m3](benchmarks/add-on/search-reranking-sota/README.md) raised nDCG@10 by 0.0321 on NFCorpus and 0.0475 on SciFact. Improvements concentrated on recurring documents. It stayed off on FiQA.
  - On [eight new forecasting series](benchmarks/add-on/eight-series/README.md), full RMA won 4/8 against a matched global mixer (median reduction −0.29%).
  - On [65,327 Olist checkouts](benchmarks/add-on/delivery-olist/README.md), replacing monthly refits with a frozen tree plus receipt-driven RMA increased RMSE by 3.61%. Adding RMA between refits showed no reliable RMSE improvement. A separate [exploratory pending-order adapter](benchmarks/add-on/delivery-pending-orders/README.md) reduced RMSE by 4.91% on monthly LightGBM and 4.85% on monthly CatBoost. Both runs used the same orders from one marketplace.
  - On [12 grid regions](benchmarks/add-on/grid-load-chronos/README.md), blending Chronos-3 with corrected operator forecasts improved median RMSE by 2.14% over Chronos-3 given the same input. The [second panel](paper/add-on-adaptation/draft.md#5-follow-up-tests) missed its replication target with 8 wins in 12 regions and an interval spanning zero. See the [forecast adapter examples](docs/forecast-adapters.md).
  - On [NYISO load forecasts](benchmarks/add-on/grid-load-nyiso/README.md), default RMA failed to improve on the frozen tree in 2025. A 13-weight correction reduced 2026 MAE by 17.73% against NYISO and used 21% of the CPU time of monthly tree refits. Its accuracy difference from the refits was inconclusive.
  - On [TabReD Cooking Time and Delivery ETA](benchmarks/add-on/order-duration-tabred/README.md), compact CatBoost came within 1% of the original benchmark leaders. Adding static RMA increased error.
  - On NYC flights, RMA + retraining improved fixed-capacity queue recall by `+3.9%` over global recalibration (below the locked `+10%` target, but positive with a 95% block CI excluding zero).
- **Results on development data**
  - On seven [regression development streams](review/peer-review-tabular.md), local residual experts reduced RMSE by 1.1% to 15.8% against frozen models with online recalibration (median 4.9%). The median reduction against periodic retraining plus recalibration was 3.7%.
- **Where earlier claims overstated the evidence:**
  - On tabular **classification**, ~70% of the headline LogLoss reduction over bare frozen LightGBM is 2-parameter online Platt recalibration, and dropping all 7 tree-leaf residual experts changes 8-stream mean LogLoss by only `+1.5%` (`0.3283 -> 0.3332`).
  - On foundation-model **black-box sidecars** (`CLIP`, `ToxicBERT`, `Qwen2.5-3B`, `FinBERT`), live RTX 3090 reruns with paired block-bootstrap 95% CIs ([`review/peer-review-pr24-blackbox.md`](review/peer-review-pr24-blackbox.md)) showed PR #24's Spike B2 claim was an artifact of freezing a unit slope (`1.0 * m0`): adding a learnable temperature (`a * m0 + phi @ W + b`) ties or beats 11-expert `RepresentationAdapter` on target NLL across all 9 audited neural benchmarks (while confirming that the `(m0, phi_ext)` sidecar paradigm itself beats recalibration, `phi`-only, and recalibrated `RAG-ICL` on development streams).
  - Most **held-out transfer audits** (European card fraud, BankSim, Beijing PM2.5 / ETT sensor outages, 8 market direction streams, UCI SECOM / Occupancy acquisition) were null or negative; default lag tempering caused a `17×` LogLoss regression on card fraud (`0.144` vs `0.0085`), later mitigated by opt-in `lag_anchor="frozen"`.
  - All manuscripts in [`paper/`](paper/) are **working drafts and not ready for submission**.

---

## Repository Structure

```text
residual-memory-adapter/
├── src/residual_memory_adapter/   # Core library (online, universal, budget, mixture, core, ...)
├── tests/                         # Unit, wheel-example, held-out replay, and CI theory tests
├── examples/                      # Runnable LightGBM and CatBoost quickstarts
├── theory/                        # Lean 4 proofs + CI axiom & doc-wiring verification
├── review/                        # Independent technical reviews, reviewer scripts & recorded reruns
├── docs/
│   ├── README.md                  # Documentation index & epistemic map
│   ├── standards-and-gaps.md      # Independent audit ledger & 10 mandatory standards
│   ├── opportunities.md           # Post-audit research opportunities & kill-test plan
│   ├── gram-regression.md         # 5-stream Gram regression-mixture technical note
│   └── archive/                   # Preserved v0.1–v0.6 research logs (superseded)
├── benchmarks/
│   ├── README.md                  # Three-tier benchmark guide
│   ├── add-on/                    # Adapter on top of a strong model, one folder per study
│   ├── heldout/                   # Tier 1: Locked transfer audits (queues, early-signals, acquisition)
│   ├── tabular/                   # Tier 2: Tabular dev & falsification suites (static, streaming, finance)
│   └── foundation/                # Tier 3: Exploratory GPU suites (llm, vlm, tfm, decision-models, scrutiny)
├── paper/                         # Working manuscript drafts by track (none submission-ready)
├── notebooks/                     # Colab walkthrough & decision-model notebook
└── assets/                        # Brand graphics and benchmark figures
```

See [`docs/README.md`](docs/README.md) and [`review/README.md`](review/README.md) for the complete map by verification tier.

---

## Install & Quickstart

```bash
pip install git+https://github.com/aviadr1/residual-memory-adapter.git
# With GBDT extras (choose from lgbm, catboost, xgboost, streaming, dev):
pip install "residual-memory-adapter[lgbm,catboost] @ git+https://github.com/aviadr1/residual-memory-adapter.git"
```

### Streaming GBDT adapter

```python
from residual_memory_adapter import ResidualMemoryAdapter

# Wrap a frozen, already-audited GBDT (binary classification or regression).
rma = ResidualMemoryAdapter(
    frozen_model, X_init, task="binary", cat_features=cat_cols, window_size=5000
)

# Prequential loop: predict first, then update when labels arrive (late labels supported).
probs, diag = rma.predict_with_diagnostics(X_batch, t=t_batch)
ids = rma.update(X_batch, y_batch, t=t_batch, expert_preds=diag["expert_preds"])

rma.evict(ids[:50])  # removes rows from residual memory buffer (see Limits)
rma.disable()        # returns exact frozen model predictions
```

### Hard binary log-loss budget under delayed feedback

```python
from residual_memory_adapter import BinaryLossBudget

budget = BinaryLossBudget.for_delayed_batches(max_outstanding=200, probability_floor=1e-12)
probs, diag = rma.predict_with_diagnostics(X_batch, t=t_batch)
tickets = [budget.issue(float(f), float(q)) for f, q in zip(diag["base_pred"], probs)]
served = [item.probability for item in tickets]

# Settle each ticket once, in any order, when its label arrives:
budget.settle(tickets[row].ticket, int(label))
```

### Other APIs

- **Unified 6-channel self-selecting adapter:** `UniversalAdapter` in [`src/residual_memory_adapter/adaptive.py`](src/residual_memory_adapter/adaptive.py) automatically combines global, linear-residual, temporal slot, entity/context-entity, auto-calibrated 3-scale similarity, and pending-outcome residual memory via a causal non-negative meta-learner ([guide](docs/universal-adapter.md), [six-study benchmark](benchmarks/add-on/universal-adapter/README.md)).
- **Error-Gram regression mixing:** pass `regression_mixture="gram"` to `ResidualMemoryAdapter(..., task="regression")` ([`docs/gram-regression.md`](docs/gram-regression.md)).
- **Rare-event delayed streams:** pass `lag_anchor="frozen"` to shrink lag-tempered corrections toward the frozen base margin instead of zero ([`benchmarks/heldout/queues/README.md`](benchmarks/heldout/queues/README.md)).
- **Rebasing onto a retrained base model:** `rma.rebase(new_model, X_ref, X_mem=..., y_mem=..., t_mem=...)` carries over learned expert weights onto a refreshed GBDT.
- **Heuristic delayed wrapper:** `DelayedSafetyEnvelope(rma, eta=0.05, fixed_share_rate=1e-4)` provides tempered Fixed-Share mixing for batched binary/regression streams (no formal delayed-regret proof).
- **Offline static post-processor:** `StaticResidualAdapter` and `TKRClassifier` ([`benchmarks/tabular/static/README.md`](benchmarks/tabular/static/README.md)).
- **Experimental representation adapter:** `RepresentationAdapter` in [`src/residual_memory_adapter/universal.py`](src/residual_memory_adapter/universal.py) wraps frozen `(phi(x), m0(x))` predictors (VLMs, LLMs, TFMs).
- **Runnable examples:** [`examples/lightgbm_quickstart.py`](examples/lightgbm_quickstart.py) and [`examples/catboost_quickstart.py`](examples/catboost_quickstart.py) (tested in CI from the built wheel on Linux, Windows, and macOS).
- **Legacy imports:** `mnmk`, `tree_kernel_newton`, `OnlineMNMK`, and `MNMKernel` remain importable aliases.

---

## How It Works & Formal Scope

```mermaid
flowchart TD
  X[Query x] --> B[Frozen model: base margin m0]
  L[Labelled rows arrive, possibly late] --> M[Bounded memory of recent residuals y - m0]
  B --> G[Global correction: recency-weighted recalibration]
  M --> G
  M --> R[Retrieve neighbors via frozen leaves and feature distances]
  R --> Lc[Local correction: Pseudo-Huber IRLS or weighted ridge]
  G --> Lc
  B --> W{Tempered Fixed-Share or Hedge / Gram mixer}
  G --> W
  Lc --> W
  W --> P[Prediction]
```

The adapter combines established online-learning components around an unmodified base predictor: recency-weighted online Platt/affine recalibration (cf. Gupta & Ramdas, ICML 2023), tree-leaf and feature-space residual smoothing (cf. Breiman 2001; IBUG 2022; MoDeVa 2.0 `residual_gnw` 2026), unanchored isotropic sliding-window neighbors (cf. SAM-kNN, Losing et al. 2016), and **tempered Discounted Fixed-Share** mixing with fixed $\eta = 0.15$ (Herbster & Warmuth 1998; Raftery et al. 2010 — earlier docs mislabeled this "SafeBayes").

### What Lean 4 verifies (and what it does not)

| Component | Formal Status |
| :--- | :--- |
| `FrozenAdaptiveMixture` (immediate single-row binary feedback) | **Proved in Lean 4 (exact rationals):** cumulative log loss $\le \min(\text{frozen}, \text{adaptive}) + \ln 2$; CI checks floating-point agreement via `tests/test_frozen_adaptive_mixture.py` and `tests/test_theory_reproductions.py`. |
| `BinaryLossBudget` (arbitrary settlement order) | **Proved in Lean 4 (exact rationals):** cumulative excess log loss over frozen $\le \ln 2$ at every issuance prefix under any label completion; Python uses conservative float rounding. |
| Single local regression expert | **Proved in Lean 4:** exact bias–variance, correlation, contamination crossover, and delay-floor identities assuming fixed weights. |
| Deployed 12-expert IRLS / Fixed-Share mixer & `DelayedSafetyEnvelope` | **Not formally verified.** Empirical heuristics; `RMA.Design`, `RMA.Weights`, and `RMA.Trend` are proof-only design bounds not implemented in the default adapter. |

See [`theory/README.md`](theory/README.md) and [`theory/design-bounds.md`](theory/design-bounds.md) for the exact theorem-to-code mapping.

---

## Empirical Summary by Tier

### Add-on studies ([`benchmarks/add-on/`](benchmarks/add-on/))

Each study puts an adapter on top of an already strong model. The [results table](benchmarks/add-on/README.md) lists all thirteen with their status.

| Study | Target | Outcome | Link |
| :--- | :--- | :--- | :--- |
| **Checkout delivery time** (Olist) | Improve RMSE over global recalibration using only available receipts | −1.15% reduction [−2.64%, +0.27%] | [Checkout replay](benchmarks/add-on/delivery-olist/README.md) |
| **Regression forecasts** (8 series) | ≥3% median reduction, ≥5 positive intervals and sign p < 0.05 | −0.29% median, 2 positive intervals, p = 1.00 | [Forecast replay](benchmarks/add-on/eight-series/README.md) |

### Tier 1 — Held-Out Transfer Audits ([`benchmarks/heldout/`](benchmarks/heldout/))

| Audit | Target | Outcome | Link |
| :--- | :--- | :--- | :--- |
| **Delayed binary loss budget** (Airlines, Bank Marketing, shuffled control) | Retain raw RMA gain under a hard $\ln 2$ budget at 200 outstanding tickets | **Pass:** batch-sized ledger retained `85.5%–98.2%` of raw gain while capping excess $\le \ln 2$ | [`benchmarks/heldout/early-signals/README.md`](benchmarks/heldout/early-signals/README.md) |
| **Fixed-capacity review queues** (NYC flights, ULB card fraud, BankSim) | +10% hits over best baseline | **Missed target:** `+3.9%` on flights; card fraud exposed `17×` neutral lag-tempering blowup (`lag_anchor="frozen"` mitigated it, but missed BankSim target vs. frozen) | [`benchmarks/heldout/queues/README.md`](benchmarks/heldout/queues/README.md) |
| **Early peer sensors during outages** (Beijing PM2.5, ETT) | Beat same-information baselines | **Failed:** peer RMA cut outage RMSE `63%`/`17%` over local RMA, but same-information ridge won both | [`benchmarks/heldout/early-signals/README.md`](benchmarks/heldout/early-signals/README.md) |
| **Value-of-information label acquisition** (UCI SECOM, Occupancy) | −10% cost vs. comparators | **Missed target:** mandatory queries raised cost on both archives | [`benchmarks/heldout/acquisition/README.md`](benchmarks/heldout/acquisition/README.md) |
| **Financial market-budget transfer** (8 instruments × 2 tasks) | Beat frozen and simple baselines | **Negative on direction:** training constant beat budgeted RMA on `8/8` direction streams; `BinaryLossBudget` held $\ln 2$ cap across all 16 streams | [`benchmarks/tabular/finance/market-budget.md`](benchmarks/tabular/finance/market-budget.md) |

### Tier 2 — Tabular Development Suites ([`benchmarks/tabular/`](benchmarks/tabular/))

These streams were used during adapter design and are **development data**, not held-out tests. Key takeaways after the independent audit:

- **Regression (7 development streams):** The [reviewer](review/peer-review-tabular.md) found that the bike-sharing gain persisted with [lag features under weekly feedback](review/scripts/bike_lag_check.py). Air quality and Toulouse still need station-specific lags. The shuffled elevators control gives the adapter 4,000 extra labels. The optional [Gram mixer](docs/gram-regression.md) reduced mean RMSE by 0.82% and 1.31% at two seeds on five streams reserved only for evaluating that mixer.
- **Classification (9 streams):** Bare frozen LightGBM loses to recent label frequency on 4/6 drifting streams; ~70% of the headline drop vs. frozen is 2-parameter online recalibration, and on `covertype` (UCI file-order artifact) and `insects`, plain 1,000-row sliding-window kNN recovers 79%–108% of the remaining gain. River `AMF` beats RMA on `covertype` (`0.2267` vs `0.2322`) and `SRP` beats it on `insects_gradual` (`0.3789` vs `0.3853`).
- **Finance dev suite (7 streams):** Single-seed without CIs or HAR/EWMA baselines; River `AMF` beats frozen on `equity_tail_risk_alert` and River `ARF` (`0.2703`) beats both frozen (`0.3512`) and RMA (`0.3222`) on `fred_credit_spread_macro`.

<details>
<summary>Development suite summary tables &amp; charts (streaming classification, regression, finance, static)</summary>

#### Classification — 9 development streams (LogLoss, lower is better)

| Stream | Frozen LGBM | Global recal | `LGBM.refit` | River ARF | Adapter | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `electricity` | 0.6375 | 0.4994 | 0.4911 | 0.4841 | **0.4558** | −8.7% vs recalibration |
| `airlines` | 0.6144 | — | 0.5809 | 0.5932 | **0.5734** | |
| `bank_marketing` | 0.5620 | 0.2664 | 0.2674 | 0.2738 | **0.2498** | Mostly base-rate shift |
| `insects_abrupt` | 0.7141 | 0.4750 | 0.4089 | 0.3907 | **0.3816** | Plain kNN-1k gets `0.3922` |
| `insects_gradual` | 0.8896 | — | 0.4652 | **0.3818** | 0.3853 | River `SRP` gets `0.3789` |
| `covertype` *(file order)* | 0.6276 | 0.4247 | 0.3997 | 0.4020 | **0.2322** | Ordering artifact; River `AMF` gets `0.2267` |
| `churn_burst` *(synthetic)* | 0.5761 | — | 0.4318 | 0.4225 | **0.4151** | Synthetic label flip |
| `house_16H` *(shuffled)* | 0.2547 | — | 0.2810 | 0.3433 | **0.2535** | Zero-drift control |
| `nomao` *(shuffled)* | 0.0956 | — | 0.1262 | 0.1730 | **0.0945** | Zero-drift control |

#### Regression — 7 development streams (RMSE, lower is better)

The baseline column includes the [reviewer's stand-alone recalibrators](review/results/regression_retrain_recal_results.json). Choosing the better half-life in hindsight favors the baseline.

| Stream | Frozen LGBM | Best non-RMA | Adapter | vs. Frozen |
| :--- | :---: | :---: | :---: | :---: |
| `Bike_Sharing_Demand` | 115.72 | 64.17 (fast recal) | **58.31** | −49.6% |
| `NYC_Yellow_Taxis` | 5.407 | 4.627 (fast recal) | **4.401** | −18.6% |
| `UK_Air_Quality_PM10` | 7.532 | 7.238 (River AMF) | **6.165** | −18.2% |
| `Toulouse_Bikes` | 6.244 | 5.912 (River SRP) | **5.378** | −13.9% |
| `Elevators` *(shuffled)* | 2.563 | 2.549 (medium recal) | **2.454** | −4.3% *(extra labels)* |
| `Online_News_Popularity` | 0.921 | 0.894 (global recal) | **0.885** | −4.0% |
| `King_County_Houses` | 135.72 | 133.49 (medium recal) | **130.96** | −3.5% |

Full tables, retrain-matrix analysis, static 8-dataset holdout (`3 wins, 5 ties, p = 0.125`), and financial charts (`assets/benchmarks/finance_overview.png`, `assets/benchmarks/finance_regimes.png`, `assets/benchmarks/rma_*.png`) are documented in [`benchmarks/tabular/streaming/README.md`](benchmarks/tabular/streaming/README.md), [`benchmarks/tabular/finance/README.md`](benchmarks/tabular/finance/README.md), and [`benchmarks/tabular/static/README.md`](benchmarks/tabular/static/README.md).

</details>

### Tier 3 — Exploratory Foundation-Model Suites ([`benchmarks/foundation/`](benchmarks/foundation/))

Single-seed GPU/Colab explorations of `RepresentationAdapter` across [`llm/`](benchmarks/foundation/llm/), [`vlm/`](benchmarks/foundation/vlm/), [`tfm/`](benchmarks/foundation/tfm/), [`decision-models/`](benchmarks/foundation/decision-models/), [`scrutiny/`](benchmarks/foundation/scrutiny/), and [`socratic-killtest/`](benchmarks/foundation/socratic-killtest/). All raw scripts and JSON outputs are preserved with audit banners; none meet the equal-feature, fair-comparator, and uncertainty gates in [`docs/standards-and-gaps.md`](docs/standards-and-gaps.md) yet.

---

## Known Limits

- **No universal zero-harm without a budget wrapper:** Use `FrozenAdaptiveMixture` (immediate feedback) or `BinaryLossBudget` (delayed tickets) when a worst-case binary log-loss bound against the frozen model is required.
- **Unlearning scope:** `evict(ids)` never modifies the frozen base model. In `ResidualMemoryAdapter` (`online.py`), `evict(ids)` removes rows from the memory buffer exactly but does not undo prior mixture-weight or drift-EMA updates (`0.403` max probability drift under interleaved poisoning; [`review/results/evict_check.txt`](review/results/evict_check.txt)). In `RepresentationAdapter` (`universal.py`), `evict(..., exact_interleaved=True)` replays surviving post-eviction batch prefixes at $O(B_{\text{post}} \cdot W)$ worst-case cost (`12.1 s` / `76×` normal batch time at $W=5000$) and is bit-exact **only before the sliding window wraps** (`0.032` max probability drift after wrap; [`review/results/evict_universal_ABCD.txt`](review/results/evict_universal_ABCD.txt), [`review/results/evict_universal_E.txt`](review/results/evict_universal_E.txt)).
- **Calm streams:** Periodic retraining on all data beats a never-retrained frozen base on stationary streams; retrain the base and call `rebase()`.
- **Latency:** `ResidualMemoryAdapter` adds ~0.24–0.60 ms/row on one CPU core vs. ~0.001 ms/row for a bare GBDT.

---

<sub>MIT Licence · Contributors: <a href="https://github.com/8bitgfx">@8bitgfx</a> &amp; <a href="https://github.com/aviadr1">@aviadr1</a></sub>
