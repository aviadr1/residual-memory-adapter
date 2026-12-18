# Documentation Index & Epistemic Map

This directory holds active project standards, verified technical notes, and preserved historical research logs. Every document and benchmark suite in the repository is classified by its verification tier so readers can distinguish verified code and proofs from development suites and exploratory drafts.

---

## Active Documentation

| Document | Purpose |
| :--- | :--- |
| [`standards-and-gaps.md`](standards-and-gaps.md) | Independent gap ledger, missing prior work, and the **10 mandatory standards** for any future claim or submission. |
| [`../review/README.md`](../review/README.md) | The independent technical review behind the gap ledger: referee report, author response, reviewer reply, a peer review of the tabular core, and the reviewer's rerun scripts and outputs. |
| [`opportunities.md`](opportunities.md) | Post-audit research opportunities, ROI triage, and 2-week preregistered kill-test plan. |
| [`gram-regression.md`](gram-regression.md) | Verified paired regression-mixture note (`regression_mixture="gram"`) on five held-out regression streams with block-bootstrap CIs. |
| [`../README.md`](../README.md) | Repository overview, quickstart, architecture, and honest summary of verified vs. open claims. |
| [`../theory/README.md`](../theory/README.md) | Lean 4 machine-checked proofs, theorem-to-code mapping, and CI wiring checks. |
| [`../benchmarks/README.md`](../benchmarks/README.md) | Three-tier benchmark catalog (held-out audits, tabular dev suites, exploratory foundation-model suites). |
| [`../paper/README.md`](../paper/README.md) | Status of all manuscript drafts (none currently submission-ready). |
| [`../notebooks/README.md`](../notebooks/README.md) | Status and instructions for Colab/Jupyter notebooks. |

---

## Repository Epistemic Tiers

| Tier | Locations | What It Establishes |
| :--- | :--- | :--- |
| **Verified Code, Tests & Formal Proofs** | [`src/residual_memory_adapter/`](../src/residual_memory_adapter/), [`tests/`](../tests/), [`examples/`](../examples/), [`theory/`](../theory/) | Tested Python APIs (`ResidualMemoryAdapter`, `FrozenAdaptiveMixture`, `BinaryLossBudget`, `StaticResidualAdapter`, `SettledEvidenceMixer`, experimental `RepresentationAdapter`) and Lean 4 rational-arithmetic proofs for the single-expert and loss-budget bounds (not the deployed 12-expert IRLS mixer). |
| **Tier 1 — Held-Out / Locked Audits** | [`benchmarks/heldout/queues/`](../benchmarks/heldout/queues/), [`benchmarks/heldout/early-signals/`](../benchmarks/heldout/early-signals/), [`benchmarks/heldout/acquisition/`](../benchmarks/heldout/acquisition/), [`benchmarks/tabular/finance/market-budget.md`](../benchmarks/tabular/finance/market-budget.md) | Protocols committed before scoring with paired intervals and negative/null results reported equally. |
| **Add-on Studies** | [`benchmarks/add-on/`](../benchmarks/add-on/) | An adapter on top of an already strong model, one folder per study. Each row of the [results table](../benchmarks/add-on/README.md) states whether the study followed a local protocol or is exploratory. |
| **Tier 2 — Tabular Dev & Falsification Suites** | [`benchmarks/tabular/static/`](../benchmarks/tabular/static/), [`benchmarks/tabular/streaming/`](../benchmarks/tabular/streaming/), [`benchmarks/tabular/finance/`](../benchmarks/tabular/finance/), [`benchmarks/tabular/falsification/`](../benchmarks/tabular/falsification/) | Development benchmarks used during adapter design; useful for regressions and diagnostics, subject to the caveats in [`standards-and-gaps.md`](standards-and-gaps.md). |
| **Tier 3 — Exploratory Foundation-Model Suites** | [`benchmarks/foundation/llm/`](../benchmarks/foundation/llm/), [`benchmarks/foundation/vlm/`](../benchmarks/foundation/vlm/), [`benchmarks/foundation/tfm/`](../benchmarks/foundation/tfm/), [`benchmarks/foundation/decision-models/`](../benchmarks/foundation/decision-models/) | Single-seed GPU/Colab explorations of `RepresentationAdapter`. Require multi-seed reruns, equal-feature baselines, and missing runners before external claims. |
| **Archived Logs & Working Drafts** | [`archive/`](archive/), [`../paper/`](../paper/) | Historical research notes and working manuscripts preserved verbatim with audit notices; superseded by [`standards-and-gaps.md`](standards-and-gaps.md). |

---

## Naming & Organization Conventions

- **Directories:** lowercase `kebab-case` outside Python packages (`src/`, `tests/`).
- **Directory entrypoints:** `README.md` in every documentation, paper, notebook, and benchmark directory.
- **Technical notes & protocols:** lowercase `kebab-case` (`standards-and-gaps.md`, `gram-regression.md`, `protocol.md`, `market-budget.md`).
- **Python code & scripts:** PEP 8 `snake_case.py`.
- **Study folders:** a folder under `benchmarks/add-on/` holds `README.md`, `protocol.md`, the code with a `check.py`, and machine-written `results/`. Three studies have no `check.py` yet and one exploratory study has no `protocol.md`. See [`benchmarks/add-on/README.md`](../benchmarks/add-on/README.md).
- **Preservation rule:** Historical logs, failed benchmarks, and early drafts are kept under `archive/` or their original tier with explicit status headers rather than silently deleted.
