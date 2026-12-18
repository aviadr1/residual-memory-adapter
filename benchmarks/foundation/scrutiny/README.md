# Exploratory Scrutiny Gauntlets (`benchmarks/foundation/scrutiny/`)

**Tier 3 — Exploratory GPU Stress-Test Suite (merged via PR #24).**

Contains the RTX 3090 scrutiny runners, figure generator, and recorded JSON artifacts comparing `RepresentationAdapter` against RAG-ICL, anti-forgetting LoRA sweeps, and Spike B2 falsifications:

- `scrutiny_gauntlet_1_antiforgetting.py` → `results/scrutiny_1a_fintwit_results.json`, `results/scrutiny_1b_civil_results.json`
- `scrutiny_gauntlet_2_rag_icl_vs_urma.py` → `results/scrutiny_2_rag_icl_results.json`
- `scrutiny_gauntlet_3_threat1_killtest.py` → `results/scrutiny_3_threat1_killtest.json`, `fig_threat1_killtest.png`, [`THREAT1_KILLTEST_REPORT.md`](THREAT1_KILLTEST_REPORT.md) *(Retracts Spike B2; proves calibrated convex linear head `a*m0 + W*phi + b` beats 11-expert `U-RMA` 6/6 on target NLL while `U-RMA` retains cross-style source retention on FinBERT, and both beat recalibrated `RAG-ICL`.)*
- `spike_b2_clean.py` → `results/spike_b2_results.json` *(Superseded & retracted by Gauntlet 3: frozen unit-slope `1.0*m0` misspecification.)*
- `generate_figures.py` → writes historical PR #24 figures into [`docs/archive/v05-triage/figures/`](../../../docs/archive/v05-triage/figures/)
- `generate_threat1_figure.py` → writes [`fig_threat1_killtest.png`](fig_threat1_killtest.png)

Associated historical triage write-ups live in [`docs/archive/v05-triage/`](../../../docs/archive/v05-triage/). See [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md) and [`review/reviewer-reply.md`](../../../review/reviewer-reply.md) for the multi-seed, equal-feature, and chronological-drift gates required before external claims.
