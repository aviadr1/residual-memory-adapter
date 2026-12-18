# Exploratory Scrutiny Gauntlets (`benchmarks/foundation/scrutiny/`)

**Tier 3 — Exploratory GPU Stress-Test Suite (merged via PR #24).**

> [!WARNING]
> **Audited & superseded by [`review/peer-review-pr24-blackbox.md`](../../../review/peer-review-pr24-blackbox.md) and [`review/reviewer-reply.md`](../../../review/reviewer-reply.md).**
> - `spike_b2_clean.py` handicapped linear residuals with a frozen unit slope (`1.0 * m0`) and coupled heavy L2 + short half-life on stationary domains. Re-running with learnable temperature `a * m0` and causal `(hl, l2)` selection ([`review/scripts/spike_b2_fair_linear_audit.py`](../../../review/scripts/spike_b2_fair_linear_audit.py)) overturns the "Ridge-Anchor Trap KILLED 5/5" conclusion.
> - `scrutiny_gauntlet_2_rag_icl_vs_urma.py` compared `Decoupled_URMA_BGE33M` against uncalibrated `0-Shot` (`2.99` NLL) and uncalibrated `RAG-ICL` without testing calibrated linear or kNN sidecars on the same `(m0, phi_BGE)` inputs or a constant base-rate baseline. See [`review/scripts/blackbox_sidecar_killtest.py`](../../../review/scripts/blackbox_sidecar_killtest.py) for the fair-baseline comparison with paired block-bootstrap 95% CIs.

Contains the original RTX 3090 scrutiny runners, figure generator, and recorded JSON artifacts comparing `RepresentationAdapter` against RAG-ICL, anti-forgetting LoRA sweeps, and Spike B2 falsifications:

- `scrutiny_gauntlet_1_antiforgetting.py` → `results/scrutiny_1a_fintwit_results.json`, `results/scrutiny_1b_civil_results.json`
- `scrutiny_gauntlet_2_rag_icl_vs_urma.py` → `results/scrutiny_2_rag_icl_results.json`
- `scrutiny_gauntlet_3_threat1_killtest.py` → `results/scrutiny_3_threat1_killtest.json`, `fig_threat1_killtest.png`, [`THREAT1_KILLTEST_REPORT.md`](THREAT1_KILLTEST_REPORT.md) *(Retracts Spike B2; proves calibrated convex linear head `a*m0 + W*phi + b` beats 11-expert `U-RMA` 6/6 on target NLL while `U-RMA` retains cross-style source retention on FinBERT, and both beat recalibrated `RAG-ICL`.)*
- `spike_b2_clean.py` → `results/spike_b2_results.json` *(Superseded & retracted by Gauntlet 3: frozen unit-slope `1.0*m0` misspecification.)*
- `generate_figures.py` → writes historical PR #24 figures into [`docs/archive/v05-triage/figures/`](../../../docs/archive/v05-triage/figures/)
- `generate_threat1_figure.py` → writes [`fig_threat1_killtest.png`](fig_threat1_killtest.png)

The [historical triage notes](../../../docs/archive/v05-triage/) preserve the original claims.
The [black-box audit](../../../review/peer-review-pr24-blackbox.md) reports the reruns.
See the [reviewer reply](../../../review/reviewer-reply.md) and [research standards](../../../docs/standards-and-gaps.md) for the multi-seed, equal-feature and chronological-drift checks required before external claims.
