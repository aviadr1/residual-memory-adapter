# Exploratory Socratic Kill-Test Artifacts (`benchmarks/foundation/socratic-killtest/`)

**Tier 3 — Exploratory Colab T4 Suite (merged via PR #25).**

Preserves the recorded Colab T4 JSON and HTML chart from the guardrail hot-patching and `Laya` early-stopping kill-test run:

- `socratic_killtest_results.json`
- `socratic_killtest_chart.html`

Generated from [`notebooks/socratic_guardrail_and_laya_colab.ipynb`](../../../notebooks/socratic_guardrail_and_laya_colab.ipynb) (built via [`notebooks/build_socratic_killtest_notebook.py`](../../../notebooks/build_socratic_killtest_notebook.py)).

> **Audit notice ([`review/reviewer-reply.md`](../../../review/reviewer-reply.md) §6):**
> - The `Laya` early-stopping direction failed its own gate (model-free signals `0.768` vs `0.777` AUROC, `< 3%` savings, and `NoEarlyStop` outperforms all adaptive policies).
> - The guardrail phases use template wrappers (semi-synthetic), and `kNN` (`0.962` F1) already matches `RepresentationAdapter` (`0.965` F1) on ranking while `ER-LoRA` with a 256-row replay buffer loses `0.0` accuracy on retention.
> - The `T1.4A_Prospective_Collapse_Law_2of2` gate is **not** a validated law: it covers only 2 models (4 layers each), computed prediction and outcome in the same notebook run, and passed on a `0.01` NLL tolerance where the predicted layer was not the best layer on model 1.

See [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md) and [`review/reviewer-reply.md`](../../../review/reviewer-reply.md) for the full technical audit.
