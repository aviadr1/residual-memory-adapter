# Working Manuscript Drafts

> [!WARNING]
> **None of the drafts in this directory are ready for external submission.**  
> All manuscripts are preserved as working historical drafts with audit banners pointing to [`docs/standards-and-gaps.md`](../docs/standards-and-gaps.md). Any future submission must pass all 10 gates in [`docs/standards-and-gaps.md#3-raised-scientific--engineering-standards-mandatory-going-forward`](../docs/standards-and-gaps.md#3-raised-scientific--engineering-standards-mandatory-going-forward).

## Manuscript Tracks

| Directory | Files | Original Scope | Current Audit Status |
| :--- | :--- | :--- | :--- |
| [`add-on-adaptation/`](add-on-adaptation/) | `draft.md`, written by `build.py` from `draft.src.md`, `claims.py` and the results files | The ten [add-on studies](../benchmarks/add-on/README.md): corrections on top of refitted trees, Chronos-3 and modern encoders | **Working draft. Not submission-ready.** By its own count it meets two of the ten gates, partly meets five and does not meet three (uncertainty, pruning, hypotheses in advance). Every positive result rests on one dataset, and its hypothesis was made after the results. `check.py` keeps its numbers equal to the results files in CI. |
| [`static-gbdt/`](static-gbdt/) | `main.tex`, `article.md`, `references.bib` | `v0.1` offline leaf-kernel post-processor (`StaticResidualAdapter`) | **Superseded / Historical.** Static 8-dataset holdout is 3 wins, 5 ties ($p = 0.125$) vs. untuned base models; bibliography requires prior-work additions (IBUG, RF-GAP, MoDeVa 2.0) and citation cleanup (`DyGB`). |
| [`universal-foundation-models/`](universal-foundation-models/) | `draft.md` | `v0.5` cross-modality `RepresentationAdapter` (CLIP, FinBERT, ToxicBERT, Qwen2.5-1.5B, TabPFN-v2) | **Do Not Submit — Major Revision Required.** Abstract contradicts tables ("7/7 dominance"), attributes cross-track stress tests to Qwen, uses single-seed GPU runs with unequal FinBERT features, truncated Qwen LoRA sweep, and calls a 7-row heuristic a "Law." |
| [`decision-models/`](decision-models/) | `draft.md` | `v0.6` "System 1.5" neural decision-model adaptation (`Laya` early stopping, routers) | **Do Not Submit — Unreproducible.** Flagship `Laya` trajectory runner is missing from the repo, Colab notebook has no saved outputs, `NoEarlyStop` (`44.68%`) beats all adaptive policies, and proxy/synthetic setups are under-disclosed. |
