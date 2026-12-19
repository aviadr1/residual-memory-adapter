# Add-on studies

Each study here puts an adapter on top of a model that is already strong, such as monthly retrained trees, a pretrained forecaster or a modern encoder, and asks whether the adapter adds anything. Every study has its own folder with the same parts. The exceptions are listed below.

See [When to use RMA](../../docs/when-to-use-rma.md) for recommendations, alternatives and the next tests.

## Studies

| Study | Question | Result | Status |
| :--- | :--- | :--- | :--- |
| [Universal adapter](universal-adapter/README.md) | Can one frozen self-selecting adapter discover the right memory across unseen domains with zero tuning? | Beat monthly LightGBM on 20 EU grids (Top-10 v1 +4.35% at −66.5% CPU; 10 disjoint v2 +3.28% at −51.2% CPU) and Austin 311 (+12.77% over backlog-aware monthly; frozen+v2 +19.39% at −49.6% CPU); zero-harm on SF 311 (+0.56% v2; frozen +10.63%) and HWU64 (+0.00 pp on logistic); beat calibrated BGE-reranker-v2-m3 on cached NFCorpus/SciFact (5.2–5.9× faster in v2) while abstaining on FiQA. | Local protocol on EU grids (20 countries), SF 311, Austin 311, HWU64; CPU unification on cached search |
| [NYISO across years](grid-load-nyiso-replication/README.md) | Can a yearly tree plus 13 weights match monthly refits at half the CPU? | The yearly hybrid passed on 2022–2024, using 29% of the model CPU. Standalone weights missed the margin. | Local protocol, secondary candidate. Best-model comparison exploratory |
| [Municipal closures](service-requests-311/README.md) | Does the pending-order adapter help when a monthly tree sees backlog counts? | Chicago improved, NYC housing worsened and NYC environmental requests were inconclusive. Both cross-stream criteria failed. | Local protocol, exploratory switch |
| [Calibrated cross-encoder](search-reranking-sota/README.md) | Can memory improve BGE-reranker-v2-m3? | Gains on two previously inspected collections with document reuse. Inactive on FiQA. Pipeline speed unresolved. | Exploratory on NFCorpus and SciFact, local protocol on FiQA |
| [Scientific search](search-reranking/README.md) | Can feedback improve BGE reranking? | RMA improved nDCG@10 by 0.0589 on SciFact and 0.0291 on NFCorpus over logistic reranking. It lost on SciFact queries without a previously relevant document. | Local protocol, with a post-hoc check for document reuse |
| [Request routing](intent-routing/README.md) | Can ten examples per intent improve Qwen and BGE classifiers? | RMA improved both class-mean and kernel classifiers on BANKING77. A cheaper local residual added 0.28 and 0.32 accuracy points on CLINC150. An optional gate lost both gains. | Local protocol, with exploratory follow-ups |
| [Aerial imagery](aerial-imagery/README.md) | Does SigLIP 2 transfer across scene collections? | RMA raised frozen accuracy from 79.58% to 86.69% and had the lowest log loss. A logistic classifier reached 87.29% at lower cost. | Local protocol |
| [Retail and insurance](retail-insurance/README.md) | Can new labels improve LightGBM ranking? | RMA beat the frozen classifier and calibration controls on both tasks. Refitting and fitting extra trees achieved higher AUC at lower cost. | Local protocol, with an exploratory follow-up |
| [Checkout delivery](delivery-olist/README.md) | How does receipt timing affect forecasts on 65,327 Olist orders? | Standard RMA failed to beat monthly refits on RMSE either as a replacement or as an add-on. | Local protocol, with exploratory controls |
| [Orders still in transit](delivery-pending-orders/README.md) | Does counting unfinished orders improve monthly refits on the same Olist orders? | The pending-order adapter reduced monthly LightGBM RMSE by 4.91% and CatBoost RMSE by 4.85%. It also gained 3.24% on top of the backlog-aware LightGBM model. | Exploratory |
| [NYISO](grid-load-nyiso/README.md) | Can recent errors improve the operator's day-ahead load forecasts? | A 13-weight correction reduced MAE by 17.73% in 2026. | Local protocol, then a second one for 2026 written after the 2025 scores |
| [Chronos-3 and EIA](grid-load-chronos/README.md) | Does blending a corrected operator forecast with Chronos-3 help? | The initial 2.14% median RMSE gain shrank to 0.357% on a second panel. Its interval included zero. | Post-hoc blend, failed replication criterion |
| [TabReD](order-duration-tabred/README.md) | Can a small CatBoost approach the original ensemble results on two order-duration tasks? | The compact tree did so without the adapter. | Local protocol |
| [Regression forecasts](eight-series/README.md) | Does local adaptation improve retrained, recalibrated forecasts on eight new series? | Four wins, median RMSE reduction −0.29%, sign p = 1.00. | Local protocol |

**Local protocol** means the rules in `protocol.md` were written on this machine before scoring. They were not registered anywhere. **Exploratory** means the data had already been examined when the comparison was chosen. **Post-hoc** means the comparison was added after the scores were seen.

This table is the index of these studies, and each study's README repeats its status under the title. The root README and `docs/standards-and-gaps.md` quote some of the same numbers. The [working paper draft](../../paper/add-on-adaptation/draft.md) reads all of its numbers from the `results/` folders here.

## What is in a study folder

| Part | Contents |
| :--- | :--- |
| `README.md` | The question, the status, the base model, the result with its table, and the command to rerun it. |
| `protocol.md` | The rules fixed before scoring. A later protocol is named `protocol-<name>.md`. `delivery-pending-orders` is exploratory and has separate protocols for the CatBoost and backlog comparisons. |
| `*.py` | The code. `check.py` recomputes the README's numbers from `results/` and reruns the leakage checks, with no downloads. |
| `results/` | Files written by the scripts: summary JSON, per-row or per-day losses, and timings. Nothing here is edited by hand. |

Lists of download addresses and checksums (`sources.json`) sit beside the code, because a person writes them before a run.

[`common/`](common/) holds what several studies share: the seeds, the expert banks, the tree fit and the paired bootstrap in `replay.py`, and the comparison helper for checks in `checks.py`. A script that needs them, or a module from another study, adds that folder to `sys.path` in one line at the top.

## Checking the saved results

```sh
python -m pip install -e ".[dev]"
python benchmarks/add-on/delivery-pending-orders/check.py
```

CI runs every `check.py`. Ten studies have one. `search-reranking`, `aerial-imagery` and `retail-insurance` keep a summary JSON without the per-row outputs needed for recomputation. The two [follow-up snapshots](../../paper/add-on-adaptation/README.md#follow-up-sources) also have only aggregate checks here.

## Adding a study

1. Make a folder with a short lowercase name that says what is predicted, such as `service-requests-311`.
2. Write `protocol.md` before scoring and commit it first.
3. Have the scripts write to `results/`, and quote those files from the README.
4. Add `check.py`, then a row to the table above with the status.
