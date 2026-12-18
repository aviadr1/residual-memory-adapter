# Independent technical review

An outside review of this repository's claims, carried out on 6 December 2026, with the reviewer's own reruns. `docs/standards-and-gaps.md` summarises its findings; these are the source documents.

## Documents

Read in this order.

| Document | What it is | Repository state reviewed |
| :--- | :--- | :--- |
| [`referee-report.md`](referee-report.md) | The original audit: what reproduces, a claim-by-claim ledger, novelty against prior work, and the first look at the foundation-model pull requests. | `main` at `c0ccd4c`, plus PRs #20 to #22 |
| [`author-response.md`](author-response.md) | The author's rebuttal and proposed way forward. | — |
| [`reviewer-reply.md`](reviewer-reply.md) | The reviewer's reply: an assessment of the proposed "frozen adaptation against online LoRA" paper, with a literature check. | `main` at `22c0eb3` |
| [`peer-review-tabular.md`](peer-review-tabular.md) | A forward-looking peer review of the tabular core: what is promising, and what needs more work, ranked. | `main` at `d24d492` |
| [`peer-review-pr24-blackbox.md`](peer-review-pr24-blackbox.md) | Peer review and live RTX 3090 rerun audit of PR #24's black-box sidecar, Spike B2, and Scrutiny Gauntlets, cross-checked against PR #29. | `main` at `8400f4e` |

The documents are dated snapshots. Later ones correct earlier ones where the repository changed or a new run changed the assessment, and say so. The two most important updates: `peer-review-tabular.md` finds the tabular regression result stronger than the first report suggested, while `peer-review-pr24-blackbox.md` runs live GPU Threat-1 kill-tests showing that PR #24's Spike B2 claim was an artifact of freezing a unit anchor slope and that a simple calibrated linear sidecar (`a * m0 + phi @ W + b`) ties or beats 11-expert `RepresentationAdapter` across all 9 audited neural benchmarks.

## Reviewer reruns

Each script states its protocol and which settings were fixed before running. Outputs are in [`results/`](results/).

| Script | Question | Output |
| :--- | :--- | :--- |
| [`scripts/baseline_check.py`](scripts/baseline_check.py) | Classification: how much of the gain do simple baselines and ablations recover? | `baseline_results.json` |
| [`scripts/retrain_recal_check.py`](scripts/retrain_recal_check.py) | Classification: does the gain hold against a retrained and recalibrated model? | `retrain_recal_results.json` |
| [`scripts/regression_retrain_recal_check.py`](scripts/regression_retrain_recal_check.py) | Regression: the same question, on all seven streams. | `regression_retrain_recal_results.json` |
| [`scripts/bike_check.py`](scripts/bike_check.py) | Bike sharing: how much of the headline is recalibration? | `bike_results.json` |
| [`scripts/bike_lag_check.py`](scripts/bike_lag_check.py) | Bike sharing: does the gain survive lag features and a ridge forecaster? | `bike_lag_results.json` |
| [`scripts/covertype_order_check.py`](scripts/covertype_order_check.py) | Is the covertype "drift" the file's row order? | `covertype_order.txt` |
| [`scripts/evict_check.py`](scripts/evict_check.py) | Tabular adapter: does eviction restore a never-poisoned model's predictions? | `evict_check.txt` |
| [`scripts/evict_universal_check.py`](scripts/evict_universal_check.py) | Representation adapter: the same, after the replay fix, with its cost. | `evict_universal_ABCD.txt`, `evict_universal_E.txt` |
| [`scripts/spike_b2_fair_linear_audit.py`](scripts/spike_b2_fair_linear_audit.py) | PR #24 Spike B2 (CLIP + ToxicBERT): does adding a learnable temperature `a` overturn "Ridge-Anchor Trap KILLED 5/5"? | `spike_b2_fair_linear_results.json` |
| [`scripts/blackbox_sidecar_killtest.py`](scripts/blackbox_sidecar_killtest.py) | PR #24 Gauntlet 2 (`Qwen2.5-3B` + `FinBERT`): does 11-expert U-RMA beat a calibrated linear or kNN sidecar on identical `(m0, phi)` inputs? | `blackbox_sidecar_killtest_results.json` |

To rerun a tabular check, install the package with the LightGBM and streaming extras. To rerun the two GPU audits (`spike_b2_fair_linear_audit.py`, `blackbox_sidecar_killtest.py`), install PyTorch with CUDA plus `transformers`, `datasets`, `scipy`, and `scikit-learn`. Most scripts take an output path as their first argument, and the multi-stream ones take stream names (or `--suite qwen|finbert`) after it.

```sh
pip install -e ".[lgbm,streaming]"
python review/scripts/bike_lag_check.py /tmp/bike_lag_results.json
python review/scripts/regression_retrain_recal_check.py /tmp/regression.json bike_sharing_demand uk_air_quality_pm10
python review/scripts/spike_b2_fair_linear_audit.py /tmp/spike_b2_fair.json
python review/scripts/blackbox_sidecar_killtest.py --suite qwen --out /tmp/bb.json
python review/scripts/blackbox_sidecar_killtest.py --suite finbert --out /tmp/bb.json
```

The tabular outputs were produced at `c0ccd4c` (spot-checked identical at `d24d492`), the eviction checks at `ae08271`, and the two GPU sidecar audits at `8400f4e` on a local RTX 3090 with paired block-bootstrap 95% CIs ($B=2000$).

## Limits

Each document ends with its own limits section. In short: the tabular reruns are single-seed without within-stream bootstrap CIs; the two GPU reruns add paired block-bootstrap 95% CIs ($B=2000$) on PR #24's development datasets (`CLIP`, `ToxicBERT`, `Qwen2.5-3B`, `FinBERT`) but do not rerun `Online LoRA` / `S-LoRA` or untouched real-timestamp streams; and literature dated after mid-2026 was checked by web search only.
