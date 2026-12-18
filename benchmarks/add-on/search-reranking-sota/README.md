# Search with a modern reranker

**Status:** Local protocol on FiQA; exploratory on NFCorpus and SciFact, whose test sets were examined in the earlier study; with a post-hoc signal analysis. [What the status words mean](../README.md#studies).

Can adaptive-gated residual memory improve a modern cross-encoder, or let a cheap CPU ranker replace one? The fast add-on improved calibrated BGE reranking where queries reused known relevant documents. FiQA's guard kept the add-on off. The CPU head alone already beat both zero-shot cross-encoders on NFCorpus and SciFact.

## What was tested

`BAAI/bge-base-en-v1.5` retrieves the same top 30 for every arm. The zero-shot rerankers are `cross-encoder/ms-marco-MiniLM-L6-v2` (`minilm`) and `BAAI/bge-reranker-v2-m3` (`sota`). The CPU logistic head uses dense and BM25 features. The calibrated BGE head (`sota_cal`) adds cross-encoder features.

Fast memory uses training residuals for the candidate document, weighted by similarity to the current query. The hybrid adds query-gated pair memory. Ridge, kNN, constant document lookup and ungated pair memory serve as controls. Configuration and activation come from validation data. [Protocol](protocol.md) · [Source pins](sources.json)

## Results

**Accuracy.** Adding memory to calibrated BGE improved nDCG@10 by 0.0321 on NFCorpus and 0.0475 on SciFact. Both intervals exclude zero. Neither comparison against simple kNN separates from zero, and the older pair memory scores slightly higher on both datasets. FiQA disabled the correction. See the subgroup analysis below for the risk of switching to the hybrid.

**Speed verdict withheld.** The original runs mixed timing protocols. The saved `win_b` fields and speed ratios are diagnostics only. The tables below exclude those fields. The separate CPU microbenchmark isolates the change to the document correction.

<!-- tables:start -->
### Headline nDCG@10

| Arm | nfcorpus | scifact | fiqa |
|---|---:|---:|---:|
| `bge` | 0.3743 | 0.7404 | 0.4063 |
| `minilm` | 0.3616 | 0.7040 | 0.3904 |
| `sota` | 0.3559 | 0.7427 | 0.4392 |
| `logistic` | 0.3798 | 0.7608 | 0.4166 |
| `logistic_ridge` | 0.3713 | 0.7835 | 0.4158 |
| `logistic_knn` | 0.4100 | 0.7937 | 0.4129 |
| `logistic_doc_lookup` | 0.3992 | 0.8019 | 0.4166 |
| `logistic_pair` | 0.4086 | 0.8197 | 0.4138 |
| `logistic_fast` | 0.4117 | 0.8113 | 0.4166 |
| `logistic_hybrid` | 0.4117 | 0.8305 | 0.4166 |
| `sota_cal` | 0.3824 | 0.7702 | 0.4537 |
| `sota_cal_ridge` | 0.3747 | 0.7916 | 0.4517 |
| `sota_cal_knn` | 0.4113 | 0.8056 | 0.4508 |
| `sota_cal_doc_lookup` | 0.4019 | 0.8112 | 0.4537 |
| `sota_cal_pair` | 0.4152 | 0.8217 | 0.4501 |
| `sota_cal_fast` | 0.4146 | 0.8176 | 0.4537 |
| `sota_cal_hybrid` | 0.4146 | 0.8338 | 0.4537 |

### Paired bootstrap 95% intervals

| Comparison | nfcorpus | scifact | fiqa |
|---|---:|---:|---:|
| `logistic_ridge - logistic` | -0.0085 [-0.0174, -0.0001] | +0.0227 [+0.0064, +0.0389] | -0.0008 [-0.0078, +0.0061] |
| `logistic_knn - logistic` | +0.0303 [+0.0207, +0.0400] | +0.0329 [+0.0147, +0.0514] | -0.0037 [-0.0072, -0.0003] |
| `logistic_doc_lookup - logistic` | +0.0195 [+0.0109, +0.0282] | +0.0411 [+0.0180, +0.0651] | +0.0000 [+0.0000, +0.0000] |
| `logistic_pair - logistic` | +0.0289 [+0.0185, +0.0394] | +0.0589 [+0.0373, +0.0819] | -0.0028 [-0.0058, -0.0001] |
| `logistic_fast - logistic` | +0.0319 [+0.0202, +0.0440] | +0.0505 [+0.0331, +0.0696] | +0.0000 [+0.0000, +0.0000] |
| `logistic_hybrid - logistic` | +0.0319 [+0.0202, +0.0440] | +0.0697 [+0.0466, +0.0951] | +0.0000 [+0.0000, +0.0000] |
| `logistic_fast - logistic_ridge` | +0.0404 [+0.0273, +0.0534] | +0.0278 [+0.0095, +0.0476] | +0.0008 [-0.0061, +0.0078] |
| `logistic_fast - logistic_knn` | +0.0017 [-0.0071, +0.0104] | +0.0176 [+0.0027, +0.0332] | +0.0037 [+0.0003, +0.0072] |
| `logistic_fast - logistic_doc_lookup` | +0.0125 [+0.0027, +0.0222] | +0.0094 [-0.0035, +0.0229] | +0.0000 [+0.0000, +0.0000] |
| `logistic_hybrid - logistic_fast` | +0.0000 [+0.0000, +0.0000] | +0.0192 [+0.0080, +0.0315] | +0.0000 [+0.0000, +0.0000] |
| `logistic_hybrid - logistic_pair` | +0.0031 [-0.0052, +0.0111] | +0.0109 [+0.0011, +0.0212] | +0.0028 [+0.0001, +0.0058] |
| `sota_cal_ridge - sota_cal` | -0.0078 [-0.0155, -0.0003] | +0.0214 [+0.0082, +0.0352] | -0.0020 [-0.0078, +0.0040] |
| `sota_cal_knn - sota_cal` | +0.0289 [+0.0188, +0.0387] | +0.0355 [+0.0188, +0.0536] | -0.0029 [-0.0063, +0.0003] |
| `sota_cal_doc_lookup - sota_cal` | +0.0194 [+0.0101, +0.0285] | +0.0410 [+0.0195, +0.0640] | +0.0000 [+0.0000, +0.0000] |
| `sota_cal_pair - sota_cal` | +0.0327 [+0.0218, +0.0438] | +0.0516 [+0.0296, +0.0752] | -0.0036 [-0.0068, -0.0007] |
| `sota_cal_fast - sota_cal` | +0.0321 [+0.0200, +0.0442] | +0.0475 [+0.0305, +0.0666] | +0.0000 [+0.0000, +0.0000] |
| `sota_cal_hybrid - sota_cal` | +0.0321 [+0.0200, +0.0442] | +0.0636 [+0.0412, +0.0878] | +0.0000 [+0.0000, +0.0000] |
| `sota_cal_fast - sota_cal_ridge` | +0.0399 [+0.0276, +0.0525] | +0.0260 [+0.0081, +0.0449] | +0.0020 [-0.0040, +0.0078] |
| `sota_cal_fast - sota_cal_knn` | +0.0033 [-0.0056, +0.0120] | +0.0120 [-0.0031, +0.0274] | +0.0029 [-0.0003, +0.0063] |
| `sota_cal_fast - sota_cal_doc_lookup` | +0.0127 [+0.0030, +0.0225] | +0.0065 [-0.0069, +0.0199] | +0.0000 [+0.0000, +0.0000] |
| `sota_cal_hybrid - sota_cal_fast` | +0.0000 [+0.0000, +0.0000] | +0.0161 [+0.0049, +0.0280] | +0.0000 [+0.0000, +0.0000] |
| `sota_cal_hybrid - sota_cal_pair` | -0.0006 [-0.0096, +0.0082] | +0.0120 [+0.0024, +0.0220] | +0.0036 [+0.0007, +0.0068] |
| `logistic - bge` | +0.0054 [-0.0025, +0.0137] | +0.0204 [+0.0067, +0.0352] | +0.0104 [+0.0036, +0.0172] |
| `sota - minilm` | -0.0057 [-0.0175, +0.0059] | +0.0388 [+0.0141, +0.0638] | +0.0488 [+0.0348, +0.0628] |
| `sota_cal - sota` | +0.0266 [+0.0146, +0.0393] | +0.0274 [+0.0102, +0.0452] | +0.0145 [+0.0045, +0.0245] |
| `logistic_fast - minilm` | +0.0501 [+0.0347, +0.0660] | +0.1073 [+0.0791, +0.1372] | +0.0262 [+0.0113, +0.0418] |
| `logistic_fast - sota` | +0.0558 [+0.0394, +0.0731] | +0.0686 [+0.0411, +0.0974] | -0.0226 [-0.0385, -0.0066] |
| `logistic_fast - sota_cal` | +0.0293 [+0.0166, +0.0419] | +0.0411 [+0.0214, +0.0626] | -0.0371 [-0.0486, -0.0257] |
| `sota_cal_fast - logistic_fast` | +0.0029 [-0.0020, +0.0077] | +0.0063 [-0.0059, +0.0187] | +0.0371 [+0.0257, +0.0486] |

### Seen and unseen subgroups

| Dataset | Group | Queries | `bge` | `minilm` | `sota` | `logistic` | `logistic_fast` | `sota_cal` | `sota_cal_fast` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nfcorpus | seen | 323 | 0.3743 | 0.3616 | 0.3559 | 0.3798 | 0.4117 | 0.3824 | 0.4146 |
| nfcorpus | unseen | 0 | — | — | — | — | — | — | — |
| scifact | seen | 165 | 0.7260 | 0.6766 | 0.7259 | 0.7443 | 0.8406 | 0.7567 | 0.8430 |
| scifact | unseen | 135 | 0.7580 | 0.7374 | 0.7633 | 0.7810 | 0.7755 | 0.7866 | 0.7866 |
| fiqa | seen | 0 | — | — | — | — | — | — | — |
| fiqa | unseen | 648 | 0.4063 | 0.3904 | 0.4392 | 0.4166 | 0.4166 | 0.4537 | 0.4537 |

### Selection and activation

| Dataset | Arm | Active | Params | Nonzero candidates | Nonzero queries |
|---|---|---|---|---:|---:|
| nfcorpus | `logistic_fast` | yes | alpha=2.0, beta=5.0, tau=0.6 | 0.7353 | 0.9381 |
| nfcorpus | `logistic_hybrid` | no | gamma=0.0, tau_q=0.9 | 0.0000 | 0.0000 |
| nfcorpus | `sota_cal_fast` | yes | alpha=2.0, beta=5.0, tau=0.6 | 0.7353 | 0.9381 |
| nfcorpus | `sota_cal_hybrid` | no | gamma=0.0, tau_q=0.9 | 0.0000 | 0.0000 |
| scifact | `logistic_fast` | yes | alpha=2.0, beta=5.0, tau=0.7 | 0.3630 | 0.5200 |
| scifact | `logistic_hybrid` | yes | gamma=2.0, tau_q=0.7 | 0.5200 | 0.5200 |
| scifact | `sota_cal_fast` | yes | alpha=2.0, beta=5.0, tau=0.85 | 0.2782 | 0.3600 |
| scifact | `sota_cal_hybrid` | yes | gamma=2.0, tau_q=0.7 | 0.5200 | 0.5200 |
| fiqa | `logistic_fast` | no | alpha=0.0, beta=10.0, tau=0.85 | 0.0000 | 0.0000 |
| fiqa | `logistic_hybrid` | no | gamma=0.0, tau_q=0.9 | 0.0000 | 0.0000 |
| fiqa | `sota_cal_fast` | no | alpha=0.0, beta=5.0, tau=0.85 | 0.0000 | 0.0000 |
| fiqa | `sota_cal_hybrid` | no | gamma=0.0, tau_q=0.85 | 0.0000 | 0.0000 |

### Post-hoc signals

| Dataset | Arm | Promote-only | Demote-only | Rescued | Lost | Pos cand (rel rate) | Neg cand (rel rate) | Beyond CE (pos corr) |
|---|---|---:|---:|---:|---:|---|---|---|
| nfcorpus | `logistic_fast` | 0.4080 | 0.3986 | 87 | 28 | 2952 (0.349) | 4173 (0.119) | — |
| nfcorpus | `sota_cal_fast` | 0.4107 | 0.4026 | 85 | 24 | 2896 (0.352) | 4229 (0.120) | 316 (279) |
| scifact | `logistic_fast` | 0.7975 | 0.7713 | 7 | 0 | 183 (0.831) | 3084 (0.004) | — |
| scifact | `sota_cal_fast` | 0.8060 | 0.7735 | 8 | 0 | 126 (0.944) | 2378 (0.002) | 17 (12) |
| fiqa | `logistic_fast` | 0.4166 | 0.4166 | 0 | 0 | 0 (—) | 0 (—) | — |
| fiqa | `sota_cal_fast` | 0.4537 | 0.4537 | 0 | 0 | 0 (—) | 0 (—) | 51 (0) |
<!-- tables:end -->

## Seen and unseen documents

A query is seen if any of its relevant documents was also relevant to a retained training query. This label-based grouping is descriptive. It differs from candidate presence in the memory, which is determined by training retrieval lists.

On NFCorpus, all 323 test queries are seen. On SciFact, fast memory improves nDCG@10 from 0.7567 to 0.8430 on 165 seen queries and leaves it at 0.7866 on 135 unseen queries. The hybrid drops unseen nDCG@10 by 0.0092, above the 0.002 harm tolerance. FiQA's 648 test queries are all unseen by this definition. Its results show that the validation guard can keep memory inactive in this setting.

## Compute and provenance

The [microbenchmark](results/kernel.json) alternates six timed runs per implementation after warm-up, using four BLAS threads and identical cached inputs. The old sparse path copied two 768-dimensional vectors for each matching pair. On NFCorpus those arrays took 3.75 GB. The new code compares element counts and tiles large operations. The corresponding cosine matrix takes 6.67 MB. These are calculated temporary array sizes, not peak process memory.

| Raw correction, full CPU batch | Original median | Tiled median | Speedup |
| --- | ---: | ---: | ---: |
| NFCorpus | 926.44 ms | 28.20 ms | 32.85× |
| SciFact | 149.04 ms | 5.76 ms | 25.86× |
| FiQA (stress test only) | 544.78 ms | 70.55 ms | 7.72× |

The largest absolute correction difference was below 7e-15. The speedups exclude retrieval, model inference and training. The comparison between the cheap CPU pipeline and GPU rerankers needs a clean run. The cache mixed on-disk and FP16 parameter sizes and different batching and warm-up procedures. A batch throughput ratio cannot establish single-query latency.

The first NFCorpus cache paired refreshed features with stale fitted margins. We retained the chosen hyperparameters and repeated the CPU evaluation for all three datasets, using cached GPU features. The deep verifier passed on this replay. The calibrated baseline changed two NFCorpus top tens and its mean by 0.000008. All 1,271 top tens for calibrated BGE plus fast memory were unchanged. The timing check still flags inconsistent model sizes. The archived runner hash identifies the evaluation code, not a single common feature-preparation run.

## What the memory catches

The signal analysis uses test labels after scoring. Positive corrections on both active datasets landed on relevant candidates more often than negative corrections did. For the calibrated fast arm, promotion by itself did more for mean nDCG@10 than demotion by itself on both NFCorpus and SciFact. The full arm brought more relevant documents into the top ten on 85 NFCorpus queries and 8 SciFact queries, while 24 and 0 queries lost relevant documents, respectively.

Against the calibrated head alone, fast memory added 233 relevant query-document pairs to top tens and removed 135 on NFCorpus. On SciFact it added eight and removed none. The generated signal table separately compares to zero-shot BGE, which also counts the effect of calibration. The reuse indicator depends on test judgments and cannot be used to select a production action.

## Standards

| Gate from [standards-and-gaps.md](../../../docs/standards-and-gaps.md#3-raised-scientific--engineering-standards-mandatory-going-forward) | Status | Why |
| --- | --- | --- |
| 1. Competitive primary reference | not met | The primary comparison uses the in-domain calibrated cross-encoder and reports a regularized parametric control. Calibration and the control are fitted once offline. The gate calls for online references. |
| 2. Equal features and calibration | met | Within each base, adapter and controls share the same candidate pool, embeddings and fitted margin. The zero-shot cross-encoders are separate replacement comparators. |
| 3. Causal versus oracle tuning | not applicable | This is a batch ranking study with validation selection and no online learning-rate sweep. |
| 4. Real versus synthetic shift | not applicable | The benchmark replays public query splits without synthetic shift injections or a temporal drift claim. |
| 5. Uncertainty and non-duplication | not met | Paired query bootstrap intervals are reported. The pipeline is deterministic and the study has no multi-seed block bootstrap or cross-stream rank test. |
| 6. Script-to-table reproducibility | met | The runner generates the tables from saved artifacts. Offline verification recomputes metrics, intervals and verdicts, and the deep report records the cache checks. |
| 7. Abstract–table consistency | met | This study describes the validation-selected arms, the seen-query scope, the hybrid harm and the null FiQA result. |
| 8. Held-out ablation and pruning | not met | Held-out controls and post-hoc ablations expose weak variants. The benchmark retains them for comparison and makes no deployment pruning claim. |
| 9. Technical terminology | met | The study describes a train-residual corrector with a similarity gate and makes no online safety or formal guarantee claim. |
| 10. Prior hypotheses and negative-result parity | not met | FiQA used a written local protocol. Earlier NFCorpus and SciFact test results motivated the rule, and the signal analysis is post-hoc. The same tables report gains, harm and null results. |

## Caveats

- NFCorpus and SciFact test sets were inspected in the earlier study and motivated the gate. FiQA was fresh for this comparison and has no relevant-document reuse. It tests the guard in that setting. The study has no fresh dataset with document reuse.
- The heads and memory use in-domain training feedback. MiniLM and the zero-shot BGE comparator do not. Treat differences in supervision as part of the comparison.
- Training residuals use in-sample margins. Pretraining overlap is unknown. The intervals are unadjusted for multiple comparisons, and the deterministic pipeline does not vary random seeds. Subgroups and signal analyses use test labels.
## Reproduce

To check timing provenance separately, run `python check_timings.py results/results.json <cache>` from this folder. It exits nonzero for the archived mixed timings. After evaluation, `python benchmark_kernel.py <cache>` reruns the isolated kernel benchmark. The commands below create a fresh cache if needed. Keep it separate from older runs. To replay the saved choices skip selection. The `tables` subcommand also prints the unverified timing diagnostics, which are omitted here.

From the repository root in PowerShell. Preparation needs CUDA and downloads the pinned inputs on a cache miss. The anchor check should return all six rows within 0.003 before selection.

```powershell
$study = 'benchmarks/add-on/search-reranking-sota'
$studyRoot = Join-Path $env:TEMP 'rma-retrieval-sota'
$studyEnv = Join-Path $studyRoot 'env'
$cache = Join-Path $studyRoot 'cache'
$studyPython = Join-Path $studyEnv 'Scripts/python.exe'
if (!(Test-Path $studyPython)) { uv venv --python 3.12 $studyEnv }
uv pip install --python $studyPython --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
uv pip install --python $studyPython -e '.[dev]' transformers==4.57.3 numpy==2.2.6 scipy==1.16.3 scikit-learn==1.7.2
& $studyPython "$study/run.py" prepare --cache $cache
& $studyPython "$study/run.py" anchors --cache $cache
& $studyPython "$study/run.py" select --cache $cache
& $studyPython "$study/run.py" evaluate --cache $cache
& $studyPython "$study/verify.py" --cache $cache --report "$study/results/verify-report.json"
$env:Path = "$(Join-Path $studyEnv 'Scripts');$env:Path"
python "$study/check.py"
```

With the repository's development dependencies installed, `python benchmarks/add-on/search-reranking-sota/check.py` checks the saved study offline. Run it directly because repository pytest collects from `tests/`.
