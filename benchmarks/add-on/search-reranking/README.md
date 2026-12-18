# Reranking scientific documents with historical judgments

**Status:** Local protocol, with a post-hoc check for document reuse. [What the status words mean](../README.md#studies).

The binary `RepresentationAdapter` improved mean nDCG@10 over its frozen
logistic head by **0.0291 on NFCorpus** and **0.0589 on SciFact**. A simpler
way to use the same memory, adding a weighted kNN label score, matched it
on NFCorpus. On SciFact the residual correction beat that control by 0.0260.
The gain over logistic was concentrated on queries about previously relevant
documents. On the other SciFact queries, the correction hurt ranking.

## Held-out results

All rerankers saw the same top 30 documents per query from a full-corpus
[BGE-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) cosine search.
[MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
is a frozen MS MARCO cross-encoder. BM25 here scores only the dense candidates
for ranking. The blend, logistic head and memory methods use in-domain feedback.

| Method | NFCorpus nDCG@10 | SciFact nDCG@10 |
|---|---:|---:|
| BGE | 0.3743 | 0.7404 |
| BM25 | 0.3484 | 0.6881 |
| Tuned BGE + BM25 | 0.3817 | 0.7561 |
| MiniLM cross-encoder | 0.3616 | 0.7040 |
| Logistic head | 0.3795 | 0.7608 |
| Logistic + kNN | **0.4100** | 0.7937 |
| Logistic + RMA | 0.4086 | **0.8197** |
| Perfect ordering of retrieved candidates | 0.5558 | 0.9283 |

| RMA minus comparator | NFCorpus paired 95% CI | SciFact paired 95% CI |
|---|---:|---:|
| Logistic head (primary) | +0.0291 [0.0187, 0.0398] | +0.0589 [0.0373, 0.0819] |
| Logistic + kNN | -0.0013 [-0.0063, 0.0034] | +0.0260 [0.0124, 0.0403] |
| Tuned blend | +0.0269 [0.0161, 0.0375] | +0.0635 [0.0408, 0.0879] |
| MiniLM | +0.0470 [0.0332, 0.0614] | +0.1157 [0.0858, 0.1467] |

Intervals resample queries with replacement 10,000 times. They condition on
these fitted models and assume independent queries. Related claims may make
the intervals too narrow. See [all comparisons and timings](results/results.json)
and the [protocol fixed before ranking](protocol.md).

## What the experiment measures

We use the [BEIR archives and train/test judgments](https://github.com/beir-cellar/beir#available-datasets)
for [NFCorpus](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/)
and [SciFact](https://github.com/allenai/scifact). Archive MD5s matched the BEIR
table. The runner pins archive and weight SHA-256 hashes and model revisions.

| Dataset | Documents | Train / validation / test queries | Train pairs | Positive pairs | Mean recall@30 | Queries with no retrieved positive |
|---|---:|---:|---:|---:|---:|---:|
| NFCorpus | 3,633 | 2,582 / 323 / 323 | 77,460 | 13,438 | 0.2458 | 60 |
| SciFact | 5,183 | 643 / 164 / 300 | 19,290 | 685 | 0.9277 | 21 |

We removed normalized query-text overlaps from earlier splits, retaining
every official test query. Validation uses NFCorpus dev and a text-hash
partition of SciFact train. The head learns from dense and lexical scores
and rank features. RMA stores 1,536-dimensional query-document pairs and
their labels and logits. The single local expert estimates a logit correction
from 64 neighboring pairs. The kNN comparator uses their smoothed relevance
log odds directly. Both chose multiplier 1 on NFCorpus and 2 on SciFact.
The blend chose BM25 weights 0.3 and 0.5 respectively.

The [trec_eval convention](https://github.com/usnistgov/trec_eval/blob/master/m_ndcg_cut.c)
uses raw grades and the ideal ranking over all judgments. A query with
no retrieved positives scores zero. Unjudged pairs are treated as negatives,
which can penalize valid alternatives. NFCorpus train grades are binary,
while validation and test also contain grade 2. Pretraining overlap with these
public datasets is unknown. No test judgments are used to fit or select models.
NFCorpus relevance labels were extracted automatically by its creators.

## Post-hoc check for document reuse

After scoring, we grouped test queries by whether **any** relevant document
was also relevant to a training query, using the full train judgments.
This checks transfer to new queries against a shared collection. Documents
without a training positive might still have appeared as unjudged candidates.

| SciFact group | Queries | Logistic | Logistic + kNN | Logistic + RMA |
|---|---:|---:|---:|---:|
| At least one shared positive | 165 | 0.7443 | 0.8290 | 0.8684 |
| No shared positive | 135 | 0.7810 | 0.7505 | 0.7601 |

All 323 NFCorpus queries had a shared positive. These descriptive subgroups
use test labels and cannot serve as a routing rule. The audit rerun reproduced
all aggregate scores, confidence intervals and selected settings exactly.

## How much does a document lookup recover?

We added three controls after seeing the overlap result. Each uses only
training candidates, with its multiplier chosen on validation from 0,
0.25, 0.5, 1 and 2. Add the correction to the same logistic margin.

| Correction | NFCorpus | SciFact | SciFact without a shared positive |
|---|---:|---:|---:|
| None | 0.3795 | 0.7608 | 0.7810 |
| Ever positive in training candidates | 0.3810 | 0.7818 | 0.7543 |
| Residuals for this document | 0.3992 | 0.8019 | 0.7376 |
| Same document, weighted by query similarity | 0.4061 | 0.7990 | 0.7812 |
| Full pair search with RMA | 0.4086 | 0.8197 | 0.7601 |

The two residual controls sum training errors (label minus probability)
and divide by 0.5 plus the sum of p(1−p). The second weights both sums
by exp(10 × (query cosine − 1)). Unseen documents get zero correction.
The code indexes training candidates by document and computes a dense
query similarity matrix, so scoring still scales with training queries.

On SciFact, RMA beat the best of these controls by 0.0178 [0.0065, 0.0295].
On NFCorpus, the difference from the similarity-weighted correction was
0.0026 [−0.0051, 0.0102]. In the [same replay](results/history.json), scoring all
three lookup controls together took 0.019 s on NFCorpus and 0.003 s on
SciFact. RMA correction took 8.63 s and 2.10 s respectively. This excludes
shared retrieval and encoding. All original scores reproduced exactly.
These are exploratory comparisons on previously inspected test sets.

## Compute

First run, total wall seconds per stage on a shared Windows machine. Neural
inference used an RTX 3090, FP16, batch 32 and synchronous copies back to CPU.
The NumPy adapter ran on CPU with four BLAS threads. Peak CUDA tensor allocation
was 573.4 MiB with both models loaded. Timings exclude downloads and model load.

| Stage | NFCorpus | SciFact |
|---|---:|---:|
| Encode corpus once | 15.47 | 19.70 |
| Fit logistic / populate RMA | 0.076 / 1.099 | 0.025 / 0.238 |
| Retrieve all test lists | 0.277 | 0.347 |
| BM25 + logistic features and scoring | 0.014 | 0.038 |
| Additional RMA search and correction | 13.45 | 3.61 |
| MiniLM reranking instead | 12.38 | 8.62 |

Exact CPU search scales with the number of stored pairs. The raw vectors alone
require about 454 MiB and 113 MiB, respectively. RMA reranked SciFact faster
than MiniLM, but took slightly longer on NFCorpus. The kNN timer in the JSON
counts only aggregation after reusing the adapter's neighbor search. These are
batched measurements under variable load, unsuitable as per-request latencies.

## Reproduce

Run from the repository root with Python 3.12 and uv. This PowerShell
example uses a fresh environment and data cache in the temporary directory.

```powershell
$work = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
$py = "$work/env/Scripts/python.exe"
uv venv --python 3.12 "$work/env"
uv pip install --python $py torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $py transformers==4.57.3 numpy==2.2.6 scipy==1.16.3 scikit-learn==1.7.2
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = "4"
& $py -B benchmarks/add-on/search-reranking/run.py --cache "$work/cache" --output "$work/results.json"
& $py -B benchmarks/add-on/search-reranking/run.py --cache "$work/cache" --history-check --output "$work/history.json"
```

The runner imports the checkout directly, downloads only public files and
writes aggregate JSON. CPU-only execution uses FP32 and may change close
rankings. The protocol hash in the JSON uses UTF-8 text with LF newlines.
