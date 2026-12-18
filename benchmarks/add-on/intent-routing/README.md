# Classifying requests from ten labeled examples per intent

**Status:** Local protocol, with exploratory follow-ups. [What the status words mean](../README.md#studies).

The default `RepresentationAdapter` improved both class-mean classifiers on
[BANKING77](https://aclanthology.org/2020.nlp4convai-1.5/). A stronger kernel
classifier narrowed the gains. A much smaller local correction kept most
of the benefit and improved both encoders on a second dataset,
[CLINC150](https://aclanthology.org/D19-1131/). It is an experimental
benchmark method, separate from the package defaults.

**Optional gate.** A [follow-up on the same CLINC150 requests](results/packaged-results.json)
set the correction strength to zero on all five draws for each encoder.
Predictions reverted to the base. The gains below belong to the ungated
rule. See the [analysis](../../../paper/add-on-adaptation/draft.md#5-follow-up-tests).

## BANKING77

Top-1 accuracy on 3,080 test requests, averaged across five draws of 770
training requests. Each column uses the same frozen encoder throughout.
The [initial protocol](protocol.md) includes all rows through kernel ridge.
We added the last two rows after seeing how well kernel ridge worked.

| Method | [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | [BGE small](https://huggingface.co/BAAI/bge-small-en-v1.5) |
|---|---:|---:|
| Class mean | 79.27% | 85.03% |
| Class mean + default RMA | 80.72% | 86.08% |
| Class mean + kernel residual | 81.40% | 86.54% |
| Nearest example | 80.51% | 85.42% |
| Logistic regression | 83.37% | 87.01% |
| Kernel ridge | 83.92% | 86.08% |
| Calibrated kernel ridge + default RMA | 84.56% | 86.58% |
| Calibrated kernel ridge + local residual | 84.73% | 86.57% |

Paired 95% intervals in accuracy points resample whole intents 10,000
times after averaging support seeds. The gain from adding RMA to class
means was +1.45 [0.99, 1.97] for Qwen and +1.06 [0.60, 1.62] for BGE.
On kernel ridge it was +0.64 [0.27, 1.03] and +0.50 [0.20, 0.82].
BGE logistic regression still beat both kernel variants. See
[all arms, costs and intervals](results/results.json), including label-name
controls and log loss. Published [few-shot results](https://aclanthology.org/2023.genbench-1.14/)
use different supports and training budgets. These comparisons establish
no leaderboard position.

For each support example we predict its logits without its fold. Fit one
positive scale to all out-of-fold logits by minimizing support log loss.
This leaves top-1 choices unchanged. Store the difference between each
one-hot target and its calibrated probabilities. For a new request,
weight those errors by exp(25 × cosine similarity relative to the closest
match), divide by one plus the sum of weights, then add five times this
vector to the calibrated logits. The [implementation](kernel_check.py)
uses all support vectors. Ten folds hold out one shot per class each.

**Cost per support draw.** For Qwen and BGE respectively, fitting kernel
ridge including cross-fitting took 0.377 and 0.262 seconds. Scoring the
3,080 requests took 0.129 and 0.064 seconds. Default RMA added 11.19
and 10.28 seconds of inference. The local residual added 0.167 and
0.084 seconds. These single-threaded CPU measurements exclude embedding,
which took 20.49 seconds for Qwen across the whole split. The local
implementation builds a dense query-by-support matrix. It is intended
for small support sets.

## Transfer to CLINC150

The [transfer protocol](protocol-transfer.md) fixed the local rule before
scoring this dataset. No full RMA run here. Use 1,500 labels per draw,
4,500 in-scope test queries and 1,000 out-of-scope queries. Two training
rows with normalized text matching the test fold were excluded.

| Encoder | Calibrated kernel | Local vote | Local residual | Gain vs kernel, points | Gain vs vote, points |
|---|---:|---:|---:|---:|---:|
| Qwen | 93.15% | 92.51% | 93.43% | +0.28 [0.08, 0.53] | +0.92 [0.43, 1.43] |
| BGE | 91.12% | 90.44% | 91.44% | +0.32 [0.12, 0.55] | +0.99 [0.43, 1.57] |

All four intervals cleared zero. The correction also reduced log loss on
both encoders. In-scope detection AUROC using maximum class probability
went from 0.9370 to 0.9378 and 0.9354 to 0.9365. Voting was better for
detection at 0.9405 and 0.9411. See [transfer scores](results/transfer-results.json)
and [timings](results/transfer-timing.csv). The intervals omit uncertainty from
pretraining overlap, support choice and multiple comparisons. These data
provide no production timeline or user-level grouping.

## Follow-up on stronger logistic classifiers

After scoring both datasets we tested the same rule with five stratified
folds and calibrated logistic scores. [Results](results/logistic-results.json)
and [timings](results/logistic-timing.csv) include a separate check on
[SigLIP 2 aerial images](../aerial-imagery/README.md). Calibration alone
lowered the original vision logistic log loss from 1.0215 to 0.4379,
then local correction reached 0.4285. Only the Qwen accuracy interval
excludes zero. None of these comparisons is a fresh holdout.

| Classifier | Logistic | With local residual | Difference, points |
|---|---:|---:|---:|
| Qwen on BANKING77 | 83.37% | 84.16% | +0.79 [0.34, 1.30] |
| BGE on BANKING77 | 87.01% | 87.39% | +0.38 [−0.01, 0.78] |
| SigLIP 2 on RESISC45 | 87.29% | 87.78% | +0.49 [−0.04, 1.39] |

## Reproduce

Use Python 3.12 from the repo root. The checked-in class totals suffice
for offline verification. The GPU step downloads the pinned models and
[banking](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data)
and [CLINC](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de)
datasets into an external cache. For the last optional command, first
run the vision extraction instructions. Use a fresh output directory
if preserving the recorded timings.

```powershell
$dir = "benchmarks/add-on/intent-routing"
$cache = Join-Path $env:TEMP rma-intents
uv venv --python 3.12 "$cache/env"
$py = "$cache/env/Scripts/python.exe"
uv pip install --python $py -e . numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0 pandas==3.1.2
& $py "$dir/check.py"

uv pip install --python $py torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $py transformers==5.27.1
foreach ($model in "qwen","bge") {
    & $py "$dir/encode.py" $cache $model
    & $py "$dir/encode.py" $cache $model --clinc
}
& $py "$dir/run.py" $cache --out "$dir/results"
& $py "$dir/kernel_check.py" $cache --out "$dir/results"
& $py "$dir/summarize.py"
& $py "$dir/transfer.py" $cache --out "$dir/results"
& $py "$dir/logistic_check.py" $cache "$env:TEMP/rma-vision-transfer/vision.npz" --out "$dir/results"
```
