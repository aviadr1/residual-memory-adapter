# SigLIP 2 land-use transfer

**Status:** Local protocol. [What the status words mean](../README.md#studies).

The default `RepresentationAdapter` had the lowest log loss, but the
primary accuracy comparison was inconclusive and the adapter cost more.
Against additive logistic regression it gained **0.41 percentage points**
(95% interval −1.58 to +2.73) and reduced log loss by **0.0544 nats**
(adapter minus control −0.1011 to −0.0163). Plain logistic regression had
the highest accuracy in the original comparison, 0.60 points above the adapter.
No compute win.

In an [exploratory follow-up](../intent-routing/README.md#follow-up-on-stronger-logistic-classifiers)
we calibrated the logistic classifier using source folds and added a
lightweight local correction. It classified 13 more images correctly,
reaching 87.78% (+0.49 points, interval −0.04 to +1.39). Its log loss
fell from 0.4379 after calibration to 0.4285 after correction.

| Head | Accuracy | Log loss | Fit (ms) | Predict (ms) |
|---|---:|---:|---:|---:|
| Frozen SigLIP 2 | 79.58% | 0.6247 | none | 0.38 |
| Temperature (T = 0.783) | 79.58% | 0.5999 | 4.29 | 0.40 |
| Cosine prototype | 83.11% | 0.6159 | 3.11 | 7.28 |
| Logistic | **87.29%** | 1.0215 | 444.56 | 6.20 |
| Additive logistic | 86.27% | 0.4403 | 494.68 | 5.73 |
| RepresentationAdapter | 86.69% | **0.3859** | 3294.05 | 1408.70 |

All fitted heads saw the same 1,899 labeled [UC Merced](https://faculty.ucmerced.edu/snewsam/papers/Yang_ACMGIS10_BagOfVisualWords.pdf)
U.S. aerial images. The test comprised 2,659 [NWPU-RESISC45](https://arxiv.org/abs/1703.00121)
Google Earth images across the 19 shared classes. The collections differ in
coverage, resolution and scene definitions. No target labels were used to fit
or tune. The RGB and perceptual duplicate screen removed one source repeat
and no targets. Overlapping sites, shifted crops and pretraining exposure
remain possible.

The adapter improved on frozen accuracy by 7.11 points (95% interval
+2.06 to +13.54). All intervals are paired class bootstraps with 5,000
draws. They reflect variation across 19 classes, conditional on one source
order, one checkpoint and one transfer direction. Secondary intervals are
unadjusted. The logistic heads used fixed regularization and no post-fit
recalibration, so the loss result does not establish superiority over a
calibrated linear probe.

[SigLIP 2 So400m at 384 pixels](https://huggingface.co/google/siglip2-so400m-patch14-384)
ran once in BF16 with batches of 16 on an RTX 3090. Shared encoding took
126.30 s including preprocessing, prompts and logits, excluding loading and
deduplication. Peak PyTorch reservation was 2,656 MiB. The table gives
incremental wall times for all source and target rows on an i9-12900KS
(single-thread BLAS, median of three after warm-up, shared machine).
The adapter took 6.7 times as long to fit and 246 times as long to predict
as additive logistic regression. It retained all 1,899 source rows.

## Reproduction

From this directory in PowerShell with uv and CUDA, using the measured
Python 3.12 environment and external cache.

```powershell
$dir = "$env:TEMP\rma-vision-transfer"
$env:HF_HOME = "$dir\hf"
$env:PYTHONDONTWRITEBYTECODE = "1"
$py = "$dir\venv\Scripts\python.exe"
uv venv "$dir\venv" --python 3.12.12
uv pip install --python $py torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $py transformers==4.57.6 huggingface-hub==0.36.2 tokenizers==0.22.2 sentencepiece==0.2.3 protobuf==7.37.0 numpy==2.5.5 scipy==1.18.1 pyarrow==26.0.1 pillow==13.0.0
& $py extract.py "$dir\vision.npz"
& $py score.py "$dir\vision.npz" "$dir\results.json"
```

The [runner](extract.py) pins the checkpoint and public Parquet mirrors
([UC Merced](https://huggingface.co/datasets/blanchon/UC_Merced),
[RESISC45](https://huggingface.co/datasets/timm/resisc45)). The
[scorer](score.py) imports the local adapter, measured at
`8400f4ec107826980820edcf4558c5a601fa2f33`. The protocol is [here](protocol.md)
and [results.json](results/results.json) includes all paired intervals, class counts
and final expert weights. No image files, features or model weights are
needed in the checkout.
