# Can recent labels improve a frozen classifier?

**Status:** Local protocol, with an exploratory follow-up. [What the status words mean](../README.md#studies).

**Yes for ranking and probability quality on these two offline tasks.**
Full RMA improved ROC AUC over the identical tuned LightGBM by 0.03834
on Ecom Offers and 0.00079 on Homesite quote conversion. Both gains
survived comparison with Platt, beta, isotonic and global-only RMA
using the same labels. Accuracy at 0.5 increased by 2.73 percentage
points on Ecom [2.06, 3.36] and an inconclusive 0.05 points on
Homesite [−0.07, 0.17].

**If fitting more trees is allowed, prefer that here.** Refitting the
tree model with validation rows scored higher on AUC and cost less
overall on both tasks. A small [exploratory correction](followup.md)
using the identical frozen model, features and calibration labels also
beat RMA on both AUC and log loss at lower cost. It fits 80 shallow
LightGBM trees with the original model's log odds as offsets. I added
this comparison after seeing Ecom point estimates. It shows the value
of using features beyond the scalar score and limits what we can
attribute specifically to residual memory.

## Scores

Each entry averages separate test metrics over three model seeds.
Positive differences favor RMA. The [protocol](protocol.md) fixes
the split, search and controls before fitting. The paired intervals
resample whole test dates 10,000 times, using the same dates across
seeds and methods. The AUC calculation includes all cross-day pairs
and half credit for ties. These are descriptive intervals conditional
on the fitted models. They omit uncertainty from model selection,
serial correlation across days and multiple comparisons. In particular,
Ecom has only six test days.

### Ecom Offers

| Method | AUC ↑ | Log loss ↓ | Brier ↓ | Accuracy ↑ | RMA minus arm, AUC [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen LightGBM | 0.56808 | 0.77961 | 0.26168 | 0.64532 | 0.03834 [0.02657, 0.04933] |
| Platt | 0.56808 | 0.64725 | 0.22753 | 0.64090 | 0.03834 [0.02657, 0.04933] |
| Beta | 0.56808 | 0.64740 | 0.22757 | 0.64418 | 0.03834 [0.02657, 0.04933] |
| Isotonic | 0.57272 | 0.64814 | 0.22656 | 0.64605 | 0.03370 [0.02431, 0.04182] |
| Global-only RMA | 0.56808 | 0.64768 | 0.22773 | 0.64294 | 0.03834 [0.02657, 0.04933] |
| Full RMA | 0.60642 | 0.62900 | 0.21881 | 0.67259 |  |
| Refit | 0.61979 | 0.62756 | 0.21774 | 0.67623 | -0.01337 [-0.01965, -0.00821] |
| Extra trees (exploratory) | 0.62662 | 0.61896 | 0.21430 | 0.67808 | -0.02020 [-0.02448, -0.01217] |

### Homesite Insurance

| Method | AUC ↑ | Log loss ↓ | Brier ↓ | Accuracy ↑ | RMA minus arm, AUC [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen LightGBM | 0.95862 | 0.18427 | 0.05627 | 0.92098 | 0.00079 [0.00047, 0.00115] |
| Platt | 0.95862 | 0.18435 | 0.05637 | 0.92094 | 0.00079 [0.00047, 0.00115] |
| Beta | 0.95862 | 0.18449 | 0.05641 | 0.92045 | 0.00079 [0.00047, 0.00115] |
| Isotonic | 0.95835 | 0.18588 | 0.05669 | 0.91924 | 0.00106 [0.00073, 0.00142] |
| Global-only RMA | 0.95862 | 0.18398 | 0.05618 | 0.92139 | 0.00079 [0.00047, 0.00115] |
| Full RMA | 0.95941 | 0.18306 | 0.05574 | 0.92147 |  |
| Refit | 0.96141 | 0.17945 | 0.05492 | 0.92280 | -0.00200 [-0.00261, -0.00138] |
| Extra trees (exploratory) | 0.96060 | 0.18130 | 0.05555 | 0.92110 | -0.00119 [-0.00185, -0.00049] |

The paired lower bounds for reductions in log loss and Brier score
also exceed zero against each original calibration control and the
bare tree on both tasks. [Aggregate results](results/results.json) include
every paired interval, individual seed metrics, expert weights, split
audits and timing. Gains there use the favorable sign for each metric.

## Data and comparability

These tasks come from the [TabReD default splits](https://github.com/yandex-research/tabred).
The [datasheet](https://github.com/yandex-research/tabred/blob/main/datasheet.md)
describes purchase after a retail promotion and purchase of an insurance
quote. This is an offline evaluation of historical conversion labels.
It does not evaluate underwriting decisions.

| Task | Training | Tuning | Calibration | Test |
| --- | ---: | ---: | ---: | ---: |
| Ecom, 119 inputs | 109,341 through 2013-04-19 | 7,663 Apr 20–22 | 16,598 Apr 23–24 | 26,455 Apr 25–30 |
| Homesite, 299 inputs | 224,320 through 2015-01-31 | 7,897 Feb | 12,241 Mar | 16,295 Apr 1–May 18 |

The benchmark validation set is split by calendar day into tuning and
calibration. No calibration or test labels enter tree selection. Each
calibrator receives all calibration labels. RMA retains the latest 2,048
rows and the accumulated expert weights. Test prediction uses one fixed
snapshot without updates. Refit uses all train and validation rows.
Actual outcome-release times are unknown. Assuming every preceding label
has matured by the next split could be optimistic, especially for retail.

The split indices cover every row exactly once with no overlapping
dates. We exclude both time and identifier metadata. All 160,057 retail
metadata IDs are unique. Homesite has only date metadata, so repeat
customers cannot be ruled out. No later partition has a byte-identical
input vector in an earlier one. This audit cannot establish that every
upstream engineered feature was available at the time of prediction.

[Rubachev et al., ICLR 2025, Table 3](https://openreview.net/attachment?id=L14sqcrUC3&name=pdf)
report LightGBM AUC of 0.5758 on Ecom and 0.9603 on Homesite.
Their MLP ensemble scored 0.6019 on Ecom and their MLP-PLR ensemble
0.9629 on Homesite. Our four-candidate CPU search fell below both
published LightGBM scores. The adapted models additionally use recent
validation outcomes for fitting. These comparisons give context only.
A direct claim of beating the published methods would require matching
their label access, tuning and seed budgets.

## Measured cost

Seconds on an Intel Core i9-12900KS, six LightGBM threads, shared host.
Fit, calibration and test prediction show mean wall time per seed. The
last two columns give totals for a method run independently across
all three seeds including the full search (5.74 s wall on Ecom,
62.79 s on Homesite). Seed 0 reuses the winning search fit where
applicable. The winners had 15 leaves per tree and 150 / 665 trees
respectively. Prediction includes base inference. Times exclude archive
loading, model serialization, evaluation and bootstrap computation.

| Task | Method | Fit | Calibrate | Predict | Total wall | Total CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ecom | Frozen LightGBM | 0.748 | 0.000 | 0.052 | 7.274 | 41.766 |
| Ecom | Platt | 0.748 | 0.044 | 0.053 | 7.408 | 42.313 |
| Ecom | Beta | 0.748 | 0.042 | 0.048 | 7.388 | 42.359 |
| Ecom | Isotonic | 0.748 | 0.034 | 0.048 | 7.362 | 42.219 |
| Ecom | Global-only RMA | 0.748 | 0.392 | 0.066 | 8.493 | 48.453 |
| Ecom | Full RMA | 0.748 | 4.653 | 6.954 | 41.936 | 210.141 |
| Ecom | Refit | 0.875 | 0.000 | 0.051 | 8.514 | 49.313 |
| Ecom | Extra trees (exploratory) | 0.748 | 0.166 | 0.076 | 7.845 | 44.813 |
| Homesite | Frozen LightGBM | 15.746 | 0.000 | 0.162 | 94.686 | 521.453 |
| Homesite | Platt | 15.746 | 0.129 | 0.159 | 95.061 | 523.453 |
| Homesite | Beta | 15.746 | 0.130 | 0.172 | 95.108 | 523.625 |
| Homesite | Isotonic | 15.746 | 0.124 | 0.162 | 95.057 | 523.688 |
| Homesite | Global-only RMA | 15.746 | 1.181 | 0.202 | 98.347 | 542.281 |
| Homesite | Full RMA | 15.746 | 6.661 | 7.688 | 137.247 | 676.078 |
| Homesite | Refit | 17.991 | 0.000 | 0.149 | 117.211 | 648.141 |
| Homesite | Extra trees (exploratory) | 15.746 | 0.341 | 0.198 | 95.814 | 528.156 |

## Reproduction

From this directory in a Python 3.12 environment, run in order.

```sh
python -m pip install -r requirements.txt
python fit.py
python run.py
```

[fit.py](fit.py) downloads two [preprocessed archives](https://www.kaggle.com/datasets/irubachev/tabred),
checks SHA-256 and writes models and trial timings to the ignored
`.cache/` directory. [run.py](run.py) imports the adapter from this
checkout, validates base-score agreement, checks the weighted AUC
calculation against scikit-learn, and writes aggregate results. The cache
is disposable. No data, row-level predictions or models are distributed.
