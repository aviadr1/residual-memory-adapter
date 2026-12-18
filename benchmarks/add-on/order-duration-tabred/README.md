# How close can a small CatBoost get on TabReD?

**Status:** Local protocol. [What the status words mean](../README.md#studies).

**On both tasks a single 400-tree model came within 0.5% of the
original benchmark leaders.** Fitting took 26–32 seconds per seed.
The default adapter increased static RMSE at both model sizes.
For these tasks, use the compact tree alone.

## Published comparisons

We used the default chronological splits of [TabReD](https://github.com/yandex-research/tabred).
The reference scores are averages of three public five-model ensemble
reports for [Cooking Time, MLP-PLR](https://github.com/yandex-research/tabred/tree/b5ef15b3749f30da7a1eb8fba21a5b54d706bf32/paper/exp/mlp-plr/cooking-time/ensemble-5)
and [Delivery ETA, CatBoost](https://github.com/yandex-research/tabred/tree/b5ef15b3749f30da7a1eb8fba21a5b54d706bf32/paper/exp/catboost_/delivery-eta/ensemble-5).
The [TabM comparison, page 37](https://arxiv.org/pdf/2410.24210#page=37)
also reports 0.5461 for CatBoost on Delivery ETA. These are specific
published reference points. We did not reproduce the ensemble budgets
or establish the current best score across all methods.

### Static test week

RMSE in log minutes, lower is better. Each local score pools squared
errors across three separate fits, with no averaging of predictions.
The trees train only on training rows. The adapters additionally use
the final 8,192 validation labels and stay fixed throughout the test.

| Task | Test rows | Published ensemble | Trees | Bare | Global only | Full RMA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cooking Time | 41,648 | 0.480641 | 400 | 0.482997 | 0.482873 | 0.488127 |
| Cooking Time | 41,648 | 0.480641 | 1,600 | 0.482312 | 0.482210 | 0.487258 |
| Delivery ETA | 36,927 | 0.546077 | 400 | 0.547672 | 0.550949 | 0.553869 |
| Delivery ETA | 36,927 | 0.546077 | 1,600 | 0.546356 | 0.549697 | 0.552365 |

The compact tree missed the reference by 0.49% on cooking and 0.29%
on ETA. Full RMA widened those gaps to 1.56% and 1.43%, outside the
[1% screening tolerance](protocol.md). Versus the compact
global mixer its RMSE increased by 1.09% [0.63, 1.56] and 0.53%
[0.34, 0.69] respectively.

### Simulated feedback

Predict each hour together. Release a cohort only when the last event in
it is at least 24 hours old, using the expert forecasts saved at issue
time. Apply the same delay to validation labels used for initialization.
This experiment has access to earlier test outcomes and uses a simulated
clock. Compare only to the matched local controls.

| Task | Trees | Bare | Global only | Full RMA | Full RMSE reduction vs bare, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cooking Time | 400 | 0.482997 | 0.483360 | 0.484934 | −0.40% [−1.77, 0.79] |
| Cooking Time | 1,600 | 0.482312 | 0.482733 | 0.484363 | −0.43% [−1.83, 0.78] |
| Delivery ETA | 400 | 0.547672 | 0.546444 | 0.546332 | +0.24% [−0.20, 0.69] |
| Delivery ETA | 1,600 | 0.546356 | 0.545236 | 0.545253 | +0.20% [−0.24, 0.63] |

The global mixer captured almost all of the ETA improvement.
Intervals resample seven days jointly across methods and seeds with
10,000 draws. One week offers little evidence about future weeks.

## Measured cost

Mean elapsed seconds per seed on the same host, using CatBoost 1.2.10
with eight fitting threads. Setup includes validation warmup. Replay
includes prediction in hourly batches. Shared input preparation and
model serialization are excluded. Some training and evaluation jobs
overlapped, so treat elapsed ratios as approximate.

| Task | Method | Fit and setup | Replay | Total | Total CPU seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Cooking Time | 400 | 26.32 | 0.34 | 26.67 | 195.56 |
| Cooking Time | 400 + static RMA | 28.54 | 10.67 | 39.21 | 209.71 |
| Cooking Time | 1,600 | 95.81 | 0.34 | 96.16 | 716.71 |
| Delivery ETA | 400 | 31.71 | 0.30 | 32.01 | 238.26 |
| Delivery ETA | 400 + static RMA | 33.84 | 9.26 | 43.10 | 252.21 |
| Delivery ETA | 1,600 | 121.51 | 0.30 | 121.81 | 918.36 |

The compact tree occupied about 1.70 MB versus 6.74–6.76 MB for the
larger tree. It fit 3.64× and 3.83× faster than the larger local control.
These measurements cannot quantify savings against the published ensembles.

## Replay

Run in this directory with Python 3.12 and the project's dev extras.
The fit script downloads just the two preprocessed archives and verifies
SHA-256. Keep the default split even where extra archive rows exist.

```sh
python tabred_fit.py ~/.cache/rma-forecast/tabred
python tabred_replay.py ~/.cache/rma-forecast/tabred
python tabred_report.py ~/.cache/rma-forecast/tabred --out results
```

The [12 runs](results/tabred-runs.json) retain daily counts, squared errors and
timings for every arm. The [summary](results/tabred-results.json) includes
paired comparisons and costs. `python check.py` recomputes it from the runs.
