# Offline quote and retail classification

Local plan fixed before model fitting or scoring. Use both previously unused
binary purchase tasks from [TabReD](https://github.com/yandex-research/tabred),
default chronological splits. No test feedback. Treat all validation labels
as available before the test, an offline assumption. No timestamp, identifier
or other metadata as a predictor. Verify disjoint days and retail IDs, report
exact cross-split feature repeats. Homesite has no customer key.

* Tune CPU LightGBM on training rows with native missing values and category
  handling. Use February 2015 (Homesite) or April 20–22, 2013 (Ecom) of
  validation for early stopping and selection. Seed 0, four candidates with
  (leaves, learning rate, min leaf rows, L2) of (15,.05,100,5),
  (31,.05,50,3), (63,.06,50,3), (127,.05,100,10), feature fraction .8,
  at most 1200 rounds, patience 80 on ROC AUC. Reuse winner, repeat selected
  configuration and round count with seeds 1 and 2. No ensembling.
* Calibrate on the remaining validation days in archive order. Compare
  bare winner, Platt, beta calibration, isotonic, global-only RMA, full RMA
  and a same-label retrain on train plus all validation at fixed settings.
  Fit logistic calibrators with unit L2 regularization. RMA uses the repo
  expert defaults, 2048-row window, 256-row updates and last 8192 training
  rows for scaling. Predict the test as a single frozen snapshot at the
  next logical step. No within-test adaptation.
* Primary benchmark metric is ROC AUC. Also report natural-log loss clipped
  at 1e-6, Brier and accuracy at 0.5. Compare full RMA to every arm with
  paired 95% percentile intervals, resampling test dates with replacement
  10,000 times (seed 42), averaging metrics across the same seeds. Only six
  Ecom test dates, so treat intervals as descriptive. Require positive
  lower bounds against bare and all calibration controls on both tasks
  for a general improvement on a metric. Report refit separately.
* Record wall and process CPU time for all trials, fitting, calibration
  and test prediction. Count all tuning, including discarded candidates.
  Context from [Table 3](https://openreview.net/attachment?id=L14sqcrUC3&name=pdf)
  (Homesite / Ecom AUC) is LightGBM .9603 / .5758 and MLP-PLR / MLP
  ensembles .9629 / .6019 respectively. No timing comparison with external
  runs. Attribute gains only against the identical bare model.
