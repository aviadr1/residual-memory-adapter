# Forecast transfer audit protocol

Defined before the first scoring run on adapter revision `8400f4e`. This is a
local protocol, without external preregistration. The question comes from
[the tabular review](../../../review/peer-review-tabular.md), items 1 to 4.
Do local experts still help after giving retrained trees causal lag features
and an adaptive choice between bare predictions and global recalibration?

* One target each from Melbourne minimum temperature, Seattle precipitation,
  Spanish actual electricity price, Zurich NE5 consumption, US gasoline,
  US weighted ILI, monthly sunspots and Peyton Manning log page views.
  Take daily means of complete subdaily days. Use observed rows in time
  order. Assume final labels arrive at batch end. No release or revision lags.
* Forecast 7 observed days, 4 weeks or 3 months per batch. Skip 56 observations
  for lag history. Use whole batches, first half for initialization, remaining
  batches for evaluation. Give every learner the same calendar, horizon,
  previous batch and recent history features. No within-batch feedback.
* At the first test batch and every tenth thereafter, refit LightGBM on
  expanding history, reserving the most recent 15% for fresh calibration
  memory. Use 100 rounds, learning rate 0.05, 15 leaves, row and column
  fractions 0.85. No early stopping or tuning. Preserve mixture weights
  across refits. Window 4000. Evaluate seeds 42, 43, 44.
* **Primary comparison** is default RMA vs the identical online mixer with
  just frozen_base, global_fast and global_med. Secondary controls are
  a fixed small bank (frozen_base, global_fast, local_fast_tree), bare tree,
  individual global experts, a tree refit without withholding the tail,
  expanding standardized ridge (alpha 1, refreshed every batch),
  persistence and previous-batch repetition. Report all.
* Pool squared errors across seeds within each batch. Report percent reduction
  in RMSE relative to the primary control, with paired circular moving-block
  95% percentile intervals (10 batches per block, 10,000 draws, RNG seed 42).
  Count each stream once in the median and two-sided exact sign test,
  omitting exact ties. Intervals are marginal, conditional on the observed
  prediction paths. The sign test assumes independent stream signs.
* Require a median reduction of at least 3%, positive lower bounds on at
  least five of eight streams and sign p < 0.05. Otherwise leave the
  development result unconfirmed. No stream replacements or parameter
  changes after seeing scores. This tests a specific forecasting setting,
  not the entire range of tabular regression.
