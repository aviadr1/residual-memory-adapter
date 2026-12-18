# Olist checkout replay

Separate operational follow-up to the forecasting audit. Locally specified
before scoring. Never pool orders or time periods as independent datasets.

* Predict days from purchase to recorded delivery capped at 30, including
  cancellations and missing receipts as 30. Use the order clock and destination,
  basket totals, seller geography and quoted delivery date at purchase.
  Assume the static order-items and address snapshots reflect checkout.
  Exclude fulfillment status, carrier dates, reviews, payments and customer IDs
  from the predictors. Use all orders from 2017 through July 2018.
* Fit a frozen LightGBM on Jan–Jul 2017. Reserve August for calibration.
  Score every checkout from October 2017 through July 2018. September is
  outstanding history. Before each day, release only labels available strictly
  before midnight. Compare receipt-time feedback (actual delivery or 30-day
  timeout, whichever comes first) with complete cohorts (release all at day
  30). Use the saved predictions when scoring expert weights. Never score
  pre-launch orders for mixture weights. Time is measured in order ranks.
* Use the forecasting suite's tree parameters and seeds 42, 43, 44.
  For each clock run the default adapter and a matched bare+global mixer
  with 1000 memory rows. Compare with the frozen tree, the delivery date
  quoted at purchase and a monthly expanding refit on all mature orders.
  Clip all forecasts to [0, 30].
* Primary metric is order-weighted RMSE reduction of full vs global on the
  receipt clock. Also report MAE, signed bias (prediction minus observation),
  mature-clock full vs global, mature vs receipt full and each full vs
  monthly refits. Use paired circular 30-day blocks, 10,000 draws at seed 42,
  pooling squared errors across model seeds within day. A positive lower
  95% bound on the primary comparison supports a gain in this replay only.
  Keep secondary contrasts descriptive. No tuning or stream selection.
