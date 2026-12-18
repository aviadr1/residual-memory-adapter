# Prediction-only correction on Chronos-3 and reported grid forecasts

Local protocol written before scoring. The existing eight series are
development data. The transfer test uses a different source, the US
[EIA-930 balance files](https://www.eia.gov/electricity/930-content/about.html).
Keep all 12 selected balancing authorities, including any losses. The
authorities share regional weather and generation conditions. This is
one panel, not twelve independent datasets.

* Pin [Chronos-3 Base](https://huggingface.co/amazon/chronos-3-base)
  to the revision in chronos_inputs.py. Use 56 complete UTC days of
  context slots (missing raw readings stay missing), 24 hourly targets,
  median point forecast and joint inference across regions at a single
  origin. No gradient steps. Compare with its own unchanged output.
  The model card gives a January 15, 2025 training cutoff.
* Start correction memory empty on September 1, 2025. Score January 1
  through June 29, 2026 (180 UTC days). Treat the previous day's final
  readings as known at midnight. This is a historical replay. Neither
  revisions nor actual release times are available. The separate
  operator comparison uses archived demand forecasts with the same
  feedback assumption. They can have different issuance times and
  inputs. Do not rank the two base models against each other.
* Adapt each region and base independently. Give the correction only
  its current forecast vector, previously issued forecasts and past
  targets. Use a seven-day cycle. Fit one pooled, regularized linear
  correction on forecast shape and residual histories. Estimate how
  much of the correction to deploy from prior out-of-sample errors.
  Compare with deploying the full linear correction, a rolling seven-day
  scalar bias, a seven-day per-hour bias and the original forecast.
  Score only observed target/forecast pairs. Advance state on missing
  days without inventing labels.
* Primary metric is RMSE, scored per authority, then median percent
  reduction over authorities. Also report MAE and a paired 95% interval
  for the median RMSE reduction, resampling seven-day circular blocks
  jointly across regions (10,000 draws, seed 42). For an accuracy win
  require a positive lower bound against the original model and positive
  median gain against both simple corrections. Report gains against the
  best of the three unadapted/simple controls per region in hindsight.
  Report model inference and additional adapter costs separately.
  A win on one model or one grid does not establish a universal gain.
