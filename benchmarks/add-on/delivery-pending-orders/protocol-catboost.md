# Transfer the pending-order adjustment to monthly CatBoost

Exploratory, written before running CatBoost. Olist was previously examined.
Use the same checkout features, 30-day capped recorded receipt target and
monthly mature-label cutoff. Keep the original dates and score August 2018
separately. Fit CatBoost with RMSE, 500 depth-7 trees, learning rate 0.05
and seeds 42–44. No early stopping or validation tuning. Compare with the
same exact tree plus the unchanged daily pending-order adjustment, globally
and by ZIP region, and with a simple mean correction using the most recent
seven days of fully matured issued errors (zero before any mature).

Report RMSE, MAE and signed bias. Use paired circular 30-day blocks for
the original ten months, pooling seeds before resampling. Check whether
the corrected model beats bare CatBoost and the global adjustment with
positive 95% lower bounds. Compare both bare and corrected models across
backbones and retain all results. A new backbone on these same orders
does not give independent marketplace replication.
