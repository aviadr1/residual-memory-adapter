# NYISO operator comparison

Fixed locally after the January 2025 probe and archive checks, before
scoring February–December 2025. The 48 source archives are pinned in
[nyiso-sources.json](nyiso-sources.json).

At 10:00 local time issue the whole following day for all 11 zones.
Use the latest two eligible vintages among the previous forecast files
including the target-start file. The ZIP member modification time must
precede cutoff. If no second vintage exists, duplicate the latest.
Release actuals after both service day end and their ZIP member time,
strictly before cutoff. Modification times approximate availability.
Match repeated hours in file order, checking EDT then EST.

Fit a deterministic 100-tree LightGBM to actual minus operator MW on
available 2024 data up to December 1, with December for initial memory.
Features are zone, calendar, latest level, earlier vintage difference,
zonal daily mean and maximum, statewide load and mean zone error over
the latest seven released service days. Use January 2025 as unscored
history. Compare operator, rolling zone bias, frozen correction, monthly
refit using all released records, global mixer and default RMA on the
frozen correction. Use 4,000 memory rows and score issued forecasts in
release order. The model predicts a correction added to the operator.

Primary criterion is lower zone-hour MAE for RMA than both the operator
and the identical frozen correction, with positive paired 95% lower
bounds. Also report the other arms, error at the daily forecast peak,
and differences from the global mixer and monthly refit. Resample 7-day
circular blocks jointly over all zones, 10,000 draws at seed 42.
This is one grid with an operational incumbent. The operator's model
and compute budget are unknown.
