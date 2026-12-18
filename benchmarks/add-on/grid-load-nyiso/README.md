# Correcting NYISO's day-ahead forecast

**Status:** Local protocol, then a second one for 2026 written after the 2025 scores. [What the status words mean](../README.md#studies).

**A 13-weight correction reduced 2026 mean absolute error by 17.73%**
against the archived operator forecast and by 6.40% against a rolling
bias correction. It used 20.5% of the CPU time of monthly tree refits
at similar accuracy. A frozen tree was cheaper still. These are
incremental costs on top of the same operator forecast.

## Why simplify the adapter?

The [first test](protocol.md) missed its target. In February
through December 2025, the frozen LightGBM correction alone lowered
zone-hour MAE from 57.634 to 48.432 MW. Adding the full residual memory
adapter gave 48.487 MW, a relative improvement of −0.11% (95% interval
−2.88% to +2.43%). The global mixer scored 49.083, seven-day zone bias
47.945 and monthly refits 47.061. Most of the improvement over the
operator was already in the tree. [Results](results/nyiso-results.json) and
[daily losses](results/nyiso-losses.csv.gz) cover 88,176 zone-hours.

That prompted a [separate 2026 test](protocol-2026.md).
Correct the forecast directly with recent errors for the same zone and
local hour. Use means and medians over the last 7, 28 and 91 released
days, both by zone and by zone-hour, plus the change from the previous
forecast vintage. Fit 13 weights once on eligible 2025 dates with 2024
history. Only the summaries change in 2026. This is an experimental
alternative to the package's default mixer.

## January through November 2026

| Forecast | MAE in MW | Mean signed error at forecast peak in MW | CPU seconds | Error reduction from switching to 13 weights, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| NYISO | 60.241 | −32.53 | unknown | 17.73% [14.61, 21.08] |
| + seven-day zone bias | 52.951 | −3.30 | unmeasured | 6.40% [5.05, 7.79] |
| + frozen tree | 50.212 | +8.58 | 1.50 | 1.30% [−0.28, 2.93] |
| + monthly refitted tree | 50.015 | +7.89 | 15.91 | 0.91% [−0.59, 2.47] |
| + 13 weights | **49.561** | −1.41 | 3.27 | reference |

The correction passed the local 1% accuracy and 2× cost screen against
monthly refits. Both tree comparisons allow a small loss in accuracy.
One single-threaded CPU replay includes fit, summary construction for
the linear correction and prediction. Shared data preparation and
operating the grid forecast are excluded. The operator's own compute
budget and ranking against other methods are unknown.

The [daily losses](results/nyiso-2026-losses.csv.gz) and [results](results/nyiso-2026-results.json)
cover 88,176 zone-hours on 334 days. Intervals use 10,000 paired circular
seven-day block draws, keeping all zones together. Peak bias averages
prediction minus actual across zones at the hour of the daily maximum
statewide forecast. Each day gets equal weight for this diagnostic.

## Replay and limitations

Issue tomorrow's hourly forecasts at 10 a.m. local time. Use only
[forecast and actual archives](data-sources.md) available before the
cutoff. ZIP entry timestamps approximate release times and cannot
establish what was visible in real time. Four 2026 dates required an
older forecast. The two repeated fall hours are scored separately and
averaged for subsequent same-hour memory. A missing spring hour contributes
no observation to that slot. Both evaluations cover the same grid.

In an additional sensitivity check after scoring, delaying **every**
actuals release by another day, including the training period, moved
MAE to 49.611 MW. The gain over the operator was 17.64% [14.60, 20.93].
The [delayed results](results/nyiso-late-results.json) and [losses](results/nyiso-late-losses.csv.gz)
use the same forecast vintages and test dates.

Run from this directory after installing the repository with dev extras.
Downloads are checked against the [2024–25](nyiso-sources.json) and
[2026](nyiso-2026-sources.json) manifests.

```sh
python nyiso.py ~/.cache/rma-forecast/nyiso --out results/nyiso-losses.csv.gz > results/nyiso-results.json
python nyiso_transfer.py ~/.cache/rma-forecast/nyiso --out results/nyiso-2026-losses.csv.gz > results/nyiso-2026-results.json
python nyiso_transfer.py ~/.cache/rma-forecast/nyiso --delay-days 1 --out results/nyiso-late-losses.csv.gz > results/nyiso-late-results.json
```
