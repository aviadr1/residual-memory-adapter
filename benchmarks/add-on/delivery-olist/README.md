# Checkout forecasts with delayed feedback

**Status:** Local protocol, with exploratory controls. [What the status words mean](../README.md#studies).

In a follow-up experiment, [counting orders still in transit](../delivery-pending-orders/README.md)
reduced RMSE by 4.91% over the monthly control below. The original
comparison and its decision criteria are preserved here.

**Which orders can the model learn from today?** Tomorrow's deliveries
will tell you about many short trips. A long trip stays invisible until
the parcel arrives or the tracking window closes. This replay tests how
much that timing matters on [Olist's Brazilian marketplace orders](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

At checkout, predict days until recorded delivery, capped at 30. We
score **65,327 orders over 304 days** from October 2017 through July
2018. Of these, 5,377 reached the cap, including orders with no recorded
delivery. Keeping them avoids deciding eligibility using future status.
A missing receipt need not mean a late parcel. The target measures what
the archive records.

| Prediction at checkout | RMSE, days | MAE, days | Mean prediction minus outcome, days |
| :-- | --: | --: | --: |
| Quoted date | 12.454 | 10.892 | +9.764 |
| Frozen tree | 6.941 | 5.212 | −0.988 |
| Monthly refit | **6.831** | 5.137 | −0.883 |
| Receipt feedback, global mixer | 6.997 | 5.094 | −1.793 |
| Receipt feedback, full RMA | 7.078 | 5.019 | −2.372 |
| Mature cohorts, global mixer | 6.941 | 5.377 | +0.169 |
| Mature cohorts, full RMA | 6.940 | 5.371 | +0.193 |
| Monthly refit + receipt recalibration* | 6.883 | 5.010 | −1.699 |
| Monthly refit + mature recalibration* | 6.876 | 5.231 | −0.383 |
| Monthly refit + receipt RMA* | 6.975 | **4.936** | −2.316 |
| Monthly refit + mature RMA* | 6.842 | 5.217 | −0.281 |
| Monthly survival model, mature only* | 6.838 | 5.470 | +0.416 |
| Monthly survival model, including pending* | 6.854 | 5.586 | +0.996 |

For squared error, start with the monthly refit. Adding receipt-driven
RMA between monthly refits gave the lowest observed MAE. That combination
underestimated delivery time by 2.32 days on average.
A team making delivery promises should measure the cost of being early.
The quoted date is a customer commitment and may intentionally include slack.

**Primary comparison.** Adding the local bank to the global mixer under
receipt feedback increased RMSE by **1.15%** (paired 95% interval
for the reduction −2.64% to +0.27%). The [protocol](protocol.md) required a
positive lower bound. Waiting for complete cohorts reduced full RMA's
bias in magnitude, with an uncertain RMSE benefit of +1.95% [−5.92%, +7.17%].
It changes recency and update order as well as which outcomes are visible.
This comparison cannot isolate the cause of the bias.

## Exploratory controls

The six starred arms were added after viewing the original results.
The monthly adapter and recalibration runs used the same tree as the
bare monthly arm. At each refit, they kept their mixture weights and
rebuilt calibration memory only from already released orders outside the
training set. With receipt feedback, frozen full RMA's RMSE reduction
against monthly refits plus recalibration was −2.83% [−4.34%, −1.25%].
Both stand-alone trees now use the same float32
query inputs as RMA. An exact equality check caught a split-threshold
difference with float64. The correction changed neither the primary
comparison nor the displayed three-decimal baseline RMSEs.

**Can the adapter help between refits?** With receipt feedback, monthly
refits plus full RMA reduced MAE by 3.91% [−0.83%, +10.35%], about 4.8 hours
per order. RMSE increased 2.11% (interval for reduction −4.85% to +0.79%).
Only four of ten months had lower RMSE. Against monthly refits plus
receipt recalibration, the MAE reduction was 1.48% [−0.49%, +3.95%].
Waiting for complete cohorts gave a −0.16% RMSE reduction [−4.97%, +3.60%]
against monthly refits alone. Each interval includes zero.

The [survival model](literature.md) can use the information that an order
has already spent several days in transit without a receipt. Adding recent
orders gave −0.22% RMSE reduction [−1.65%, +0.88%] against mature-only
training. Both use XGBoost 3.4.1, 100 rounds, depth 4, learning rate 0.05,
row and column fractions 0.85 and lognormal scale 1. These settings were
fixed before fitting these controls.

## Replay conditions

* The [source archive](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
  has 99,441 orders. Use purchases from January 2017 through July 2018,
  leaving at least 30 days of follow-up. Fit on the first 18,637 purchases
  through July 2017. August and September provide historical feedback as
  it becomes available. The monthly control refits on purchases strictly
  more than 30 days old at the start of the month.
* Use purchase hour, weekday and month, quoted lead time, destination
  and mean seller ZIP prefixes, their absolute difference, price, freight,
  item count and seller count. ZIP prefix differences are crude geographic
  proxies. Assume the archived basket and addresses were known at purchase.
  No item-level version history is available to verify this.
* Freeze each day's state at midnight. Release receipts strictly before
  that cutoff, with a 30-day timeout. The alternative waits 30 days on
  every order. Both keep the last 1,000 **released** labels and use order
  ranks to age neighbors. Only forecasts issued during scoring update the
  mixture weights. The mixer sees raw expert outputs. Scored predictions
  are clipped to the target range.
* The three seeds share the same days and orders. The paired bootstrap
  resamples consecutive 30-day blocks with wraparound and sums squared
  errors before computing the RMSE ratio. Secondary contrasts are descriptive.
  This is one historical marketplace with roughly ten blocks of information.

## Additional MnM review checks

From [the saved losses](../eight-series/results/diagnostics.json), the frozen tree alone had
1.61% higher RMSE than monthly refitting (95% interval 0.70% to 2.25%).
Frozen receipt-driven RMA had 3.61% higher RMSE (0.87% to 5.94%).
To see whether tracking improved despite the bias, subtract each
method's own mean error within each calendar month. Compute the
remaining spread as the square root of mean squared error minus
squared bias. This uses hindsight and cannot serve as a forecast.

Compared with the monthly tree, adding receipt-driven RMA lowered
spread in 2 of 10 months, waiting for mature labels in 3 of 10, and
the [pending-order correction](../delivery-pending-orders/README.md) in 8 of 10. Neither
original adapter passed the council's exploratory six-month screen.
This does not establish that an early shift alone explains the MAE
result. Run `python ../eight-series/diagnostics.py` for every arm and month.

## Reproduce

Use the [forecast environment](../eight-series/README.md#replay) and run from this directory.
The first command uses [daily aggregate losses](results/olist-losses.csv.gz)
and reproduces [the report](results/olist-results.json) offline. The second
downloads the archive to a local cache, verifies its SHA-256 and refits
the models. To use an existing copy, pass `--archive /path/to/olist.zip`.
The repository stores only aggregate errors and counts.

```sh
python olist_report.py results/olist-losses.csv.gz
python olist.py --jobs 3 --out rerun-olist.csv.gz
python olist_report.py rerun-olist.csv.gz
```
