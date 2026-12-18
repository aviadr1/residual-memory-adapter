# What unfinished orders tell us

At midnight, an order placed eight days ago with no receipt tells us the
recorded delivery time is at least eight days. A learner that updates only
on receipts misses that information. The [Olist replay](olist.md) also
changes the age and order of updates when it waits for mature cohorts.
The difference in forecast bias alone cannot identify which mechanism matters.

## Relevant evidence

* [Schlisselberg et al., Delay as Payoff in MAB](https://arxiv.org/abs/2408.15158)
  study a setting where the delay itself is the payoff. A pending action
  carries information about its eventual cost. Their regret bounds concern
  stochastic arm selection. Here we forecast every order and cannot choose
  which route or seller fulfills it.
* [Chapelle, Modeling Delayed Feedback in Display Advertising, Eq. 5](https://wnzhang.net/share/rtb-papers/delayed-feedback.pdf)
  models eventual conversion probability and the delay conditional on
  conversion. That separates a pending purchase from a true negative.
  Our target is the duration itself, with a 30-day cap.
* [Tian, Zhao and Wei, Predicting the restricted mean event time](https://doi.org/10.1093/biostatistics/kxt050)
  connect baseline covariates to the expected time up to a fixed horizon.
  For squared error the checkout target is the area under the conditional
  survival curve from day 0 through day 30.
* [Barnwal, Cho and Hocking, Survival regression with accelerated failure time model in XGBoost, Table 1](https://arxiv.org/pdf/2006.04920)
  give a tree-based likelihood for exact and censored observations. Their
  right-censoring experiments in §3.2 evaluate ranking. Olist needs calibrated
  predictions in days, so we score the restricted mean directly.
* [Davis et al., Comparison of Prediction Model Performance Updating Protocols](https://pubmed.ncbi.nlm.nih.gov/32308897/)
  compared keeping a model fixed, annual refits and a policy that often
  chose intermittent recalibration. Their clinical calibration results
  motivate separate controls for each policy. They give no estimate of the
  benefit of recalibration for delivery times.

## A test using the same checkout features

In [olist.py](olist.py), compare two monthly accelerated failure time
(AFT) fits. One includes only purchases older than 30 days. The other adds
recent purchases, including those still awaiting a receipt. At each refit,
use an exact interval `[t, t]` for receipts recorded strictly before the
cutoff and before day 30. Otherwise use `[min(age, 30), +∞)`. The 30-day
timeout fixes the capped outcome but does not establish a delivery on day 30.

For lognormal event time with raw log-time margin `m`, scale `σ`, and
standard normal CDF `Φ`, set `z = (log(30) − m) / σ`. Splitting the
expectation at 30 gives the prediction in days

```text
E[min(T, 30) | x] = exp(m + σ²/2) Φ(z − σ) + 30 Φ(−z).
```

The usual `exp(m)` is the uncapped median. Lock the scale and tree settings
across both fits. Compare paired daily squared errors and signed bias on
the same orders. If adding recent orders helps, it supports using recent
partial history under this model. It cannot isolate the contribution of
pending orders from that of recent completed orders. A fixed lognormal
scale, changing delivery conditions and permanently missing receipts can
all distort the fitted tail. Treat this as an exploratory comparison added
after the [original protocol](olist-protocol.md).
