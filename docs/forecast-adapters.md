# Correct an existing forecast

These opt-in adapters accept point predictions from a model you train,
a frozen network or a forecasting API. They leave training and deployment
of that model alone. Keep the original predictions so that you can learn
from their errors and fall back to them. The existing ResidualMemoryAdapter
and its defaults are unchanged.

## Checkout ETAs with incomplete orders

Use **PendingOrderAdapter** when the target is days until receipt, capped
at 30 days. A fast receipt arrives before a slow one. Open orders tell us
how many deliveries we would normally expect by now, even before we
know their final durations. The adapter uses that information to estimate
how much delivery speeds have changed.

```python
import numpy as np
from residual_memory_adapter import PendingOrderAdapter

# Train on all orders purchased more than 30 days before this refit.
# Keep undelivered orders. Their label is 30 and their receipt is NaT.
tree.fit(mature_x, mature_days)
eta = PendingOrderAdapter(
    tree.predict(mature_x), mature_days, mature_receipts, n_regions=10,
)

# Each midnight, include every order at risk during the previous day,
# even if it was delivered during that day. Open receipts may be NaT.
eta.update_day(
    np.datetime64("2026-03-01"), purchased, receipts,
    tree.predict(recent_x), regions=recent_regions,
)

# A new checkout only needs a base prediction and its known region.
raw = tree.predict(checkout_x)
adjusted_days = eta.predict(raw, regions=checkout_regions)
```

Use aligned one-dimensional arrays and integer region IDs starting at
zero. Use a consistent local clock without timezone offsets. Receipt
times at or after the midnight cutoff are treated as pending. The
adapter ignores exposure past day 30. Pass every midnight in order,
using empty arrays for an empty day. Supplying all purchases in the
preceding 31 days covers the daily risk set. For a global adjustment
omit regions and use the default region count.

At a refit, rebuild the adapter with predictions from the new model.
The [Olist driver](../benchmarks/add-on/delivery-pending-orders/omhc.py)
replays the previous 30 midnight updates before processing the current
one. That reconstruction uses historical exposure under the new model
and never changes old forecasts. At each update you can cache predictions
for outstanding orders until the next refit. Missing receipts, incomplete
order snapshots or changed reporting practices can mimic slowdowns.
The measured results are [exploratory](../benchmarks/add-on/delivery-pending-orders/README.md).

## Sequential forecasts with completed blocks

Use **ForecastAdapter** when all labels for one forecast block arrive
before the next block is issued. Keep a separate instance for each
series. For a daily 24-hour demand forecast, a weekly cycle has seven
blocks. Call update exactly once per block, even if some observations are
missing. A missing pair contributes no fitting error. Model the release
clock explicitly if labels overlap or arrive late.

```python
from residual_memory_adapter import ForecastAdapter, ForecastBlend

operator = ForecastAdapter(horizon=24, period=7)
blend = ForecastBlend()
for primary, published, actual in daily_blocks:
    corrected = operator.predict(published)
    issued = blend.predict(primary, corrected)
    # Issue this vector before reading actuals. Save both input vectors.
    blend.update(primary, corrected, actual)
    operator.update(published, actual)
```

With only one source, use the corrected vector directly after validating
its benefit. The primary can already use the published forecast as an
input. The blend estimates one weight from previous paired forecast
errors. It starts at zero, stays in [0, 1] and defaults to a 56-block
half-life. Missing secondary forecasts fall back to the primary.

ForecastAdapter fits a pooled ridge regression to past residuals using
the current forecast shape, differences at lags one and one cycle,
lagged errors and per-lead error averages with 2, 7 and 28 block
half-lives. It optionally adds two disagreement features if you pass
a second forecast as `reference=` to both predict and update.
The raw correction is limited to twice the historical RMS error.
A scalar weight minimizes discounted squared error along the raw
correction direction, using only earlier out-of-sample corrections.
This shrinks unreliable changes toward zero. It cannot guarantee lower
error. See the [Chronos-3 replay](../benchmarks/add-on/grid-load-chronos/README.md)
for results including cases where the original forecast did better.
