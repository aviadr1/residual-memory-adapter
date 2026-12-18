# Transfer check for a small operator correction

After seeing the February–December 2025 scores, use January–November
2026 as a separate evaluation on the same operator. All 22 new archives
were downloaded and checked for timestamps before scoring. Keep the
[original forecast clock and scoring](nyiso-protocol.md).

Apply a linear combination of recent residual summaries to the
operator forecast directly. Use zone and zone-hour means and medians
over the latest 7, 28 and 91 available days, plus the latest revision
of the operator forecast. Fit a single vector of 13 weights on 2025
dates released before the first test cutoff, with a smooth absolute
loss (1 MW smoothing). Freeze weights throughout 2026.

Compare against uncorrected NYISO, seven-day zone bias, a frozen
100-tree correction and the same correction refitted monthly on
all released data. Include building the summaries in the small
adapter's runtime. Exclude shared loading and feature preparation
from all timings. Measure single-threaded CPU time for all arms.
Require a paired 95% lower bound above zero against the operator.
For a low-cost alternative also require an MAE within 1% of monthly
refits and at least 2x lower CPU time. Report the interval relative
to monthly refits separately. This is an operational comparison,
not a statement about global state of the art.
