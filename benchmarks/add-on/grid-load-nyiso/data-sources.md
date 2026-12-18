# Can we improve a grid operator's forecast?

At 10 a.m. New York time, can a residual correction improve the next
day's hourly electricity forecasts across the New York grid? NYISO
publishes both its [load forecasts](https://mis.nyiso.com/public/P-7list.htm)
and [integrated actual load](https://mis.nyiso.com/public/P-58Clist.htm).
The [operator's guide, §5.6](https://www.nyiso.com/documents/20142/3625950/mpug.pdf)
describes the morning forecast schedule. This gives us a real incumbent,
multiple forecast vintages for the same hour and measurable operational
delay. The base forecast itself may change over time.

## Checked sample

Run `python benchmarks/add-on/grid-load-nyiso/probe_nyiso.py` with Python 3.10+
from the repository root. It downloads two public ZIPs in memory, about
220 KB combined. The January 2025 [forecast archive](https://mis.nyiso.com/public/csv/isolf/20250101isolf_csv.zip)
contains one CSV per target start date with a timestamp, 11 zone columns
and a statewide total. The [actuals archive](https://mis.nyiso.com/public/csv/palIntegrated/20250101palIntegrated_csv.zip)
has timestamp, time zone, zone name, PTID and integrated load.

The probe matched **8,184 zone-hours** (31 × 24 × 11) using only the first
target day in each forecast file. Raw operator MAE was **78.70 MW** per
zone-hour. No model was fitted. All forecast member timestamps preceded
10 a.m. on the previous day. The actuals for January 10–14 carried ZIP
member timestamps on January 16. Treating final values as visible the
following morning would risk leaking future revisions. ZIP modification
times are proxies for availability and cannot establish first publication.

| ZIP | SHA-256 measured by the probe |
| --- | --- |
| Forecast | `74ad9d01497f2c97f54e784a58b794eb261baca15288ac62da67d5082702b54b` |
| Actuals | `f77f56ccb24a2395ddf9bc967b5ab372380a1791448ba228d95cfe1a0a43e28e` |

## Replay design

See the [2025 results and 2026 follow-up](README.md).

1. Reserve 2024 for fitting, January 2025 for verification and February
   through December 2025 for one chronological evaluation. Freeze a
   manifest and protocol before scoring. At each cutoff, use only the
   forecast file for tomorrow if its timestamp precedes the cutoff.
   Otherwise use the most recent eligible older forecast and log any gaps.
2. Release final outcomes after both the target day and the actuals file's
   recorded modification time have passed. Use the same released outcomes
   in every arm. Retain separate event and release times. Check daylight
   saving transitions explicitly, including repeated fall hours. The
   January probe covers only standard time. In the March and November
   2025 archives, both feeds skip March 9 at 02:00 and include November 2
   at 01:00 twice. Match the occurrence number within each timestamp and
   zone in file order. Verify the repeated actuals are EDT then EST.
3. Fit a frozen tree to the operator's error using zone, calendar, the
   available zonal forecast profile, vintage changes and previously
   released errors. Add its predicted correction to the original forecast.
   Compare full RMA on that residual target with matching global
   recalibration, the uncorrected operator forecast, a rolling per-zone
   bias correction and a monthly refit. Save predictions before updating.
4. Measure MAE in MW over the same zone-hours and report signed bias at
   peak hours. Resample paired contiguous weeks with every zone together.
   This is one grid. The statewide total overlaps the zone measurements.

The [TabReD experiments](../order-duration-tabred/README.md) use public, checksum-verified
individual downloads. Their 24-hour feedback delay is simulated.
