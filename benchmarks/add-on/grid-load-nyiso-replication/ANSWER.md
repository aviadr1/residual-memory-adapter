# Answer: multi-year NYISO replication

## Claims and status

Primary verdict, delay 0, on the pooled 2022–2024 scope:

- 13-weight CPU win NOT proved.
- Frozen tree plus 13 weights CPU win passed the preregistered test on 2022-2024.
- Add-on win on top of monthly trees NOT proved.

The first statement is claim 1 for `linear_13`, the primary candidate. The second is claim 1 for its secondary candidate `frozen_tree_plus_13`, which is not adjusted for testing two. The third is claim 2 for `monthly_tree_plus_13`.

## Evidence

Pooled 2022–2024 MAE in MW, one row per arm: `operator` 54.997; `bias_7d` 44.799; `frozen_tree` 42.689; `monthly_tree` 42.072; `linear_13` 42.031; `monthly_tree_plus_13` 41.713; `monthly_tree_with_13_features` 41.610; `frozen_tree_plus_13` 41.973.

Pooled gains, with 95% intervals in per cent: `linear_13` against `monthly_tree` 0.10 [-0.67, 0.87]; `linear_13` against `frozen_tree` 1.54 [0.63, 2.46]; `frozen_tree_plus_13` against `monthly_tree` 0.24 [-0.27, 0.74]; `monthly_tree_plus_13` against `monthly_tree` 0.85 [0.42, 1.29]; `monthly_tree_plus_13` against `monthly_tree_with_13_features` -0.25 [-0.80, 0.28].

CPU ratios against `monthly_tree` (limit 0.5): `linear_13` 0.275; `frozen_tree_plus_13` 0.290.

Per-year signs, in per cent:

| Contrast | 2022 | 2023 | 2024 |
| --- | ---: | ---: | ---: |
| `linear_13` against `monthly_tree` | 0.175 | 0.174 | -0.054 |
| `linear_13` against `frozen_tree` | 2.582 | 1.385 | 0.658 |
| `frozen_tree_plus_13` against `monthly_tree` | 0.021 | -0.452 | 1.119 |
| `frozen_tree_plus_13` against `frozen_tree` | 2.431 | 0.766 | 1.823 |
| `monthly_tree_plus_13` against `monthly_tree` | 1.210 | -0.027 | 1.366 |

Claim 2 fails on the across-year rule: its 2023 gain is -0.027%. At delay 1 the claim-2 statement is the passed one, with a 2023 gain of 0.005%, but the primary verdict stays as above.

Feature control: the monthly tree with the 13 memory columns gained 1.10% [0.62, 1.59] over the monthly tree. The add-on did not separate from that control: -0.25% [-0.80, 0.28].

## How to run it again

From this directory, after installing the repository with dev extras:

```sh
python run.py --cache ~/.cache/rma-forecast/nyiso-multiyear
python check.py
```

The first command rewrites the two result files. The second recomputes the summaries and verdicts from them and checks the write-ups.

## What is still not shown

- This is evidence on one grid over three years. It is not a proof.
- Claim 1 for `linear_13` is not shown: the pooled lower bound against `monthly_tree` is below the -0.5% margin.
- Claim 2 is not shown at delay 0, because the 2023 gain is not above zero.
- Whether the add-on form adds anything beyond the 13 memory features is not shown; the interval includes zero.
- ZIP entry times stand in for availability. 2025 and 2026 were seen before. CPU was timed once per delay on one machine.
- The independent audit agrees with the main lane within the preregistered tolerances; see [AUDIT.md](AUDIT.md) for the measured differences.
