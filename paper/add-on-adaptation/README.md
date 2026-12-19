# Add-on adaptation: working draft

**Status:** working draft, not ready for submission. The draft's own [limits section](draft.md#7-limits) lists where it stands against the ten gates in [`docs/standards-and-gaps.md`](../../docs/standards-and-gaps.md).

Read [`draft.md`](draft.md). It reports the thirteen studies under [`benchmarks/add-on/`](../../benchmarks/add-on/README.md).
The [practical guide](../../docs/when-to-use-rma.md) explains what to try first for each task and which comparisons could change the recommendation.

| File | What it is |
| :--- | :--- |
| [`draft.md`](draft.md) | The paper. Written by `build.py`. Do not edit it. |
| [`draft.src.md`](draft.src.md) | The text, with a `{{name}}` wherever a number goes. Edit this one. |
| [`claims.py`](claims.py) | Each name, with the results file and the key its number is read from. |
| [`build.py`](build.py) | Fills the names in and writes `draft.md`, with a table of sources at the end. |
| [`check.py`](check.py) | Fails if `draft.md` is not the current build, if the text holds a decimal number typed by hand, or if a result the text calls a gain, a loss or inconclusive is not one in the results file. CI runs it. |

```sh
python paper/add-on-adaptation/build.py
python paper/add-on-adaptation/check.py
```

When a study's results change, run `build.py` again. If `check.py` then fails on a direction test, the text makes a statement the new results no longer support, and the text has to change.

## Follow-up sources

[Section 5](draft.md#5-follow-up-tests) also uses two earlier summary files.
We checked each against the saved losses in its source checkout and copied
the JSON unchanged. These are local research commits. The links below point
to the included files so readers need no access to those branches.

| Snapshot | Source commit | Verification |
| --- | --- | --- |
| [Second Chronos-3 panel](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `fe3d4cf2f3520b18525b727d9dbc207d81fd29e4` | Five offline checks in `grid-load-chronos-replication/check.py`, including recomputation from daily losses. |
| [CLINC150 gate](../../benchmarks/add-on/intent-routing/results/packaged-results.json) | `a1bdf194c32fdcea4d0a9d828528eed994e87ea3` | `intent-routing/check.py` recomputed the summary from saved class totals and tested agreement between the default implementation and the original rule. |

CI checks the quoted values and conclusions against these summaries.
The follow-up runners, granular losses and experimental adapter implementation
remain outside this PR. Neither check reran model inference.
