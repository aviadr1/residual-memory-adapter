# Add-on adaptation: working draft

**Status:** working draft, not ready for submission. The draft's own [limits section](draft.md#7-limits) lists where it stands against the ten gates in [`docs/standards-and-gaps.md`](../../docs/standards-and-gaps.md).

Read [`draft.md`](draft.md). It reports the ten studies under [`benchmarks/add-on/`](../../benchmarks/add-on/README.md).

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
