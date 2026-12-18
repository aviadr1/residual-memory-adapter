"""Later months, with and without a contemporaneous reference forecast."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from chronos_inputs import REGIONS, START, grid
from chronos_replay import ARMS, replay, summarize
from residual_memory_adapter import ForecastAdapter, ForecastBlend

DATE = "2026-07-01"
PAIRED = ["base", "operator_corrected", "blend", "single", "adapted"]
SINGLE = ("chronos", "operator", "covariate")


def paired(base, other, actual):
    model = ForecastAdapter(24)
    mixer = ForecastBlend()
    for p, ref, y in zip(base, other, actual, strict=True):
        blend = mixer.predict(p, ref)
        start = perf_counter()
        pred = model.predict(p, reference=ref)
        model.update(p, y, reference=ref)
        seconds = perf_counter() - start
        mixer.update(p, ref, y)
        yield blend, pred, seconds


def run(cache):
    dates, y, op = grid(cache, extend=True)
    y, op = y[dates >= START], op[dates >= START]
    dates = dates[dates >= START]
    test = np.flatnonzero(dates >= np.datetime64(DATE))
    times = dict.fromkeys([*SINGLE, "paired"], 0.)
    forecasts = {"operator": op}
    for name, source in [("chronos", "base"), ("covariate", "covariate")]:
        with np.load(cache / f"grid-{source}-extended.npz") as f:
            np.testing.assert_array_equal(dates, f["dates"])
            forecasts[name] = f["base"].astype(float)
            if not np.isfinite(forecasts[name]).all() or forecasts[name].shape != op.shape:
                raise ValueError("Incomplete model output")
            times[name + "_inference"] = float(f["seconds"])
    records = []
    for j, region in enumerate(REGIONS):
        actual = y[:, j]
        outputs = {}
        for name, base in forecasts.items():
            preds, elapsed = zip(*replay(base[:, j], actual))
            times[name] += sum(elapsed)
            outputs[name] = np.stack(preds)
        ref = outputs["operator"][:, -1]
        base = forecasts["covariate"][:, j]
        blend, corrected, elapsed = zip(*paired(base, ref, actual))
        times["paired"] += sum(elapsed)
        outputs["paired"] = np.stack([base, ref, blend, outputs["covariate"][:, -1], corrected], axis=1)
        for name, predictions in outputs.items():
            for i in test:
                mask = np.isfinite(actual[i]) & np.isfinite(predictions[i]).all(axis=0)
                for arm, pred in zip(PAIRED if name == "paired" else ARMS, predictions[i], strict=True):
                    err = pred[mask] - actual[i, mask]
                    records.append(dict(model=name, region=region, date=str(dates[i]), arm=arm,
                                        n=len(err), sse=err @ err, sae=abs(err).sum()))
    return pd.DataFrame(records), times


def report(frame):
    scores = {}
    for models, arms in [(SINGLE, ARMS), (("paired",), PAIRED)]:
        scores.update(summarize(frame[frame.model.isin(models)], models=models, arms=arms,
                                start=DATE, length=153))
    # Post-hoc comparison of the simple control with its two inputs.
    scores["blend_analysis"] = summarize(
        frame[frame.model == "paired"], models=("paired",),
        arms=["base", "operator_corrected", "single", "adapted", "blend"],
        start=DATE, length=153)["paired"]
    del scores["blend_analysis"]["passed"]
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        losses, timings = run(args.cache)
        scores = report(losses)
    args.out.mkdir(exist_ok=True, parents=True)
    losses.to_csv(args.out / "chronos-transfer-losses.csv.gz", index=False)
    output = json.dumps(dict(seconds=timings, scores=scores), indent=2, allow_nan=False)
    (args.out / "chronos-transfer-results.json").write_text(output + "\n")
    print(timings)
    for key, result in scores.items():
        print(key, {k: v for k, v in result.items() if k != "regions"})
