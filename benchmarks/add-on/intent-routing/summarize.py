"""Offline verification and paired intent-level bootstrap for saved scores."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRIMARY = [
    "base",
    "mixed",
    "names",
    "logistic",
    "nearest",
    "kernel",
    "base_rma",
    "mixed_rma",
    "base_residual",
    "mixed_residual",
]
SECONDARY = ["calibrated", "local", "kernel_rma"]


def read(model, directory=HERE / "results"):
    first = pd.read_csv(directory / f"{model}-losses.csv.gz")
    follow = pd.read_csv(directory / f"{model}-check.csv.gz")
    timing = pd.read_csv(directory / f"{model}-timing.csv")
    extra = pd.read_csv(directory / f"{model}-check-timing.csv")
    return pd.concat([first, follow]), pd.concat([timing, extra])


def summarize(model, scores, costs):
    arms = PRIMARY + SECONDARY
    seeds = list(range(42, 47))
    expected = pd.MultiIndex.from_product([[model], seeds, arms, range(77)])
    indexed = scores.set_index(["model", "seed", "arm", "intent"])
    if not indexed.index.is_unique or len(indexed) != len(expected):
        raise ValueError("Missing or repeated scores")
    indexed = indexed.reindex(expected)
    if (
        not indexed.n.eq(40).all()
        or not indexed.hits.between(0, 40).all()
        or not np.isfinite(indexed.nll).all()
        or (indexed.nll < 0).any()
    ):
        raise ValueError("Invalid counts or losses")
    by_seed = scores.pivot_table(index=["seed", "intent"], columns="arm", values="hits")
    if not by_seed.kernel.equals(by_seed.calibrated):
        raise ValueError("Calibration altered top-1 predictions")
    correct = (by_seed / 40).groupby(level="intent").mean() * 100
    logloss = (scores.groupby(["intent", "arm"]).nll.mean() / 40).unstack()
    timing = costs.set_index(["model", "seed", "arm"])
    expected_costs = pd.MultiIndex.from_product([[model], seeds, arms])
    if (
        not timing.index.is_unique
        or len(timing) != len(expected_costs)
        or not (timing.reindex(expected_costs)[["setup", "inference"]] >= 0).all().all()
    ):
        raise ValueError("Invalid costs")
    costs_mean = costs.groupby("arm")[["setup", "inference"]].mean()
    stats = {
        "accuracy_pct": correct.mean(),
        "nll": logloss.mean(),
        "setup_seconds": costs_mean.setup,
        "inference_seconds": costs_mean.inference,
    }
    draws = np.random.default_rng(42).integers(0, 77, size=(10_000, 77))
    contrasts = {}
    for arm, control in [
        ("base_rma", "base"),
        ("mixed_rma", "mixed"),
        ("base_residual", "base"),
        ("mixed_residual", "mixed"),
        ("base_rma", "kernel"),
        ("base_residual", "kernel"),
        ("kernel_rma", "calibrated"),
        ("local", "calibrated"),
        ("local", "kernel_rma"),
    ]:
        result = {}
        for metric, diff in [
            ("gain_pp", correct[arm] - correct[control]),
            ("nll_reduction", logloss[control] - logloss[arm]),
        ]:
            result[metric] = float(diff.mean())
            boot = diff.to_numpy()[draws].mean(axis=1)
            result[metric + "_ci95"] = np.quantile(boot, [0.025, 0.975]).tolist()
        contrasts[arm + "_vs_" + control] = result
    return {
        "encoding_seconds": float(costs.encoding.dropna().iloc[0]),
        "metrics": pd.DataFrame(stats).to_dict("index"),
        "comparisons": contrasts,
    }


if __name__ == "__main__":
    results = {}
    for key in ("qwen", "bge"):
        results[key] = summarize(key, *read(key))
        print(key, pd.DataFrame(results[key]["metrics"]).T.round(4).to_string())
        for label, values in results[key]["comparisons"].items():
            print(
                label, round(values["gain_pp"], 3), np.round(values["gain_pp_ci95"], 3)
            )
    (HERE / "results/results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
