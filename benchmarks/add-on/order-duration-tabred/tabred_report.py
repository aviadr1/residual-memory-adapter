"""Combine daily squared errors from all saved seeds without pooling distinct tasks."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from tabred_fit import BUDGETS, DIGESTS, SEEDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from replay import paired_interval  # noqa: E402

REFERENCES = {"cooking-time": 0.480640774625488, "delivery-eta": 0.5460767157877016}
TEST_ROWS = {"cooking-time": 41648, "delivery-eta": 36927}
ARMS = ("bare", "static_global", "static_full", "delayed_global", "delayed_full")


def summarize(runs):
    by_fit = {(r["dataset"], r["size"], r["seed"]): r for r in runs}
    expected = {(n, b, s) for n in DIGESTS for b in BUDGETS for s in SEEDS}
    if set(by_fit) != expected or len(runs) != len(expected):
        raise ValueError("Need one record per task, budget and seed")
    results = {}
    for name in DIGESTS:
        dates = sorted(by_fit[name, "compact", 0]["days"])
        counts = [by_fit[name, "compact", 0]["days"][day]["n"] for day in dates]
        if len(dates) != 7 or sum(counts) != TEST_ROWS[name]:
            raise ValueError(f"Unexpected evaluation rows for {name}")
        task = {"reference": REFERENCES[name], "rows": sum(counts)}
        for size in BUDGETS:
            group = [by_fit[name, size, seed] for seed in SEEDS]
            for run in group:
                if sorted(run["days"]) != dates or [run["days"][d]["n"] for d in dates] != counts:
                    raise ValueError(f"Mismatch in paired days for {name}")
            daily = {arm: np.array([[run["days"][d]["sse"][arm] for d in dates]
                                    for run in group]).mean(axis=0) for arm in ARMS}
            rmse = {k: float(np.sqrt(v.sum() / sum(counts))) for k, v in daily.items()}
            comparisons = {}
            for lane in ("static", "delayed"):
                candidate = lane + "_full"
                for control in ("bare", lane + "_global"):
                    comparisons[f"{candidate}_vs_{control}"] = dict(
                        gain_pct=100 * (1 - rmse[candidate] / rmse[control]),
                        ci95_pct=paired_interval(daily[control], daily[candidate], block=1))
            timing = {}
            for unit in ("seconds", "cpu_seconds"):
                costs = [r["costs"] for r in group]
                fit = np.array([c["fit"][unit] for c in costs])
                measures = {"tree_fit": float(fit.mean())}
                for key in ARMS:
                    setup = np.array([0 if key == "bare" else c[key]["setup"][unit] for c in costs])
                    replay = np.array([c[key][unit] if key == "bare" else c[key]["replay"][unit]
                                       for c in costs])
                    measures[key] = dict(fit_and_setup=float((fit + setup).mean()),
                                         replay=float(replay.mean()), total=float((fit + setup + replay).mean()))
                timing[unit] = measures
            task[size] = dict(rmse=rmse, contrasts=comparisons, times=timing,
                              mean_tree_bytes=float(np.mean([r["costs"]["fit"]["model_bytes"]
                                                            for r in group])))
        task["compact_screen"] = {}
        for key in ("bare", "static_global", "static_full"):
            small = task["compact"]["times"]["seconds"][key]
            large = task["larger"]["times"]["seconds"]["bare"]
            task["compact_screen"][key] = dict(
                gap_to_reference_pct=100 * (task["compact"]["rmse"][key] / REFERENCES[name] - 1),
                fit_speedup=large["fit_and_setup"] / small["fit_and_setup"],
                total_speedup=large["total"] / small["total"])
        results[name] = task
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    runs = [json.loads((args.cache / n / f"score-{b}-{s}.json").read_text())
            for n in DIGESTS for b in BUDGETS for s in SEEDS]
    results = summarize(runs)
    args.out.mkdir(exist_ok=True, parents=True)
    for label, data in (("runs", runs), ("results", results)):
        (args.out / f"tabred-{label}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
