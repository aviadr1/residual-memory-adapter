"""Strong-base control on Olist: does the regional correction still add anything once the monthly
model is given the same six waiting counts? Exploratory; see protocol-strong-base.md.

Run from this directory: `python olist_strong_base.py [--archive PATH] [--out DIR]`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
sys.path[:0] = [str(HERE), str(STUDIES / "common"), str(STUDIES / "delivery-olist")]

import arms  # noqa: E402
import backlog  # noqa: E402
import olist  # noqa: E402
import omhc  # noqa: E402
import replay  # noqa: E402
import run_experiment  # noqa: E402

END = pd.Timestamp("2018-09-01")
FROZEN_END = "2017-08-01"
AUGUST = "2018-08-01"
NEW_ARMS = ("frozen", "arm0_frozen_regional", "arm1_plain", "arm4_regional", "arm5_strong", "arm6_strong_regional")
# new arm -> saved arm in results/omhc-losses.csv.gz it must reproduce
REPRODUCED = {"frozen": "frozen", "arm0_frozen_regional": "omhc_frozen", "arm1_plain": "monthly",
              "arm4_regional": "omhc_monthly"}
PAIRS = [("arm4_regional", "arm1_plain"), ("arm5_strong", "arm1_plain"), ("arm6_strong_regional", "arm5_strong"),
         ("arm4_regional", "arm5_strong"), ("arm6_strong_regional", "arm4_regional"),
         ("arm0_frozen_regional", "arm1_plain"), ("arm0_frozen_regional", "arm5_strong")]
_COLS = ["n", "sse", "sae", "bias"]


def protocol_sha256(path=HERE / "protocol-strong-base.md"):
    if not path.exists():
        raise RuntimeError(f"{path.name} is missing; commit the protocol before running the control")
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def reproduction(losses, saved):
    """Compare the reproduced arms with the saved omhc arms; `matches` is allclose at 1e-9."""
    out = {}
    for new, ref in REPRODUCED.items():
        a = losses[losses.arm == new].set_index(["date", "seed"]).sort_index()[_COLS]
        b = saved[saved.arm == ref].set_index(["date", "seed"]).sort_index()[_COLS]
        if not a.index.equals(b.index):
            out[new] = dict(reference=ref, max_abs_diff=math.inf, matches=False, columns={c: math.inf for c in _COLS})
            continue
        diff = (a - b).abs().max()
        out[new] = dict(reference=ref, max_abs_diff=float(diff.max()), matches=bool(np.allclose(
            a.to_numpy(float), b.to_numpy(float), rtol=1e-9, atol=1e-9)),
            columns={c: float(v) for c, v in diff.items()})
    return out


def summarize(losses):
    """The two windows: original (before August 2018, with intervals) and August 2018 (point metrics)."""
    return {"original": arms.summarize(losses[losses.date < AUGUST], PAIRS),
            "august": arms.summarize(losses[losses.date >= AUGUST], PAIRS, ci=False)}


def label(original):
    lower = original["contrasts"]["arm6_strong_regional_vs_arm5_strong"]["rmse_ci95_pct"][0]
    return "beats_strong_base" if lower > 0 else "does_not_beat_strong_base"


def render_table(results):
    orig, aug, cpu = results["original"], results["august"], results["cpu_seconds_mean"]
    rows = ["| Arm | RMSE | MAE | Bias | RMSE, August | MAE, August | Bias, August | CPU s per unit |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in NEW_ARMS:
        o, a = orig["metrics"][arm], aug["metrics"][arm]
        rows.append(f"| {arm} | {o['rmse']:.3f} | {o['mae']:.3f} | {o['bias']:+.3f} | {a['rmse']:.3f} | "
                    f"{a['mae']:.3f} | {a['bias']:+.3f} | {cpu[arm]:.2f} |")
    rows += ["", "| Candidate vs control | RMSE gain, % | RMSE 95% interval | MAE gain, % | MAE 95% interval | "
                 "Months lower RMSE | August RMSE gain, % |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cand, ctrl in PAIRS:
        key = f"{cand}_vs_{ctrl}"
        o, a = orig["contrasts"][key], aug["contrasts"][key]
        (lo, hi), (mlo, mhi) = o["rmse_ci95_pct"], o["mae_ci95_pct"]
        rows.append(f"| {cand} vs {ctrl} | {o['rmse_gain_pct']:.2f} | [{lo:.2f}, {hi:.2f}] | "
                    f"{o['mae_gain_pct']:.2f} | [{mlo:.2f}, {mhi:.2f}] | "
                    f"{o['months_lower_rmse']} of {o['months']} | {a['rmse_gain_pct']:.2f} |")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / ".cache/rma-forecast/olist.zip")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    protocol_sha256()  # refuses before any work if the protocol is missing
    olist.ensure_archive(args.archive)
    data = olist.prepare(olist.source(args.archive), stop=END)
    regions = omhc.zip_region(data[0])
    kw = dict(regions=regions, n_regions=omhc.N_REGIONS, start=olist.START, stop=END, frozen_end=FROZEN_END)
    frames, timings = [], []
    for seed in replay.SEEDS:
        for arm in NEW_ARMS:
            frame, timing = arms.run_unit(data, seed, arm, **kw)
            frames.append(frame)
            timings.append(timing)
        print(f"seed {seed} done", flush=True)
    losses = pd.concat(frames, ignore_index=True).sort_values(["date", "seed", "arm"]).reset_index(drop=True)

    saved = pd.read_csv(HERE / "results" / "omhc-losses.csv.gz")
    repro = reproduction(losses, saved)
    failed = {k: v["columns"] for k, v in repro.items() if not v["matches"]}
    if failed:
        raise ValueError(f"Reproduction mismatch, nothing written; max differences per arm and column: {failed}")

    summary = summarize(losses)
    original_rows = losses[losses.date < AUGUST]
    result = dict(
        exploratory=True, protocol_sha256=protocol_sha256(), parameters=run_experiment.LOCKED_PARAMS,
        features=list(backlog.COLUMNS), seeds=list(replay.SEEDS),
        reproduction={k: {kk: v[kk] for kk in ("reference", "max_abs_diff", "matches")} for k, v in repro.items()},
        original=summary["original"], august=summary["august"], timings=timings,
        cpu_seconds_mean={arm: float(np.mean([t["cpu_seconds"] for t in timings if t["arm"] == arm]))
                          for arm in NEW_ARMS},
        hypothesis=arms.hypothesis_readout(original_rows), label=label(summary["original"]))
    o, a = summary["original"], summary["august"]
    print(f"original: {o['days']} days, {o['n']} orders (expected 304, 65327)")
    print(f"august: {a['days']} days, {a['n']} orders (expected 31, 6512)")
    print("label:", result["label"])

    args.out.mkdir(parents=True, exist_ok=True)
    losses.to_csv(args.out / "olist-strong-base-losses.csv.gz", index=False, lineterminator="\n")
    (args.out / "olist-strong-base-results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
