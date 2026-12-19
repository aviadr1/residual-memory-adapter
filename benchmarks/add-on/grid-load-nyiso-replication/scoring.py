"""Scoring and verdict rules of the NYISO multi-year replication: pure functions on loss frames."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from replay import paired_interval

ARMS = ("operator", "bias_7d", "frozen_tree", "monthly_tree", "linear_13",
        "monthly_tree_plus_13", "monthly_tree_with_13_features", "frozen_tree_plus_13")
PRIMARY_YEARS = (2022, 2023, 2024)
EXTENDED_YEARS = (2025, 2026)
CONTRASTS = (
    ("linear_13", "operator"), ("linear_13", "bias_7d"), ("linear_13", "frozen_tree"),
    ("linear_13", "monthly_tree"), ("frozen_tree_plus_13", "frozen_tree"),
    ("frozen_tree_plus_13", "monthly_tree"), ("frozen_tree_plus_13", "linear_13"),
    ("monthly_tree_plus_13", "monthly_tree"),
    ("monthly_tree_plus_13", "monthly_tree_with_13_features"),
    ("monthly_tree_with_13_features", "monthly_tree"), ("monthly_tree", "frozen_tree"),
    ("monthly_tree_plus_13", "linear_13"),
)
CPU_ARMS = ("frozen_tree", "monthly_tree", "linear_13", "monthly_tree_plus_13",
            "monthly_tree_with_13_features", "frozen_tree_plus_13")
POOLED = "pooled_2022_2024"


def expected_days(year):
    return {2024: 366, 2026: 334}.get(year, 365)


def _component(cpu, year, name):
    try:
        return float(cpu[str(year)][name])
    except KeyError:
        raise ValueError(f"missing CPU component {name!r} for {year}") from None


def arm_cpu(cpu_components, year):
    def c(y, n):
        return _component(cpu_components, y, n)

    return {
        "frozen_tree": c(year, "frozen_tree"),
        "monthly_tree": c(year, "monthly_tree"),
        "linear_13": c(year, "linear_13"),
        "monthly_tree_with_13_features": c(year, "monthly_tree_with_13_features"),
        "monthly_tree_plus_13": c(year, "monthly_tree") + c(year - 1, "monthly_tree")
        + c(year, "addon_on_monthly_tree"),
        "frozen_tree_plus_13": c(year, "frozen_tree") + c(year - 1, "frozen_tree")
        + c(year, "addon_on_frozen_tree"),
    }


def pooled_cpu(cpu_components, years=PRIMARY_YEARS):
    years = tuple(years)
    if not years or any(b - a != 1 for a, b in itertools.pairwise(years)):
        raise ValueError(f"years must be consecutive: {years}")
    def total(n):
        return sum(_component(cpu_components, y, n) for y in years)

    first = years[0] - 1
    return {
        "frozen_tree": total("frozen_tree"),
        "monthly_tree": total("monthly_tree"),
        "linear_13": total("linear_13"),
        "monthly_tree_with_13_features": total("monthly_tree_with_13_features"),
        "monthly_tree_plus_13": _component(cpu_components, first, "monthly_tree")
        + total("monthly_tree") + total("addon_on_monthly_tree"),
        "frozen_tree_plus_13": _component(cpu_components, first, "frozen_tree")
        + total("frozen_tree") + total("addon_on_frozen_tree"),
    }


def summarize_scope(frame, cpu_seconds=None):
    if len(frame) == 0:
        raise ValueError("empty losses frame")
    numeric_columns = ["n", "sae", "peak_bias"]
    if "delay_days" in frame:
        numeric_columns.append("delay_days")
    for col in numeric_columns:
        if not np.isfinite(frame[col].to_numpy(dtype=float)).all():
            raise ValueError(f"non-finite value in {col}")
    if frame.duplicated(["date", "arm"]).any():
        raise ValueError("duplicate date for an arm")
    sae = frame.pivot(index="date", columns="arm", values="sae").sort_index()
    n = frame.pivot(index="date", columns="arm", values="n").sort_index()
    peak = frame.pivot(index="date", columns="arm", values="peak_bias").sort_index()
    if any(a not in sae.columns for a in ARMS) or sae[list(ARMS)].isna().any().any():
        raise ValueError("an arm is missing on a date")
    dates = pd.to_datetime(pd.Series(sae.index))
    if not (dates.diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("dates have a gap")
    n = n[list(ARMS)]
    if (n.nunique(axis=1) > 1).any():
        raise ValueError("n differs between arms on a date")
    sae = sae[list(ARMS)]
    mae = {a: float(sae[a].sum() / n[a].sum()) for a in ARMS}
    contrasts = {}
    for cand, ctrl in CONTRASTS:
        lo, hi = paired_interval(sae[ctrl].to_numpy(), sae[cand].to_numpy(),
                                 block=7, squared=False)
        contrasts.setdefault(cand, {})[ctrl] = {
            "gain_pct": float(100 * (1 - mae[cand] / mae[ctrl])),
            "ci95_pct": [float(lo), float(hi)],
        }
    out = {"days": len(sae), "zone_hours": int(n["operator"].sum()), "mae_mw": mae,
           "peak_bias_mw": {a: float(peak[a].mean()) for a in ARMS}, "contrasts": contrasts}
    if cpu_seconds is not None:
        out["cpu_seconds"] = cpu_seconds
    return out


def summarize(losses, cpu_components):
    if losses["delay_days"].nunique() > 1:
        raise ValueError("more than one delay_days value")
    year_of = losses["date"].str[:4]
    years = {}
    for y in PRIMARY_YEARS + EXTENDED_YEARS:
        scope = summarize_scope(losses[year_of == str(y)], arm_cpu(cpu_components, y))
        if scope["days"] != expected_days(y) or scope["zone_hours"] != 264 * scope["days"]:
            raise ValueError(f"{y}: wrong day count or zone-hours")
        years[str(y)] = scope
    pooled = summarize_scope(losses[year_of.isin([str(y) for y in PRIMARY_YEARS])],
                             pooled_cpu(cpu_components))
    return {"cpu_components": cpu_components, "years": years, POOLED: pooled}


def verdicts(run):
    pool = run[POOLED]
    con, cpu = pool["contrasts"], pool["cpu_seconds"]

    def lo(c, k):
        return float(con[c][k]["ci95_pct"][0])

    def hi(c, k):
        return float(con[c][k]["ci95_pct"][1])

    def g(y, c, k):
        return float(run["years"][y]["contrasts"][c][k]["gain_pct"])

    yrs = ("2022", "2023", "2024")

    def claim_1(c, prefix):
        ratio = float(cpu[c]) / float(cpu["monthly_tree"])
        cpu_ok = ratio <= 0.5
        noninf = lo(c, "monthly_tree") >= -0.5
        beats = lo(c, "frozen_tree") > 0
        consistent = all(g(y, c, "monthly_tree") >= -0.5 and g(y, c, "frozen_tree") > 0
                         for y in yrs)
        cheaper = bool(cpu["frozen_tree"] < cpu[c] and lo(c, "frozen_tree") <= 0)
        if cpu_ok and noninf and beats and consistent:
            status, text = "passed", f"{prefix} passed the preregistered test on 2022-2024."
        elif not cpu_ok or hi(c, "monthly_tree") < -0.5 or hi(c, "frozen_tree") < 0:
            status, text = "refuted", f"{prefix} refuted."
        elif cheaper:
            status, text = "not_proved", f"{prefix} NOT proved (frozen tree is cheaper at similar accuracy)."
        else:
            status, text = "not_proved", f"{prefix} NOT proved."
        return {"candidate": c, "status": status, "statement": text, "cpu_ratio": float(ratio),
                "cpu_ok": bool(cpu_ok), "noninferior_to_monthly_tree": bool(noninf),
                "superior_to_monthly_tree": bool(lo(c, "monthly_tree") > 0),
                "beats_frozen_tree": bool(beats), "consistent_across_years": bool(consistent),
                "frozen_tree_cheaper_at_similar_accuracy": cheaper}

    c = "monthly_tree_plus_13"
    beats_m = lo(c, "monthly_tree") > 0
    consistent = all(g(y, c, "monthly_tree") > 0 for y in yrs)
    prefix = "Add-on win on top of monthly trees"
    if beats_m and consistent:
        status, text = "passed", f"{prefix} passed the preregistered test on 2022-2024."
    elif hi(c, "monthly_tree") < 0:
        status, text = "refuted", f"{prefix} refuted."
    else:
        status, text = "not_proved", f"{prefix} NOT proved."
    return {
        "claim_1": claim_1("linear_13", "13-weight CPU win"),
        "claim_1_tree_variant": claim_1("frozen_tree_plus_13", "Frozen tree plus 13 weights CPU win"),
        "claim_2": {"candidate": c, "status": status, "statement": text,
                    "beats_monthly_tree": bool(beats_m), "consistent_across_years": bool(consistent),
                    "beats_feature_control": bool(lo(c, "monthly_tree_with_13_features") > 0),
                    "feature_control_beats_monthly_tree":
                        bool(lo("monthly_tree_with_13_features", "monthly_tree") > 0)},
    }
