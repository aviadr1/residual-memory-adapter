"""Every number the draft quotes, with the results file and key it is read from.

`draft.src.md` holds the prose with `{{name}}` in place of each number.
`build.py` fills them in from the files under `benchmarks/add-on/*/results/`
and writes `draft.md`. `check.py` fails if `draft.md` differs from a fresh
build, so a number cannot be typed or edited by hand.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parents[1] / "benchmarks" / "add-on"

OMHC = "delivery-pending-orders/results/omhc-results.json"
CATBOOST = "delivery-pending-orders/results/catboost-results.json"
OLIST = "delivery-olist/results/olist-results.json"
NYISO25 = "grid-load-nyiso/results/nyiso-results.json"
NYISO26 = "grid-load-nyiso/results/nyiso-2026-results.json"
CHRONOS1 = "grid-load-chronos/results/chronos-results.json"
CHRONOS2 = "grid-load-chronos/results/chronos-transfer-results.json"
REPLICATION = "grid-load-chronos/results/chronos-replication-results.json"
GATE = "intent-routing/results/packaged-results.json"
SEARCH = "search-reranking/results/results.json"
HISTORY = "search-reranking/results/history.json"
INTENT = "intent-routing/results/results.json"
CLINC = "intent-routing/results/transfer-results.json"
HEADS = "intent-routing/results/logistic-results.json"
AERIAL = "aerial-imagery/results/results.json"
RETAIL = "retail-insurance/results/results.json"
TABRED = "order-duration-tabred/results/tabred-results.json"
EIGHT = "eight-series/results/results.json"


@lru_cache(maxsize=None)
def load(name: str):
    return json.loads((STUDIES / name).read_text(encoding="utf-8"))


def at(name: str, path: str):
    """Follow a dotted key path. A number in the path indexes a list."""
    node = load(name)
    for key in path.split("."):
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def number(value: float, digits: int) -> str:
    text = f"{value:,.{digits}f}"
    if float(text.replace(",", "")) == 0:
        text = text.lstrip("-")
    return text.replace("-", "\u2212")


def interval(pair, digits: int) -> str:
    low, high = pair
    return f"{number(low, digits)} to {number(high, digits)}"


CLAIMS: dict[str, tuple[str, str, str]] = {}  # name -> (file, key path, format)
DERIVED: dict[str, tuple[tuple[str, ...], str, object, str]] = {}


def claim(name: str, file: str, path: str, fmt: str = "2") -> None:
    assert name not in CLAIMS and name not in DERIVED, name
    CLAIMS[name] = (file, path, fmt)


def gain(name: str, file: str, path: str, value: str, ci: str, fmt: str = "2") -> None:
    """A difference and its 95% interval, as `name` and `name.ci`."""
    claim(name, file, f"{path}.{value}", fmt)
    claim(f"{name}.ci", file, f"{path}.{ci}", f"ci{fmt}")


def low_high(name: str, file: str, path: str, fmt: str = "4") -> None:
    """A mean with separate `lo` and `hi` keys, as `name` and `name.ci`."""
    claim(name, file, f"{path}.mean", fmt)
    DERIVED[f"{name}.ci"] = (
        (file,),
        f"`{path}.lo`, `{path}.hi`",
        lambda: (at(file, f"{path}.lo"), at(file, f"{path}.hi")),
        f"ci{fmt}",
    )


def derived(name: str, files: tuple[str, ...], how: str, fn, fmt: str = "2") -> None:
    assert name not in CLAIMS and name not in DERIVED, name
    DERIVED[name] = (files, how, fn, fmt)


def mean_cpu(arm: str) -> float:
    rows = [r["cpu_seconds"] for r in load(OMHC)["timings"] if r["arm"] == arm]
    return sum(rows) / len(rows)


# Orders still in transit: LightGBM, October 2017 to July 2018.
claim("om.orders", OMHC, "original.orders", "0")
claim("om.days", OMHC, "original.days", "0")
for arm, key in [
    ("frozen", "frozen"),
    ("frozen_plus", "omhc_frozen"),
    ("monthly", "monthly"),
    ("monthly_plus", "omhc_monthly"),
    ("monthly_global", "omhc_monthly_global"),
    ("monthly_rma", "receipt_refit_full"),
]:
    claim(f"om.rmse.{arm}", OMHC, f"original.metrics.{key}.rmse", "3")
    claim(f"om.bias.{arm}", OMHC, f"original.metrics.{key}.bias", "2")
claim("om.mae.monthly", OMHC, "original.metrics.monthly.mae", "3")
claim("om.mae.monthly_rma", OMHC, "original.metrics.receipt_refit_full.mae", "3")
C = "original.contrasts"
gain("om.gain", OMHC, f"{C}.omhc_monthly_vs_monthly", "rmse_gain_pct", "rmse_ci95_pct")
claim("om.months", OMHC, f"{C}.omhc_monthly_vs_monthly.months_lower_rmse", "0")
gain("om.mae_gain", OMHC, f"{C}.omhc_monthly_vs_monthly", "mae_gain_pct", "mae_ci95_pct")
gain("om.frozen_gain", OMHC, f"{C}.omhc_frozen_vs_monthly", "rmse_gain_pct", "rmse_ci95_pct")
gain("om.frozen_own", OMHC, f"{C}.omhc_frozen_vs_frozen", "rmse_gain_pct", "rmse_ci95_pct")
gain(
    "om.vs_global",
    OMHC,
    f"{C}.omhc_monthly_vs_omhc_monthly_global",
    "rmse_gain_pct",
    "rmse_ci95_pct",
)
claim("om.aug.orders", OMHC, "august.orders", "0")
claim("om.aug.gain", OMHC, "august.contrasts.omhc_monthly_vs_monthly.rmse_gain_pct")
claim("om.aug.frozen", OMHC, "august.metrics.frozen.rmse", "3")
claim("om.aug.frozen_plus", OMHC, "august.metrics.omhc_frozen.rmse", "3")
for arm, key in [
    ("frozen", "frozen"),
    ("frozen_plus", "omhc_frozen"),
    ("monthly", "monthly"),
    ("monthly_plus", "omhc_monthly"),
]:
    derived(
        f"om.cpu.{arm}",
        (OMHC,),
        f"mean of `timings[].cpu_seconds` where `arm` is `{key}`",
        lambda key=key: mean_cpu(key),
    )
derived(
    "om.cpu.frozen_share",
    (OMHC,),
    "mean CPU seconds of `omhc_frozen` as a percentage of `monthly`",
    lambda: 100 * mean_cpu("omhc_frozen") / mean_cpu("monthly"),
    "0",
)
derived(
    "om.cpu.monthly_ratio",
    (OMHC,),
    "mean CPU seconds of `omhc_monthly` divided by `monthly`",
    lambda: mean_cpu("omhc_monthly") / mean_cpu("monthly"),
)

# The same orders with CatBoost.
gain("cb.gain", CATBOOST, f"{C}.regional_vs_bare", "gain_pct", "ci95_pct")
claim("cb.months", CATBOOST, f"{C}.regional_vs_bare.months_won", "0")
gain("cb.vs_global", CATBOOST, f"{C}.regional_vs_global_only", "gain_pct", "ci95_pct")
gain("cb.vs_bias", CATBOOST, f"{C}.regional_vs_bias", "gain_pct", "ci95_pct")
claim("cb.rmse.bare", CATBOOST, "original.metrics.bare.rmse", "3")
claim("cb.rmse.bias", CATBOOST, "original.metrics.bias.rmse", "3")
claim("cb.rmse.regional", CATBOOST, "original.metrics.regional.rmse", "3")

# The default adapter on the same orders.
gain("ol.addon", OLIST, "contrasts.receipt_refit_full_vs_monthly", "gain_pct", "ci95_pct")
gain("ol.frozen", OLIST, "contrasts.receipt_full_vs_monthly", "gain_pct", "ci95_pct")
gain("ol.local", OLIST, "contrasts.receipt_full_vs_receipt_global", "gain_pct", "ci95_pct")

# NYISO.
claim("ny25.mae.operator", NYISO25, "mae_mw.operator", "3")
claim("ny25.mae.frozen", NYISO25, "mae_mw.frozen", "3")
claim("ny25.mae.full", NYISO25, "mae_mw.full", "3")
claim("ny25.mae.monthly", NYISO25, "mae_mw.monthly", "3")
gain("ny25.vs_frozen", NYISO25, "full_vs.frozen", "gain_pct", "ci95_pct")
gain("ny25.vs_monthly", NYISO25, "full_vs.monthly", "gain_pct", "ci95_pct")
claim("ny26.zone_hours", NYISO26, "zone_hours", "0")
for arm in ("operator", "bias", "frozen", "monthly", "memory"):
    claim(f"ny26.mae.{arm}", NYISO26, f"mae_mw.{arm}", "3")
for arm in ("operator", "bias", "frozen", "monthly"):
    gain(f"ny26.vs_{arm}", NYISO26, f"memory_vs.{arm}", "gain_pct", "ci95_pct")
for arm in ("memory", "frozen", "monthly"):
    claim(f"ny26.cpu.{arm}", NYISO26, f"cpu_seconds.{arm}")
derived(
    "ny26.cpu.share",
    (NYISO26,),
    "`cpu_seconds.memory` as a percentage of `cpu_seconds.monthly`",
    lambda: 100 * at(NYISO26, "cpu_seconds.memory") / at(NYISO26, "cpu_seconds.monthly"),
    "1",
)

# Chronos-3 on twelve grid regions.
S = "scores"
claim("ch1.own.wins", CHRONOS1, f"{S}.chronos.vs.base.wins", "0")
gain("ch1.own", CHRONOS1, f"{S}.chronos.vs.base", "median_gain_pct", "ci95_pct")
gain("ch1.operator", CHRONOS1, f"{S}.operator.vs.base", "median_gain_pct", "ci95_pct")
gain("ch1.profile", CHRONOS1, f"{S}.operator.vs.profile", "median_gain_pct", "ci95_pct")
claim("ch1.seconds.model", CHRONOS1, "seconds.inference")
claim("ch1.seconds.adapter", CHRONOS1, "seconds.chronos")
claim("ch2.own.wins", CHRONOS2, f"{S}.chronos.vs.base.wins", "0")
gain("ch2.own", CHRONOS2, f"{S}.chronos.vs.base", "median_gain_pct", "ci95_pct")
gain("ch2.operator", CHRONOS2, f"{S}.operator.vs.base", "median_gain_pct", "ci95_pct")
gain("ch2.profile", CHRONOS2, f"{S}.operator.vs.profile", "median_gain_pct", "ci95_pct")
claim("ch2.covariate.wins", CHRONOS2, f"{S}.covariate.vs.base.wins", "0")
gain("ch2.covariate", CHRONOS2, f"{S}.covariate.vs.base", "median_gain_pct", "ci95_pct")
claim("ch2.paired.wins", CHRONOS2, f"{S}.paired.vs.base.wins", "0")
gain("ch2.paired", CHRONOS2, f"{S}.paired.vs.base", "median_gain_pct", "ci95_pct")
gain("ch2.paired_vs_blend", CHRONOS2, f"{S}.paired.vs.blend", "median_gain_pct", "ci95_pct")
claim("ch2.blend.wins", CHRONOS2, f"{S}.blend_analysis.vs.base.wins", "0")
gain("ch2.blend", CHRONOS2, f"{S}.blend_analysis.vs.base", "median_gain_pct", "ci95_pct")
claim("ch2.blend.hours", CHRONOS2, f"{S}.blend_analysis.hours", "0")
gain(
    "ch2.blend_vs_operator",
    CHRONOS2,
    f"{S}.blend_analysis.vs.operator_corrected",
    "median_gain_pct",
    "ci95_pct",
)
claim("ch2.seconds.model", CHRONOS2, "seconds.covariate_inference")
claim("ch2.seconds.operator", CHRONOS2, "seconds.operator")
claim("ch1.tva", CHRONOS1, f"{S}.chronos.regions.TVA.rmse.base", "0")
claim("ch2.tva", CHRONOS2, f"{S}.chronos.regions.TVA.rmse.base", "0")

# Scientific search.
for data in ("nfcorpus", "scifact"):
    for arm in ("bge", "cross_encoder", "logistic", "knn", "rma"):
        claim(f"se.{data}.{arm}", SEARCH, f"{data}.ndcg10.{arm}", "4")
    for arm in ("logistic", "knn", "cross_encoder"):
        low_high(f"se.{data}.rma_minus_{arm}", SEARCH, f"{data}.rma_minus.{arm}")
    claim(f"se.{data}.seconds.rma", SEARCH, f"{data}.seconds.test_rma")
    claim(f"se.{data}.seconds.minilm", SEARCH, f"{data}.seconds.test_cross_encoder")
    claim(f"se.{data}.seconds.logistic", SEARCH, f"{data}.seconds.test_logistic", "4")
    for arm in ("document", "similar"):
        claim(f"se.{data}.{arm}", HISTORY, f"{data}.ndcg10.{arm}", "4")
    low_high(f"se.{data}.rma_minus_similar", HISTORY, f"{data}.rma_minus.similar")
    claim(f"se.{data}.seconds.lookup", HISTORY, f"{data}.seconds.test_history", "3")
    claim(f"se.{data}.seconds.rma_again", HISTORY, f"{data}.seconds.test_rma")
    claim(f"se.{data}.queries", SEARCH, f"{data}.queries.test", "0")
low_high("se.scifact.rma_minus_document", HISTORY, "scifact.rma_minus.document")
for group in ("any", "none"):
    G = f"scifact.posthoc_relevant_doc_overlap.{group}"
    claim(f"se.scifact.{group}.queries", SEARCH, f"{G}.queries", "0")
    for arm in ("logistic", "knn", "rma"):
        claim(f"se.scifact.{group}.{arm}", SEARCH, f"{G}.ndcg10.{arm}", "4")
claim(
    "se.scifact.none.similar",
    HISTORY,
    "scifact.posthoc_relevant_doc_overlap.none.ndcg10.similar",
    "4",
)

# Request routing.
for enc in ("qwen", "bge"):
    for arm, key in [
        ("mean", "base"),
        ("mean_rma", "base_rma"),
        ("logistic", "logistic"),
        ("kernel", "calibrated"),
        ("kernel_rma", "kernel_rma"),
        ("local", "local"),
    ]:
        claim(f"in.{enc}.{arm}", INTENT, f"{enc}.metrics.{key}.accuracy_pct")
    M = f"{enc}.comparisons"
    gain(f"in.{enc}.mean_gain", INTENT, f"{M}.base_rma_vs_base", "gain_pp", "gain_pp_ci95")
    gain(f"in.{enc}.rma_gain", INTENT, f"{M}.kernel_rma_vs_calibrated", "gain_pp", "gain_pp_ci95")
    gain(f"in.{enc}.local_gain", INTENT, f"{M}.local_vs_calibrated", "gain_pp", "gain_pp_ci95")
    gain(f"in.{enc}.local_vs_rma", INTENT, f"{M}.local_vs_kernel_rma", "gain_pp", "gain_pp_ci95")
    claim(f"in.{enc}.seconds.rma", INTENT, f"{enc}.metrics.kernel_rma.inference_seconds")
    claim(f"in.{enc}.seconds.local", INTENT, f"{enc}.metrics.local.inference_seconds", "3")
    derived(
        f"in.{enc}.seconds.ratio",
        (INTENT,),
        f"`{enc}.metrics.kernel_rma.inference_seconds` divided by "
        f"`{enc}.metrics.local.inference_seconds`",
        lambda enc=enc: at(INTENT, f"{enc}.metrics.kernel_rma.inference_seconds")
        / at(INTENT, f"{enc}.metrics.local.inference_seconds"),
        "0",
    )
    gain(f"in.{enc}.clinc", CLINC, f"{enc}.local_vs.base", "gain_pp", "ci95_pp")
for enc in ("qwen", "bge", "siglip"):
    gain(f"in.{enc}.head", HEADS, enc, "gain_pp", "ci95_pp")

# Aerial imagery.
R = "results"
for arm in ("bare", "logistic", "additive", "adapter"):
    claim(f"ae.acc.{arm}", AERIAL, f"{R}.{arm}.accuracy_pct")
    claim(f"ae.nll.{arm}", AERIAL, f"{R}.{arm}.nll", "3")
for arm in ("bare", "logistic", "additive"):
    gain(f"ae.vs_{arm}", AERIAL, f"{R}.{arm}.adapter_minus_accuracy_pct", "estimate", "ci95")
gain("ae.nll_vs_additive", AERIAL, f"{R}.additive.adapter_minus_nll", "estimate", "ci95", "3")
claim("ae.ms.adapter", AERIAL, f"{R}.adapter.predict_ms", "0")
claim("ae.ms.logistic", AERIAL, f"{R}.logistic.predict_ms", "1")
claim("ae.ms.additive", AERIAL, f"{R}.additive.predict_ms", "1")

# Retail and insurance.
for data, key in [("ecom", "ecom-offers"), ("home", "homesite-insurance")]:
    for arm, source in [("frozen", "base"), ("rma", "rma"), ("refit", "refit"), ("trees", "correction")]:
        claim(f"re.{data}.{arm}", RETAIL, f"{key}.mean.{source}.auc", "4")
    low_high(f"re.{data}.vs_frozen", RETAIL, f"{key}.rma_gains.base.auc")
    low_high(f"re.{data}.vs_refit", RETAIL, f"{key}.rma_gains.refit.auc")
    low_high(f"re.{data}.vs_trees", RETAIL, f"{key}.rma_gains.correction.auc")
    for arm in ("rma", "refit"):
        claim(f"re.{data}.cpu.{arm}", RETAIL, f"{key}.costs.cpu_s.{arm}.all_seeds_with_search", "1")

# TabReD order durations.
for data, key in [("cook", "cooking-time"), ("eta", "delivery-eta")]:
    claim(f"tr.{data}.reference", TABRED, f"{key}.reference", "4")
    claim(f"tr.{data}.bare", TABRED, f"{key}.compact.rmse.bare", "4")
    claim(f"tr.{data}.rma", TABRED, f"{key}.compact.rmse.static_full", "4")
    T = f"{key}.compact.contrasts"
    gain(f"tr.{data}.vs_bare", TABRED, f"{T}.static_full_vs_bare", "gain_pct", "ci95_pct")
    gain(f"tr.{data}.vs_global", TABRED, f"{T}.static_full_vs_static_global", "gain_pct", "ci95_pct")
    gain(f"tr.{data}.delayed", TABRED, f"{T}.delayed_full_vs_bare", "gain_pct", "ci95_pct")
    claim(f"tr.{data}.gap", TABRED, f"{key}.compact_screen.bare.gap_to_reference_pct")
    claim(f"tr.{data}.speedup", TABRED, f"{key}.compact_screen.bare.total_speedup", "1")

# Eight series.
claim("ei.wins", EIGHT, "overall.wins", "0")
claim("ei.median", EIGHT, "overall.median_gain_pct")
claim("ei.sign_p", EIGHT, "overall.sign_p")
claim("ei.positive", EIGHT, "overall.positive_intervals", "0")
for stream in ("zurich", "sunspots", "ili"):
    gain(f"ei.{stream}", EIGHT, f"streams.{stream}", "gain_pct", "ci95_pct")


# Follow-up summaries from the second panel and the optional CLINC150 gate.
for name, window, arm in [
    ("rep.blend", "scores", "blend_with_adapted_operator"),
    ("rep.early", "scores.windows.jan_jun_2026", "blend_with_adapted_operator"),
    ("rep.operator", "scores", "operator_adapted"),
    ("rep.self", "scores", "chronos_cov_plus_self_adapter"),
]:
    key = f"{window}.vs_chronos_cov.{arm}"
    gain(name, REPLICATION, key, "median_gain_pct", "ci95_pct", "3")
    claim(f"{name}.wins", REPLICATION, f"{key}.wins", "0")
for enc in ("qwen", "bge"):
    claim(f"gate.{enc}", GATE, f"{enc}.gated_vs.base.gain_pp")


# Follow-ups to the three open comparisons in the first draft.
MULTI = "grid-load-nyiso-replication/results/nyiso-multiyear-results.json"
STRONGER = "grid-load-nyiso-replication/results/stronger-comparison.json"
BACKLOG = "delivery-pending-orders/results/olist-strong-base-results.json"
CITY = "service-requests-311/results/civic-results.json"
RERANK = "search-reranking-sota/results/results.json"

pooled = "delay_0.pooled_2022_2024"
for arm in ("monthly_tree", "frozen_tree_plus_13", "monthly_tree_with_13_features"):
    claim(f"multi.cpu.{arm}", MULTI, f"{pooled}.cpu_seconds.{arm}")
    claim(f"multi.mae.{arm}", MULTI, f"{pooled}.mae_mw.{arm}", "3")
for arm in ("linear_13", "frozen_tree_plus_13", "monthly_tree_plus_13"):
    gain(f"multi.{arm}", MULTI, f"{pooled}.contrasts.{arm}.monthly_tree", "gain_pct", "ci95_pct")
claim("multi.saving", STRONGER, "saving_vs_monthly_pct", "1")
claim("multi.best_saving", STRONGER, "cpu_saving_pct", "1")
gain("multi.cost", STRONGER, "main", "excess_mae_pct", "ci95_pct")
contrast = "contrasts.arm6_strong_regional_vs_arm5_strong"
gain("pending.olist", BACKLOG, f"original.{contrast}", "rmse_gain_pct", "rmse_ci95_pct")
for stream in ("chicago_sanitation", "nyc_dep", "nyc_hpd"):
    gain(f"pending.{stream}", CITY, f"streams.{stream}.{contrast}", "rmse_gain_pct", "rmse_ci95_pct")
claim("pending.mean", CITY, "verdict.mean_gain_pct")
for dataset in ("nfcorpus", "scifact"):
    low_high(f"rerank.{dataset}", RERANK,
             f"datasets.{dataset}.paired.sota_cal_fast__minus__sota_cal.all")
low_high("rerank.seen", RERANK, "datasets.scifact.paired.sota_cal_fast__minus__sota_cal.seen")
low_high("rerank.hybrid", RERANK, "datasets.scifact.paired.sota_cal_hybrid__minus__sota_cal.unseen")


def raw(name: str):
    if name in CLAIMS:
        file, path, _ = CLAIMS[name]
        return at(file, path)
    return DERIVED[name][2]()


def fmt_of(name: str) -> str:
    return CLAIMS[name][2] if name in CLAIMS else DERIVED[name][3]


def text(name: str) -> str:
    value, fmt = raw(name), fmt_of(name)
    if fmt.startswith("ci"):
        return interval(value, int(fmt[2:]))
    return number(value, int(fmt))


PLACEHOLDER = re.compile(r"\{\{([a-z0-9_.]+)\}\}")


def source_table(names: list[str]) -> str:
    rows = ["| Name | Printed | Results file | Key |", "| :--- | ---: | :--- | :--- |"]
    for name in names:
        if name in CLAIMS:
            file, path, _ = CLAIMS[name]
            files, how = (file,), f"`{path}`"
        else:
            files, how = DERIVED[name][0], DERIVED[name][1]
        links = ", ".join(
            f"[{f.split('/')[0]}/{f.rsplit('/', 1)[1]}](../../benchmarks/add-on/{f})" for f in files
        )
        rows.append(f"| `{name}` | {text(name)} | {links} | {how} |")
    return "\n".join(rows)


def render(source: str) -> tuple[str, list[str]]:
    """Fill the placeholders. Returns the text and the names used, in order."""
    used: list[str] = []

    def fill(match: re.Match) -> str:
        name = match.group(1)
        if name not in used:
            used.append(name)
        return text(name)

    body = PLACEHOLDER.sub(fill, source.replace("<!-- sources -->", "\x00"))
    return body.replace("\x00", source_table(used)), used
