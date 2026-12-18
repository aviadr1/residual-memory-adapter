"""Check the draft against the saved results. Needs no downloads."""

from __future__ import annotations

import re
import sys

import pytest

from build import build
from claims import CLAIMS, DERIVED, HERE, HISTORY, CHRONOS2, GATE, REPLICATION, PLACEHOLDER, at, raw

SOURCE = (HERE / "draft.src.md").read_text(encoding="utf-8")

# The draft calls each of these a gain, a loss, or a difference that includes zero.
ABOVE_ZERO = """
pending.olist pending.chicago_sanitation rerank.nfcorpus rerank.scifact rerank.seen
multi.monthly_tree_plus_13 multi.cost
om.gain cb.gain om.vs_global cb.vs_bias ch2.blend ch2.blend_vs_operator ch2.paired
ch1.profile ch2.profile ny26.vs_operator ny26.vs_bias
se.nfcorpus.rma_minus_logistic se.scifact.rma_minus_logistic se.scifact.rma_minus_knn
se.scifact.rma_minus_document in.qwen.rma_gain in.bge.rma_gain in.qwen.clinc in.bge.clinc
in.qwen.local_vs_rma in.qwen.head
""".split()
BELOW_ZERO = """
pending.nyc_hpd rerank.hybrid
ol.frozen ny25.vs_monthly re.ecom.vs_refit re.home.vs_refit tr.cook.vs_global
tr.eta.vs_global tr.eta.vs_bare ch2.paired_vs_blend rep.operator rep.self
""".split()
INCLUDES_ZERO = """
pending.nyc_dep multi.frozen_tree_plus_13 multi.linear_13
om.mae_gain om.frozen_gain ol.addon ny25.vs_frozen ny26.vs_frozen ny26.vs_monthly
ch1.own ch2.own ch2.covariate tr.cook.vs_bare tr.cook.delayed tr.eta.delayed
ae.vs_additive se.nfcorpus.rma_minus_knn se.nfcorpus.rma_minus_similar
in.bge.local_vs_rma in.bge.head in.siglip.head rep.blend rep.early
""".split()


def test_follow_up_decisions():
    from claims import MULTI, CITY, RERANK

    statuses = at(MULTI, "verdicts.delay_0")
    assert statuses["claim_1"]["status"] == "not_proved"
    assert statuses["claim_1_tree_variant"]["status"] == "passed"
    assert statuses["claim_2"]["status"] == "not_proved"
    assert raw("multi.frozen_tree_plus_13.ci")[0] > -0.5
    assert raw("multi.linear_13.ci")[0] < -0.5
    assert raw("multi.saving") > 50
    assert not at(CITY, "verdict.level_one") and not at(CITY, "verdict.level_two")
    assert not at(RERANK, "datasets.fiqa.selection.sota_cal.fast.active")
    assert at(RERANK, "datasets.scifact.paired.sota_cal_fast__minus__sota_cal.unseen.mean") == 0


def test_draft_is_the_current_build():
    saved = (HERE / "draft.md").read_text(encoding="utf-8")
    assert saved == build(), "run build.py: draft.md differs from draft.src.md and the results"


def test_every_placeholder_is_in_the_ledger():
    names = set(PLACEHOLDER.findall(SOURCE))
    assert names, "no placeholders found"
    assert not names - set(CLAIMS) - set(DERIVED)


def test_no_decimal_number_is_typed_by_hand():
    text = re.sub(r"```.*?```", "", SOURCE, flags=re.S)
    text = re.sub(r"`[^`]*`|\]\([^)]*\)|\{\{[^}]*\}\}", "", text)
    assert not re.findall(r"\d[.]\d[\d.]*", text)


@pytest.mark.parametrize("name", ABOVE_ZERO)
def test_interval_is_above_zero(name):
    assert name in SOURCE and raw(name) > 0 and min(raw(f"{name}.ci")) > 0


@pytest.mark.parametrize("name", BELOW_ZERO)
def test_interval_is_below_zero(name):
    assert name in SOURCE and raw(name) < 0 and max(raw(f"{name}.ci")) < 0


@pytest.mark.parametrize("name", INCLUDES_ZERO)
def test_interval_includes_zero(name):
    low, high = raw(f"{name}.ci")
    assert name in SOURCE and low < 0 < high


def test_replication_missed_the_prespecified_win_count():
    assert len(set(at(REPLICATION, "metadata.regions"))) == 12
    assert raw("rep.blend.wins") == 8 and raw("rep.early.wins") == 6
    assert at(REPLICATION, "scores.verdict.status") == "FAIL"


@pytest.mark.parametrize("enc", ["qwen", "bge"])
def test_gate_reverted_to_base(enc):
    assert at(GATE, f"{enc}.by_seed.alpha") == [0.0] * 5
    assert at(GATE, f"{enc}.rules.keeps_gain") is False
    assert raw(f"gate.{enc}") == 0
    for metric in ("acc_pct", "nll", "in_scope_auc"):
        assert at(GATE, f"{enc}.{metric}.base") == at(GATE, f"{enc}.{metric}.gated")


def test_statements_made_in_words():
    value = raw
    # The default adapter on a strong base.
    assert value("ei.wins") == 4 and value("ei.median") < 0 and value("ei.positive") == 2
    for task in ("cook", "eta"):
        assert value(f"tr.{task}.rma") > value(f"tr.{task}.bare")
        assert value(f"tr.{task}.gap") < 0.5
    for task in ("ecom", "home"):
        assert value(f"re.{task}.frozen") < value(f"re.{task}.rma") < value(f"re.{task}.refit")
    assert value("re.ecom.cpu.rma") > value("re.ecom.cpu.refit")
    assert value("ae.acc.logistic") > value("ae.acc.adapter") > value("ae.acc.bare")
    assert value("ae.nll.adapter") < min(value("ae.nll.additive"), value("ae.nll.logistic"))
    assert value("om.bias.monthly_rma") < value("om.bias.monthly") < 0
    # Search: the gain is in queries with a judged relevant document.
    assert value("se.scifact.any.rma") > value("se.scifact.any.logistic")
    assert value("se.scifact.none.rma") < value("se.scifact.none.logistic")
    assert value("se.scifact.any.queries") + value("se.scifact.none.queries") == value("se.scifact.queries")
    for data in ("nfcorpus", "scifact"):
        assert value(f"se.{data}.cross_encoder") < value(f"se.{data}.logistic")
    assert value("se.scifact.seconds.rma") < value("se.scifact.seconds.minilm")
    assert value("se.nfcorpus.seconds.rma") > value("se.nfcorpus.seconds.minilm")
    # The best lookup on SciFact is the per-document one, on NFCorpus the weighted one.
    assert at(HISTORY, "scifact.ndcg10.document") > at(HISTORY, "scifact.ndcg10.similar")
    assert at(HISTORY, "nfcorpus.ndcg10.similar") > at(HISTORY, "nfcorpus.ndcg10.document")
    # Request routing.
    assert value("in.bge.logistic") > value("in.bge.kernel_rma")
    # The blend beat the corrected covariate model too.
    blend = at(CHRONOS2, "scores.blend_analysis.vs.adapted")
    assert blend["median_gain_pct"] > 0 and min(blend["ci95_pct"]) > 0
    # Cost.
    assert value("ny26.cpu.frozen") < 0.5 * value("ny26.cpu.memory") < value("ny26.cpu.monthly")
    assert value("om.cpu.frozen_plus") < value("om.cpu.monthly") < value("om.cpu.monthly_plus")
    assert value("om.aug.frozen_plus") >= value("om.aug.frozen")
    assert value("ae.ms.adapter") > 100 * value("ae.ms.logistic")
    # One anomalous region.
    assert value("ch2.tva") > 20 * value("ch1.tva")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
