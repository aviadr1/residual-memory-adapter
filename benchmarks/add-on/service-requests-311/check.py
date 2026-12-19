"""Offline verification for the 311 service-request replication study.

Recomputes every stream summary, hypothesis read-out, verdict, hash, audit agreement,
and rendered README tables from committed results/ with no network or cache.
Run: `python check.py`.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
PO = STUDIES / "delivery-pending-orders"
RESULTS = HERE / "results"
sys.path[:0] = [str(p) for p in (HERE, PO, STUDIES / "common", STUDIES / "delivery-olist")]

import arms  # noqa: E402
import checks  # noqa: E402
import civic_replay  # noqa: E402
import replay  # noqa: E402

LOSSES_PATH = RESULTS / "civic-losses.csv.gz"
RESULTS_PATH = RESULTS / "civic-results.json"
SOURCES_PATH = RESULTS / "civic-sources.json"
AUDIT_PATH = RESULTS / "civic-audit.json"
OLIST_RESULTS_PATH = PO / "results" / "olist-strong-base-results.json"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_losses_file_completeness_and_totals():
    raw = gzip.decompress(LOSSES_PATH.read_bytes())
    assert b"\r" not in raw
    df = pd.read_csv(LOSSES_PATH)
    assert list(df.columns) == ["stream", "date", "seed", "arm", "n", "sse", "sae", "bias"]
    assert set(df["stream"].unique()) == set(civic_replay.STREAMS)
    sources = _load_json(SOURCES_PATH)
    for name in civic_replay.STREAMS:
        sub = df[df["stream"] == name]
        dates = sorted(sub["date"].unique())
        expected = pd.MultiIndex.from_product([dates, replay.SEEDS, civic_replay.ARM_LABELS])
        actual = sub.set_index(["date", "seed", "arm"]).index
        assert actual.is_unique and len(actual) == len(expected) and expected.difference(actual).empty
        assert np.isfinite(sub[["seed", "n", "sse", "sae", "bias"]].to_numpy(dtype=float)).all()
        assert sub.groupby("date")["n"].nunique().eq(1).all()
        totals = sub.groupby(["seed", "arm"])["n"].sum()
        assert totals.eq(sources[name]["stats"]["n_scored_filings"]).all()


def test_saved_summaries_hypothesis_and_verdict():
    df = pd.read_csv(LOSSES_PATH)
    saved = _load_json(RESULTS_PATH)
    assert set(saved["streams"]) == set(civic_replay.STREAMS)
    for name in civic_replay.STREAMS:
        sub = df[df["stream"] == name].drop(columns="stream")
        report = dict(saved["streams"][name])
        hyp = report.pop("hypothesis")
        report.pop("cpu_seconds_mean")
        report.pop("cpu_ratio_frozen_regional_vs_plain")
        checks.compare(arms.summarize(sub, civic_replay.PAIRS), report)
        checks.compare(arms.hypothesis_readout(sub), hyp)
    assert civic_replay.verdict(saved["streams"]) == saved["verdict"]


def test_hashes_and_audit_agreement():
    saved = _load_json(RESULTS_PATH)
    losses_sha = hashlib.sha256(LOSSES_PATH.read_bytes()).hexdigest()
    assert saved["protocol_sha256"] == civic_replay.protocol_sha256(HERE / "protocol.md")
    assert saved["losses_sha256"] == losses_sha
    assert saved["sources"] == _load_json(SOURCES_PATH)

    audit = _load_json(AUDIT_PATH)
    assert audit["agree"] is True
    assert audit["losses_sha256"] == losses_sha
    for item in ("filings", "features", "waiting_counts", "replay", "metrics", "intervals", "verdict"):
        assert audit["checks"][item]["agree"] is True


def test_readme_tables_and_verdict_sentences():
    saved = _load_json(RESULTS_PATH)
    olist = _load_json(OLIST_RESULTS_PATH)
    text = (HERE / "README.md").read_text(encoding="utf-8")
    for phrase in (*saved["verdict"]["sentences"], olist["label"]):
        assert phrase in text
    assert text.count("<!-- tables:start -->") == 1
    assert text.count("<!-- tables:end -->") == 1
    block = text.split("<!-- tables:start -->")[1].split("<!-- tables:end -->")[0]
    assert block.strip() == civic_replay.render_tables(saved, olist).replace("\r\n", "\n").strip()


def test_exploratory_switch():
    import exploratory_switch

    checks.compare(exploratory_switch.recompute(), _load_json(RESULTS / "switch.json"))


if __name__ == "__main__":
    raise SystemExit(
        pytest.main(
            [
                __file__,
                str(HERE / "test_loader.py"),
                str(HERE / "test_replay.py"),
                str(HERE / "test_civic_leakage.py"),
                "-q",
            ]
        )
    )
