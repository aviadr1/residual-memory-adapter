"""Regression checks for the merged study's audit and published claims."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import audit  # noqa: E402, RUF100
import audit_check  # noqa: E402, RUF100
import check  # noqa: E402, RUF100


def test_merged_writeups_report_agreement():
    audit_text = (HERE / "AUDIT.md").read_text(encoding="utf-8")
    answer = (HERE / "ANSWER.md").read_text(encoding="utf-8")
    readme = (HERE / "README.md").read_text(encoding="utf-8")
    assert "All 190 archive SHA-256 digests match" in audit_text
    assert "1.395e-05" in audit_text
    assert "0.000559" in audit_text
    assert "0.000963" in audit_text
    assert "independent audit agrees" in answer
    assert "The lanes are merged" in readme
    assert "agreement test skipped" not in audit_text


def test_audit_cli_expands_tilde_for_both_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    paths = []
    monkeypatch.setattr(audit, "run_audit", lambda cache, output: paths.append((cache, output)))
    assert audit.main(["--cache=~/cache", "--output=~/out"]) == 0
    assert paths == [(tmp_path / "cache", tmp_path / "out")]


def test_primary_verdict_bullet_and_cpu_table_tampering_fail():
    saved, _ = check._load_results()
    readme = (HERE / "README.md").read_text(encoding="utf-8")
    answer = (HERE / "ANSWER.md").read_text(encoding="utf-8")
    for statement in ("13-weight CPU win NOT proved.",
                      "Frozen tree plus 13 weights CPU win passed the preregistered test on 2022-2024."):
        with pytest.raises(AssertionError):
            check._check_writeups(readme.replace(f"- {statement}\n", "", 1), answer, saved)
    with pytest.raises(AssertionError):
        check._check_writeups(readme.replace("| 0.275 |", "| 0.175 |", 1), answer, saved)
    with pytest.raises(AssertionError):
        check._check_writeups(readme + "\nThe 13-weight win is proven.\n", answer, saved)


def test_agreement_requires_audit_result(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_check, "AUDIT_JSON", tmp_path / "missing.json")
    with pytest.raises(AssertionError, match="Audit result files absent"):
        audit_check.test_agreement_with_main()


def test_check_requires_audit_test_file(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "HERE", tmp_path)
    with pytest.raises(SystemExit, match="Missing required audit checks"):
        check.main()


def test_reference_anchor_rejects_more_than_one_percent(monkeypatch):
    saved, losses = check._load_results()
    saved = json.loads(json.dumps(saved))
    saved["delay_0"]["years"]["2026"]["mae_mw"]["frozen_tree"] *= 1.015
    monkeypatch.setattr(check, "_load_results", lambda: (saved, losses))
    with pytest.raises(AssertionError):
        check.test_reference_2026_anchors(0, "nyiso-2026-results.json")
