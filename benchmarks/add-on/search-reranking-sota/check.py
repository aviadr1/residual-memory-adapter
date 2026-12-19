"""Verify the saved reranking study offline."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

import test_core


HERE = Path(__file__).resolve().parent


def run_script(script, *args):
    result = subprocess.run(
        [sys.executable, "-X", "utf8", str(HERE / script), *args],
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_offline_verifier():
    output = run_script("verify.py", "--dir", str(HERE))
    assert output.splitlines()[-1:] == ["OK"], output


def test_readme_tables_match_runner():
    readme = (HERE / "README.md").read_text(encoding="utf-8")
    _, after_start = readme.split("<!-- tables:start -->\n")
    tables, _ = after_start.split("<!-- tables:end -->\n")
    # Mixed cache versions invalidate the speed verdict. Publish quality tables only.
    raw = run_script("run.py", "tables")
    quality = raw[:raw.index("### Win A and Win B verdicts")] + raw[raw.index("### Selection and activation"):]
    assert tables == quality


def test_deep_report_matches_results():
    results_dir = HERE / "results"
    report = json.loads((results_dir / "verify-report.json").read_text(encoding="utf-8"))
    results = (results_dir / "results.json").read_text(encoding="utf-8")
    assert report["mode"] == "deep"
    assert report["ok"] is True
    assert report["results_sha256"] == hashlib.sha256(results.encode("utf-8")).hexdigest()


def test_leakage_and_unseen_document_correction():
    test_core.test_fit_select_without_test_keys_and_evaluate_leakage_and_invariants()


@pytest.mark.parametrize("script", ["test_core.py", "test_verify.py", "test_run.py"])
def test_study_suite(script):
    run_script(script)


def test_kernel_equivalence_and_timings():
    import numpy as np
    from benchmark_kernel import DocMemory, Original

    for rows, n, dim, docs in [(1080, 4200, 8, 12), (1200, 4500, 8, 19), (1000, 4200, 1, 1)]:
        rng = np.random.default_rng(42)
        train = (np.arange(n) % docs)[:, None]
        test = (np.arange(rows) % (docs + 1))[:, None]
        q, x = rng.normal(size=(n, dim)), rng.normal(size=(rows, dim))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        args = (train, q, rng.integers(2, size=n), rng.normal(size=n), docs + 1)
        expected = Original(*args).correction(test, x, 5, 0.1)
        actual = DocMemory(*args).correction(test, x, 5, 0.1)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)

    measurements = json.loads((HERE / "results/kernel.json").read_text(encoding="utf-8"))
    for result in measurements.values():
        medians = np.median(result["runs_ms"], axis=1)
        np.testing.assert_allclose(medians, result["median_batch_ms"])
        assert result["max_error"] < 1e-9
        assert result["ratio"] == pytest.approx(medians[0] / medians[1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
