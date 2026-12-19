"""The scripts in examples/ run end to end and print their results."""

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.mark.parametrize(
    "script, expected",
    [
        ("lightgbm_quickstart.py", ["[LightGBM classification]", "[LightGBM regression]", "disable() OK"]),
        ("catboost_quickstart.py", ["[CatBoost classification]", "disable() OK"]),
        ("universal_adapter_quickstart.py", ["[UniversalAdapter temporal]", "[UniversalAdapter entity]", "[UniversalAdapter similarity]", "disable() OK"]),
    ],
)
def test_example_runs(script, expected):
    result = subprocess.run(
        [sys.executable, script], cwd=EXAMPLES, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for line in expected:
        assert line in result.stdout
