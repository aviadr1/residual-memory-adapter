"""Run the preregistered multi-year NYISO replication and write results."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import replication  # noqa: E402, RUF100
from scoring import ARMS, EXTENDED_YEARS, PRIMARY_YEARS, summarize, verdicts  # noqa: E402, RUF100

PROTOCOL = {
    "primary_years": list(PRIMARY_YEARS),
    "extended_years": list(EXTENDED_YEARS),
    "arms": list(ARMS),
    "bootstrap": {"draws": 10000, "block_days": 7, "seed": 42},
    "cpu_limit_ratio": 0.5,
    "noninferiority_margin_pct": -0.5,
}
CLAIMS = ("claim_1", "claim_1_tree_variant", "claim_2")


def _lf_sha256(path: Path) -> str:
    text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "scipy": str(scipy.__version__),
        "pandas": str(pd.__version__),
        "lightgbm": str(lgb.__version__),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }


def _run_delay(forecasts, actuals, delay_days: int):
    start = time.perf_counter()
    losses, cpu_components, fallback_dates = replication.replay(
        forecasts, actuals, delay_days=delay_days,
    )
    summary = summarize(losses, cpu_components)
    summary["fallback_dates"] = fallback_dates
    print(f"delay_{delay_days}: {time.perf_counter() - start:.2f}s", file=sys.stderr, flush=True)
    return losses, summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, help="Directory for cached NYISO archives.")
    parser.add_argument(
        "--output",
        default=str(HERE / "results"),
        help="Output directory for results files (default: STUDY/results).",
    )
    parser.add_argument(
        "--delay-days",
        type=int,
        choices=(0, 1),
        default=None,
        help="Run only one delay and print its summary JSON to stdout without writing files.",
    )
    args = parser.parse_args(argv)

    forecasts, actuals = replication.load_archives(Path(args.cache).expanduser())
    if args.delay_days is not None:
        _, summary = _run_delay(forecasts, actuals, args.delay_days)
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0

    losses_0, delay_0 = _run_delay(forecasts, actuals, 0)
    losses_1, delay_1 = _run_delay(forecasts, actuals, 1)

    v0 = verdicts(delay_0)
    v1 = verdicts(delay_1)
    results = {
        "protocol": PROTOCOL,
        "protocol_sha256": _lf_sha256(HERE / "protocol.md"),
        "sources_sha256": _lf_sha256(HERE / "sources.json"),
        "environment": _environment(),
        "delay_0": delay_0,
        "delay_1": delay_1,
        "verdicts": {
            "delay_0": v0,
            "delay_1": v1,
            "robust_to_delay": {c: v0[c]["status"] == v1[c]["status"] for c in CLAIMS},
        },
    }

    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    pd.concat([losses_0, losses_1], ignore_index=True).to_csv(
        output / "nyiso-multiyear-losses.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8",
        lineterminator="\n",
    )
    (output / "nyiso-multiyear-results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
