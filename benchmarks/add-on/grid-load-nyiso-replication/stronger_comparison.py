"""Post-hoc test against the best observed monthly tree. No change to the locked verdict."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CANDIDATE = "frozen_tree_plus_13"
CONTROL = "monthly_tree_with_13_features"


def compute():
    data = json.loads(
        (RESULTS / "nyiso-multiyear-results.json").read_text(encoding="utf-8")
    )
    scope = data["delay_0"]["pooled_2022_2024"]
    cpu = scope["cpu_seconds"]
    out = {
        "cpu_saving_pct": 100 * (1 - cpu[CANDIDATE] / cpu[CONTROL]),
        "saving_vs_monthly_pct": 100 * (1 - cpu[CANDIDATE] / cpu["monthly_tree"]),
    }
    for key, prefix in [("main", ""), ("audit", "audit-")]:
        loss = pd.read_csv(RESULTS / f"nyiso-multiyear-{prefix}losses.csv.gz")
        rows = loss[
            (loss.delay_days == 0) & loss.date.between("2022-01-01", "2024-12-31")
        ]
        paired = rows.pivot(index="date", columns="arm", values="sae")[
            [CANDIDATE, CONTROL]
        ]
        assert len(paired) == 1096 and np.isfinite(paired.to_numpy()).all()
        values = paired.to_numpy()
        n = len(values)
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(50):
            starts = rng.integers(n, size=(200, (n + 6) // 7, 1))
            ix = (starts + np.arange(7)).reshape(200, -1)[:, :n] % n
            a, b = values[ix].sum(axis=1).T
            draws.extend(100 * (a / b - 1))
        a, b = values.sum(axis=0)
        out[key] = {
            "excess_mae_pct": float(100 * (a / b - 1)),
            "ci95_pct": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2))
