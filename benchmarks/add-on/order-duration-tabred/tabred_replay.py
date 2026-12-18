"""Score one saved fit per seed on TabReD, with separate static and delayed lanes."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

from catboost import CatBoostRegressor
import numpy as np
from threadpoolctl import threadpool_limits

from residual_memory_adapter import ResidualMemoryAdapter
from tabred_fit import BUDGETS, DIGESTS, SEEDS, load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from replay import BANKS  # noqa: E402

HOUR = np.timedelta64(1, "h")
DELAY = 24 * HOUR


def hourly(times, test):
    """Return only contiguous groups. Each cutoff is the start of an hour."""
    hour = times[test].astype("datetime64[h]")
    for idx in np.split(test, np.flatnonzero(hour[1:] != hour[:-1]) + 1):
        yield times[idx[0]].astype("datetime64[h]"), idx


def replay(adapter, x, y, times, groups, online):
    pending = deque()
    for cutoff, rows in groups:
        while pending and pending[0][0] <= cutoff:
            _, idx, expert = pending.popleft()
            adapter.update(x[idx], y[idx], t=idx, expert_preds=expert)
        p, diag = adapter.predict_with_diagnostics(x[rows], t=rows)
        if online:
            # Release the entire previous cohort only after its last event
            # plus 24 hours. Store the actual issuance-time expert forecasts.
            pending.append((times[rows[-1]] + DELAY, rows, diag["expert_preds"]))
        yield p, diag["base_pred"], diag["expert_preds"][:3]


def predict(model, data, seed, bank, online):
    x, y, times, train, val, test = data
    groups = list(hourly(times, test))
    if online:
        val = val[times[val] + DELAY <= groups[0][0]]
    warm = val[-8192:]
    if len(warm) != 8192:
        raise ValueError("Short calibration window")
    adapter = ResidualMemoryAdapter(
        model, x[train[-4096:]], task="regression", experts=BANKS[bank],
        window_size=1024, seed=seed)
    for rows in warm.reshape(-1, 256):
        adapter.update(x[rows], y[rows], t=rows)
    return replay(adapter, x, y, times, groups, online)


def measure(function):
    start, cpu = perf_counter(), process_time()
    value = function()
    return value, dict(seconds=perf_counter() - start, cpu_seconds=process_time() - cpu)


def score(root, data, size, seed):
    x, y, times, _, _, test = data
    stem = root / f"{size}-{seed}"
    model = CatBoostRegressor().load_model(str(stem.with_suffix(".cbm")))
    fit = json.loads(stem.with_suffix(".json").read_text())
    groups = list(hourly(times, test))
    bare, timing = measure(lambda: np.concatenate([
        model.predict(x[rows]) for _, rows in groups]))
    predictions = {"bare": bare}
    costs = {"fit": fit, "bare": timing}
    for lane in ("static", "delayed"):
        common = None
        for bank in ("global", "full"):
            key = f"{lane}_{bank}"
            stream, setup = measure(lambda: predict(model, data, seed, bank, lane == "delayed"))
            batches, elapsed = measure(lambda: list(stream))
            p, base, shared = zip(*batches, strict=True)
            np.testing.assert_array_equal(np.concatenate(base), bare)
            experts = np.concatenate(shared, axis=1)
            if common is not None:
                np.testing.assert_array_equal(common, experts)
            common = experts
            predictions[key] = np.concatenate(p)
            costs[key] = dict(setup=setup, replay=elapsed)

    days = times[test].astype("datetime64[D]")
    errors = {}
    for day in np.unique(days):
        mask = days == day
        errors[str(day)] = dict(n=int(mask.sum()), sse={
            arm: float(np.square(p[mask] - y[test[mask]]).sum())
            for arm, p in predictions.items()})
    return dict(dataset=root.name, size=size, seed=seed, costs=costs, days=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--tasks", nargs="+", choices=DIGESTS, default=list(DIGESTS))
    parser.add_argument("--sizes", nargs="+", choices=BUDGETS, default=list(BUDGETS))
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.tasks:
            root = args.cache / name
            data = load(root)
            for seed in args.seeds:
                for size in args.sizes:
                    result = score(root, data, size, seed)
                    path = root / f"score-{size}-{seed}.json"
                    path.write_text(json.dumps(result, indent=2, allow_nan=False))
                    print(path.name, name, result["costs"], flush=True)
