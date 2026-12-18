"""Pieces the forecast replays share: seeds, expert banks, the tree fit and the paired bootstrap."""
import lightgbm as lgb
import numpy as np

from residual_memory_adapter.online import DEFAULT_EXPERTS

SEEDS = (42, 43, 44)
BANKS = {
    "full": DEFAULT_EXPERTS,
    "global": tuple(e for e in DEFAULT_EXPERTS if e.kind in {"frozen", "global"}),
    "small": tuple(e for e in DEFAULT_EXPERTS
                   if e.name in {"frozen_base", "global_fast", "local_fast_tree"}),
}


def fit(x, y, seed):
    params = dict(objective="regression", learning_rate=0.05, num_leaves=15,
                  feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1,
                  seed=seed, num_threads=1, deterministic=True, force_col_wise=True,
                  verbosity=-1)
    return lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=100)


def paired_interval(control, full, *, block=10, draws=10_000, squared=True):
    """Sample consecutive forecast batches, with the same paths in both arms."""
    n = len(control)
    starts = np.random.default_rng(42).integers(n, size=(draws, (n + block - 1) // block))
    indices = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    ratio = full[indices].sum(axis=1) / control[indices].sum(axis=1)
    gain = 100 * (1 - (np.sqrt(ratio) if squared else ratio))
    return np.quantile(gain, [0.025, 0.975]).tolist()
