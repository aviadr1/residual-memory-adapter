"""UniversalAdapter quickstart across temporal, entity-reranking, and embedding tasks.

All data here is synthetic (fixed NumPy seeds, no downloads).

Run: python examples/universal_adapter_quickstart.py
"""

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import cross_val_predict

from residual_memory_adapter import UniversalAdapter


def _norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def temporal_forecasting(seed=0):
    rng = np.random.default_rng(seed)
    slot_bias = np.sin(np.linspace(0, 2 * np.pi, 12, endpoint=False)) * 3.0
    adapter = UniversalAdapter(task="regression")
    sq_base, sq_adapt = [], []
    for day in range(50):
        slots = np.arange(12)
        base = rng.normal(50.0, 5.0, size=12)
        y = base + slot_bias + rng.normal(0.0, 0.5, size=12)
        pred = adapter.predict(base, slot=slots)
        if day >= 20:
            sq_base.append((base - y) ** 2)
            sq_adapt.append((pred - y) ** 2)
        adapter.update(base, y, slot=slots)
    rmse_base = float(np.sqrt(np.mean(sq_base)))
    rmse_adapt = float(np.sqrt(np.mean(sq_adapt)))
    print(f"[UniversalAdapter temporal] RMSE {rmse_base:.3f} -> {rmse_adapt:.3f} | weights={adapter.channel_weights()}")
    assert rmse_adapt < rmse_base


def entity_reranking(seed=0):
    rng = np.random.default_rng(seed)
    d, n_docs, n_seen = 16, 40, 30
    doc_dir = _norm(rng.normal(size=(n_docs, d)))

    def make(n, pool):
        docs = rng.choice(pool, size=n)
        q = _norm(rng.normal(size=(n, d)))
        base = rng.normal(-0.5, 0.8, size=n)
        y = (rng.uniform(size=n) < expit(base + 2.5 * np.sum(q * doc_dir[docs], axis=1))).astype(float)
        return q, docs, base, y

    q_tr, d_tr, b_tr, y_tr = make(1500, np.arange(n_seen))
    q_te, d_te, b_te, y_te = make(600, np.arange(n_docs))
    adapter = UniversalAdapter(task="binary").fit(b_tr, y_tr, X=q_tr, entity_id=d_tr)
    ll_base = log_loss(y_te, expit(b_te))
    ll_adapt = log_loss(y_te, adapter.predict_proba(b_te, X=q_te, entity_id=d_te))
    print(f"[UniversalAdapter entity] log loss {ll_base:.4f} -> {ll_adapt:.4f} | weights={adapter.channel_weights()}")
    assert ll_adapt < ll_base


def embedding_classification(seed=0):
    rng = np.random.default_rng(seed)
    d, c = 16, 4
    centers = _norm(rng.normal(size=(c * 5, d)))
    cls = np.arange(len(centers)) % c

    def draw(n):
        idx = rng.integers(0, len(centers), size=n)
        return _norm(centers[idx] + 0.08 * rng.normal(size=(n, d))), cls[idx]

    x_tr, y_tr = draw(800)
    x_te, y_te = draw(600)
    clf = LogisticRegression(max_iter=1000).fit(x_tr, y_tr)
    oof = cross_val_predict(LogisticRegression(max_iter=1000), x_tr, y_tr, cv=5, method="decision_function")
    b_te = clf.decision_function(x_te)

    adapter = UniversalAdapter(task="multiclass", n_classes=c).fit(oof, y_tr, X=x_tr)
    ll_base = log_loss(y_te, clf.predict_proba(x_te))
    ll_adapt = log_loss(y_te, adapter.predict_proba(b_te, X=x_te))
    print(f"[UniversalAdapter similarity] log loss {ll_base:.4f} -> {ll_adapt:.4f} | weights={adapter.channel_weights()}")
    assert ll_adapt < ll_base

    adapter.disable()
    assert np.array_equal(adapter.predict_logits(b_te, X=x_te), b_te)
    print("[UniversalAdapter] disable() OK")


if __name__ == "__main__":
    temporal_forecasting()
    entity_reranking()
    embedding_classification()
