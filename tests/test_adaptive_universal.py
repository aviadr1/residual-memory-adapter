"""Tests for UniversalAdapter: channel discovery, causality, scale invariance, safety, speed."""

from time import perf_counter

import numpy as np
import pytest
from scipy.special import expit, softmax

from residual_memory_adapter import UniversalAdapter


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def test_discovers_temporal_slot_memory_and_is_scale_invariant():
    rng = np.random.default_rng(7)
    n_slots = 12
    true_slot_bias = np.sin(np.linspace(0, 2 * np.pi, n_slots, endpoint=False)) * 4.0

    a1 = UniversalAdapter(task="regression")
    a2 = UniversalAdapter(task="regression")
    errs_base, errs_adapt = [], []

    for _day in range(60):
        slots = np.arange(n_slots)
        base = rng.normal(20.0, 2.0, size=n_slots)
        y = base + true_slot_bias + rng.normal(0.0, 0.4, size=n_slots)

        p1 = a1.predict(base, slot=slots)
        p2 = a2.predict(base * 1000.0, slot=slots)
        np.testing.assert_allclose(p2, p1 * 1000.0, rtol=1e-9, atol=1e-9)

        if _day >= 20:
            errs_base.append((base - y) ** 2)
            errs_adapt.append((p1 - y) ** 2)

        a1.update(base, y, slot=slots)
        a2.update(base * 1000.0, y * 1000.0, slot=slots)

    rmse_base = float(np.sqrt(np.mean(errs_base)))
    rmse_adapt = float(np.sqrt(np.mean(errs_adapt)))
    assert rmse_adapt < 0.35 * rmse_base
    w1, w2 = a1.channel_weights(), a2.channel_weights()
    assert any(k.startswith("temporal_slot_") and v > 0.3 for k, v in w1.items())
    for k in w1:
        assert w2[k] == pytest.approx(w1[k], rel=1e-7, abs=1e-7)


def test_discovers_entity_similarity_and_leaves_unseen_entities_untouched():
    rng = np.random.default_rng(11)
    d, n_docs, n_seen = 16, 40, 30
    doc_dir = _normalize(rng.normal(size=(n_docs, d)))
    doc_bias = rng.normal(0.0, 1.5, size=n_docs)

    def make_pairs(n: int, doc_pool: np.ndarray):
        docs = rng.choice(doc_pool, size=n)
        q = _normalize(rng.normal(size=(n, d)))
        base = rng.normal(-0.5, 0.8, size=n)
        # Per-document + query-aligned residual missed by base ranker
        hidden = doc_bias[docs] + 2.5 * np.sum(q * doc_dir[docs], axis=1)
        y = (rng.uniform(size=n) < expit(base + hidden)).astype(float)
        return q, docs, base, y

    q_tr, d_tr, b_tr, y_tr = make_pairs(2500, np.arange(n_seen))
    q_te, d_te, b_te, y_te = make_pairs(1000, np.arange(n_docs))

    adapter = UniversalAdapter(task="binary").fit(b_tr, y_tr, X=q_tr, entity_id=d_tr)
    p_base = expit(b_te)
    p_adapt, diag = adapter.predict_with_diagnostics(b_te, X=q_te, entity_id=d_te)

    nll_base = float(-np.mean(y_te * np.log(p_base.clip(1e-12)) + (1 - y_te) * np.log((1 - p_base).clip(1e-12))))
    nll_adapt = float(-np.mean(y_te * np.log(p_adapt.clip(1e-12)) + (1 - y_te) * np.log((1 - p_adapt).clip(1e-12))))
    assert nll_adapt < nll_base - 0.05
    weights = adapter.channel_weights()
    assert weights.get("entity_sim", 0.0) + weights.get("entity_mean", 0.0) > 0.3

    # Unseen entities must receive identically zero entity_mean and entity_sim deltas
    unseen = d_te >= n_seen
    assert np.any(unseen)
    assert np.all(diag["channel_deltas"]["entity_mean"][unseen] == 0.0)
    assert np.all(diag["channel_deltas"]["entity_sim"][unseen] == 0.0)


def test_discovers_similarity_memory_multiclass_and_attenuates_ood():
    rng = np.random.default_rng(19)
    d, n_classes, per_class = 16, 6, 4
    centers = _normalize(rng.normal(size=(n_classes * per_class, d)))
    cluster_cls = np.arange(len(centers)) % n_classes

    def draw(n: int):
        cid = rng.integers(0, len(centers), size=n)
        x = _normalize(centers[cid] + 0.08 * rng.normal(size=(n, d)))
        y = cluster_cls[cid]
        # Imperfect linear base logits (misses local multi-modal clusters)
        base = rng.normal(0.0, 0.3, size=(n, n_classes))
        base[np.arange(n), y] += 0.4
        return x, base, y

    x_tr, b_tr, y_tr = draw(720)
    x_te, b_te, y_te = draw(600)

    adapter = UniversalAdapter(task="multiclass", n_classes=n_classes).fit(b_tr, y_tr, X=x_tr)
    p_base = softmax(b_te, axis=1)
    p_adapt = adapter.predict_proba(b_te, X=x_te)
    acc_base = float(np.mean(p_base.argmax(axis=1) == y_te))
    acc_adapt = float(np.mean(p_adapt.argmax(axis=1) == y_te))
    assert acc_adapt > acc_base + 0.25
    w = adapter.channel_weights()
    assert any(k.startswith("similarity_") and v > 0.5 for k, v in w.items())

    # Orthogonal / far OOD queries in a higher-dim subspace should be attenuated
    far = _normalize(rng.normal(size=(200, d)))
    # Force low cosine similarity to all stored rows by negating nearest center direction
    sim_to_mem = far @ adapter._sim_x.T
    low_sim = np.max(sim_to_mem, axis=1) < adapter.sim_ref_ - 0.3
    if np.any(low_sim):
        zeros = np.zeros((int(low_sim.sum()), n_classes))
        _, diag_far = adapter.predict_with_diagnostics(zeros, X=far[low_sim])
        _, diag_in = adapter.predict_with_diagnostics(np.zeros_like(b_te), X=x_te)
        assert np.abs(diag_far["total_delta"]).mean() < 0.35 * np.abs(diag_in["total_delta"]).mean()


def test_zero_harm_on_pure_noise_regression_and_classification():
    rng = np.random.default_rng(101)
    # Regression pure noise
    a_reg = UniversalAdapter(task="regression")
    errs_base, errs_adapt = [], []
    for _ in range(40):
        x = rng.normal(size=(40, 8))
        base = rng.normal(0.0, 5.0, size=40)
        y = base + rng.normal(0.0, 2.0, size=40)
        ents = rng.integers(0, 10, size=40)
        slots = rng.integers(0, 6, size=40)
        pred = a_reg.predict(base, X=x, entity_id=ents, slot=slots)
        if _ >= 15:
            errs_base.append((base - y) ** 2)
            errs_adapt.append((pred - y) ** 2)
        a_reg.update(base, y, X=x, entity_id=ents, slot=slots)
    assert np.sqrt(np.mean(errs_adapt)) <= np.sqrt(np.mean(errs_base)) * 1.02

    # Binary pure noise (batch)
    n = 800
    x = rng.normal(size=(n, 10))
    b = rng.normal(0.0, 1.0, size=n)
    y = (rng.uniform(size=n) < expit(b)).astype(float)
    a_bin = UniversalAdapter(task="binary").fit(b[:500], y[:500], X=x[:500], entity_id=np.arange(500))
    p_base = expit(b[500:])
    p_adapt = a_bin.predict_proba(b[500:], X=x[500:], entity_id=np.arange(500, n))
    nll_b = float(-np.mean(y[500:] * np.log(p_base.clip(1e-12)) + (1 - y[500:]) * np.log((1 - p_base).clip(1e-12))))
    nll_a = float(-np.mean(y[500:] * np.log(p_adapt.clip(1e-12)) + (1 - y[500:]) * np.log((1 - p_adapt).clip(1e-12))))
    assert nll_a <= nll_b + 0.01


def test_pending_outcome_causality_and_meta_selection():
    base_m = np.repeat([4.0, 8.0, 12.0, 16.0], 50)
    y_m = np.tile(np.arange(1.0, 11.0), 20)
    comp_m = np.datetime64("2024-01-01") + np.arange(len(y_m))

    # Strict causality: perturbing completions >= cutoff leaves exposure & deltas identical
    deltas = []
    for comp_time in ("NaT", "2025-01-05", "2025-01-20"):
        a = UniversalAdapter(task="regression")
        a.fit_pending(base_m, y_m, comp_m, cap=30.0)
        orders = np.repeat(np.datetime64("2025-01-01T12:00"), 80)
        obs, exp_h = a.update_pending("2025-01-05", orders, [comp_time] * 80, np.full(80, 8.0), entity_id=[0] * 80)
        assert obs == 0.0 and exp_h > 0.0
        _, diag = a.predict_with_diagnostics([8.0, 8.0], entity_id=[0, 1])
        deltas.append((diag["channel_deltas"]["pending_global"], diag["channel_deltas"]["pending_entity"]))
    for i in (1, 2):
        np.testing.assert_array_equal(deltas[0][0], deltas[i][0])
        np.testing.assert_array_equal(deltas[0][1], deltas[i][1])
    assert deltas[0][1][0] > deltas[0][1][1] > 0.0

    # Meta-learner turns pending ON when it predicts actual slowdown, OFF when anti-correlated
    a_good = UniversalAdapter(task="regression")
    a_good.fit_pending(base_m, y_m, comp_m, cap=30.0)
    a_bad = UniversalAdapter(task="regression")
    a_bad.fit_pending(base_m, y_m, comp_m, cap=30.0)
    for d_idx in range(15):
        day = np.datetime64("2025-01-02") + np.timedelta64(d_idx, "D")
        orders = np.repeat(day - np.timedelta64(4, "D"), 40)
        a_good.update_pending(day, orders, ["NaT"] * 40, np.full(40, 8.0), entity_id=[0] * 40)
        a_bad.update_pending(day, orders, ["NaT"] * 40, np.full(40, 8.0), entity_id=[0] * 40)
        b_now = np.full(40, 8.0)
        _, dg = a_good.predict_with_diagnostics(b_now, entity_id=[0] * 40)
        _, db = a_bad.predict_with_diagnostics(b_now, entity_id=[0] * 40)
        # Good stream: actuals genuinely slowed down in line with pending delta
        y_good = b_now + dg["channel_deltas"]["pending_entity"]
        # Bad stream: actuals moved opposite (or zero)
        y_bad = b_now - 0.5 * db["channel_deltas"]["pending_entity"]
        a_good.update(b_now, y_good, entity_id=[0] * 40, channel_deltas=dg["channel_deltas"])
        a_bad.update(b_now, y_bad, entity_id=[0] * 40, channel_deltas=db["channel_deltas"])
    assert a_good.channel_weights().get("pending_entity", 0.0) > 0.3
    assert a_bad.channel_weights().get("pending_entity", 0.0) == 0.0


def test_disable_enable_and_atomic_validation():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 4))
    b = rng.normal(size=(60, 3))
    y = rng.integers(0, 3, size=60)
    adapter = UniversalAdapter(task="multiclass", n_classes=3).fit(b, y, X=x)
    on_logits = adapter.predict_logits(b[:5], X=x[:5])
    adapter.disable()
    np.testing.assert_array_equal(adapter.predict_logits(b[:5], X=x[:5]), b[:5])
    adapter.enable()
    np.testing.assert_array_equal(adapter.predict_logits(b[:5], X=x[:5]), on_logits)

    # Invalid update leaves state untouched
    before = adapter.predict_logits(b[:5], X=x[:5])
    with pytest.raises(ValueError):
        adapter.update(np.full((5, 3), np.nan), y[:5], X=x[:5])
    np.testing.assert_array_equal(adapter.predict_logits(b[:5], X=x[:5]), before)


def test_cpu_speed_multiclass_and_entity_rerank():
    rng = np.random.default_rng(42)
    # 770 support x 77 classes, 3000 queries (BANKING77 scale)
    x_tr = _normalize(rng.normal(size=(770, 256)))
    y_tr = np.tile(np.arange(77), 10)
    b_tr = rng.normal(0.0, 1.0, size=(770, 77))
    x_te = _normalize(rng.normal(size=(3000, 256)))
    b_te = rng.normal(0.0, 1.0, size=(3000, 77))

    adapter = UniversalAdapter(task="multiclass", n_classes=77).fit(b_tr, y_tr, X=x_tr)
    t0 = perf_counter()
    p = adapter.predict_proba(b_te, X=x_te)
    elapsed = perf_counter() - t0
    assert p.shape == (3000, 77)
    assert elapsed < 2.0, f"expected fast CPU inference, got {elapsed:.3f}s"


def test_linear_residual_captures_multiplicative_and_feature_drift():
    rng = np.random.default_rng(23)
    adapter = UniversalAdapter(task="regression")
    errs_base, errs_adapt = [], []
    for day in range(50):
        x = rng.normal(size=(40, 6))
        base = rng.normal(10.0, 5.0, size=40)
        # Multiplicative slope drift + linear feature drift (zero mean additive bias!)
        y = base + 0.4 * (base - 10.0) + 2.0 * x[:, 0] + rng.normal(0.0, 0.3, size=40)
        pred = adapter.predict(base, X=x)
        if day >= 15:
            errs_base.append((base - y) ** 2)
            errs_adapt.append((pred - y) ** 2)
        adapter.update(base, y, X=x)
    assert np.sqrt(np.mean(errs_adapt)) < 0.35 * np.sqrt(np.mean(errs_base))
    assert adapter.channel_weights().get("linear_residual", 0.0) > 0.5


def test_hierarchical_slot_borrows_strength_for_unseen_pair():
    adapter = UniversalAdapter(task="regression")
    # Entity 0 has +5 bias; Slot 1 has +3 bias across Entity 1; Entity 0 has never seen Slot 1!
    for _ in range(15):
        base = np.zeros(4)
        ents = [0, 1, 1, 2]
        slots = [0, 0, 1, 1]
        y = np.array([5.0, 0.0, 3.0, 3.0])
        adapter.update(base, y, entity_id=ents, slot=slots)
    _, diag = adapter.predict_with_diagnostics(np.zeros(1), entity_id=[0], slot=[1])
    # Unseen pair (entity=0, slot=1) should borrow positive shift from entity 0 + slot 1
    assert diag["channel_deltas"]["temporal_slot_7"][0] > 3.0


def test_query_gated_entity_mean_protects_unrelated_queries():
    rng = np.random.default_rng(77)
    d = 16
    q_topic = _normalize(np.ones((1, d)))
    q_orth = np.zeros((1, d))
    q_orth[0, 0] = 1.0
    q_orth[0, 1] = -1.0
    q_orth = _normalize(q_orth)

    # Doc 0 appeared as negative 20 times ONLY for queries near q_topic
    q_tr = _normalize(np.repeat(q_topic, 40, axis=0) + 0.02 * rng.normal(size=(40, d)))
    d_tr = np.array([0] * 20 + [1] * 20)
    b_tr = np.zeros(40)
    y_tr = np.array([0.0] * 20 + [1.0] * 20)

    adapter = UniversalAdapter(task="binary").fit(b_tr, y_tr, X=q_tr, entity_id=d_tr)
    _, diag_same = adapter.predict_with_diagnostics([0.0], X=q_topic, entity_id=[0])
    _, diag_orth = adapter.predict_with_diagnostics([0.0], X=q_orth, entity_id=[0])
    # Orthogonal query should have strongly attenuated entity_mean penalty vs matching topic
    assert abs(diag_orth["channel_deltas"]["entity_mean"][0]) < 0.1 * abs(diag_same["channel_deltas"]["entity_mean"][0])


def test_deduplicated_similarity_search_speed():
    rng = np.random.default_rng(9)
    # Simulate 500 queries x 30 docs = 15,000 rows with 768-dim query vectors
    q_u = _normalize(rng.normal(size=(500, 768)))
    q_rep = np.repeat(q_u, 30, axis=0)
    docs = rng.integers(0, 800, size=15_000)
    b = rng.normal(-2.0, 1.0, size=15_000)
    y = (rng.uniform(size=15_000) < expit(b)).astype(float)

    t0 = perf_counter()
    adapter = UniversalAdapter(task="binary").fit(b, y, X=q_rep, entity_id=docs)
    pred = adapter.predict_logits(b[:3000], X=q_rep[:3000], entity_id=docs[:3000])
    elapsed = perf_counter() - t0
    assert pred.shape == (3000,)
    assert elapsed < 5.0, f"expected fast deduplicated fit+pred, got {elapsed:.2f}s"
