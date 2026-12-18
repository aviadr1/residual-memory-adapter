"""Hand-computed unit tests for sota_core constants, query splits, and metrics."""

import copy
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sota_core  # noqa: E402


def test_constants_and_comparison_key():
    assert sota_core.K == 30
    assert sota_core.ARMS == (
        "bge",
        "minilm",
        "sota",
        "logistic",
        "logistic_ridge",
        "logistic_knn",
        "logistic_doc_lookup",
        "logistic_pair",
        "logistic_fast",
        "logistic_hybrid",
        "sota_cal",
        "sota_cal_ridge",
        "sota_cal_knn",
        "sota_cal_doc_lookup",
        "sota_cal_pair",
        "sota_cal_fast",
        "sota_cal_hybrid",
    )
    assert len(sota_core.ARMS) == 17

    expected_comparisons = []
    for base in ("logistic", "sota_cal"):
        expected_comparisons.extend(
            [
                (f"{base}_ridge", base),
                (f"{base}_knn", base),
                (f"{base}_doc_lookup", base),
                (f"{base}_pair", base),
                (f"{base}_fast", base),
                (f"{base}_hybrid", base),
                (f"{base}_fast", f"{base}_ridge"),
                (f"{base}_fast", f"{base}_knn"),
                (f"{base}_fast", f"{base}_doc_lookup"),
                (f"{base}_hybrid", f"{base}_fast"),
                (f"{base}_hybrid", f"{base}_pair"),
            ]
        )
    expected_comparisons.extend(
        [
            ("logistic", "bge"),
            ("sota", "minilm"),
            ("sota_cal", "sota"),
            ("logistic_fast", "minilm"),
            ("logistic_fast", "sota"),
            ("logistic_fast", "sota_cal"),
            ("sota_cal_fast", "logistic_fast"),
        ]
    )
    assert len(expected_comparisons) == 29
    assert sota_core.COMPARISONS == tuple(expected_comparisons)
    for a, b in sota_core.COMPARISONS:
        assert a in sota_core.ARMS
        assert b in sota_core.ARMS

    assert sota_core.ALPHAS == (0.25, 0.5, 1.0, 2.0)
    assert sota_core.BETAS == (5.0, 10.0, 20.0, 40.0)
    assert sota_core.TAUS == (-1.0, 0.6, 0.7, 0.8, 0.85, 0.9)
    assert sota_core.LAMBDA == 0.5
    assert sota_core.RIDGE_C == (0.001, 0.01, 0.1)
    assert sota_core.BOOT_DRAWS == 10000
    assert sota_core.BOOT_SEED == 42
    assert sota_core.GUARD_DRAWS == 2000
    assert sota_core.GUARD_SEED == 7
    assert sota_core.HARM_TOLERANCE == 0.002
    assert sota_core.MIN_SPEEDUP == 50.0
    assert sota_core.SOTA_RATIO == 0.99
    assert sota_core.DATASETS == ("nfcorpus", "scifact", "fiqa")
    assert (
        sota_core.comparison_key("sota_cal_fast", "sota_cal")
        == "sota_cal_fast__minus__sota_cal"
    )


def test_normalize_text():
    assert sota_core.normalize_text("  Hello,\tWORLD!\n  Foo   bar ") == "hello, world! foo bar"
    assert sota_core.normalize_text("Straße  TEST") == "strasse test"
    assert sota_core.normalize_text(" \t\r\n ") == ""


def test_split_queries_dedup_duplicates_and_immutability():
    queries = {
        "te2": "  Shared   With   All ",
        "te1": "shared\twith\nall",
        "te0": "Unique Test",
        "dv2": "SHARED WITH ALL",
        "dv1": "Dev   Only  Dup",
        "dv0": "dev only dup",
        "tr3": "shared with all",
        "tr2": "DEV ONLY DUP",
        "tr1": "Train  Dup",
        "tr0": "train dup",
    }
    parts = {
        "train": {"tr3", "tr2", "tr1", "tr0"},
        "dev": {"dv2", "dv1", "dv0"},
        "test": {"te2", "te1", "te0"},
    }
    queries_before = copy.deepcopy(queries)
    parts_before = copy.deepcopy(parts)

    out = sota_core.split_queries(queries, parts)

    assert out == {
        "test": ["te0", "te1", "te2"],
        "dev": ["dv0", "dv1"],
        "train": ["tr0", "tr1"],
    }
    assert queries == queries_before
    assert parts == parts_before


def test_split_queries_hash_carve_when_dev_missing():
    carved_texts = []
    kept_texts = []
    i = 0
    while len(carved_texts) < 2 or len(kept_texts) < 2:
        candidate = f"Synthetic Query {i}"
        norm = sota_core.normalize_text(candidate)
        bucket = int(hashlib.sha256(norm.encode("utf-8")).hexdigest(), 16) % 5
        if bucket == 0 and len(carved_texts) < 2:
            carved_texts.append(candidate)
        elif bucket != 0 and len(kept_texts) < 2:
            kept_texts.append(candidate)
        i += 1

    queries = {
        "te_overlap": carved_texts[0].upper(),
        "te_unique": "Test Exclusive Query",
        "tr_carve_leaked": f"  {carved_texts[0]}  ",
        "tr_carve_b": carved_texts[1],
        "tr_carve_a": carved_texts[1].lower(),
        "tr_keep_b": kept_texts[0],
        "tr_keep_a": f"\t{kept_texts[0]}\n",
        "tr_keep_c": kept_texts[1],
    }
    parts = {
        "train": {
            "tr_carve_leaked",
            "tr_carve_b",
            "tr_carve_a",
            "tr_keep_b",
            "tr_keep_a",
            "tr_keep_c",
        },
        "test": {"te_overlap", "te_unique"},
    }
    queries_before = copy.deepcopy(queries)
    parts_before = copy.deepcopy(parts)

    out = sota_core.split_queries(queries, parts)

    assert out == {
        "test": ["te_overlap", "te_unique"],
        "dev": ["tr_carve_a", "tr_carve_b"],
        "train": ["tr_keep_a", "tr_keep_b", "tr_keep_c"],
    }
    assert "dev" not in parts
    assert queries == queries_before
    assert parts == parts_before


def test_judgments_and_ndcg_hand_computed():
    # Query q0: k=4 (< 10), doc 99 (grade 2) is unretrieved, tied scores keep column order.
    # Query q1: no positive judgments (explicit grade 0 only) -> ideal == 0 -> ndcg == 0.0.
    qids = ["q0", "q1"]
    ids = np.array([[10, 20, 30, 40], [10, 20, 30, 40]], dtype=np.int64)
    rels = {
        "q0": {10: 1, 20: 3, 99: 2, 77: 0},
        "q1": {10: 0},
    }
    gains, ideal = sota_core.judgments(qids, ids, rels)

    assert gains.dtype == np.float64
    assert ideal.dtype == np.float64
    np.testing.assert_array_equal(gains, np.array([[1.0, 3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))

    expected_ideal_q0 = 3.0 / math.log2(2) + 2.0 / math.log2(3) + 1.0 / math.log2(4)
    np.testing.assert_allclose(ideal, np.array([expected_ideal_q0, 0.0]), rtol=0.0, atol=1e-15)

    # Scores tie at 5.0 across cols 0, 1, 2 while col 3 has 9.0 -> stable order [3, 0, 1, 2].
    scores = np.array([[5.0, 5.0, 5.0, 9.0], [1.0, 2.0, 3.0, 4.0]], dtype=np.float64)
    expected_dcg_q0 = 0.0 / math.log2(2) + 1.0 / math.log2(3) + 3.0 / math.log2(4)
    ndcg = sota_core.ndcg_at_10(scores, gains, ideal)
    assert ndcg.shape == (2,)
    assert ndcg.dtype == np.float64
    np.testing.assert_allclose(
        ndcg,
        np.array([expected_dcg_q0 / expected_ideal_q0, 0.0]),
        rtol=0.0,
        atol=1e-15,
    )


def test_ndcg_at_10_cutoff_beyond_rank_10():
    # k=12 (> 10) with 11 judged positives: only top 10 enter ideal and DCG@10.
    qids = ["q_long"]
    ids = np.arange(12, dtype=np.int64).reshape(1, 12)
    rels = {"q_long": {d: 1 for d in range(11)}}
    gains, ideal = sota_core.judgments(qids, ids, rels)

    expected_top10_sum = sum(1.0 / math.log2(r + 1) for r in range(1, 11))
    np.testing.assert_allclose(ideal, np.array([expected_top10_sum]), rtol=0.0, atol=1e-15)

    # Put the single non-relevant doc (doc 11) first, pushing the 10th & 11th positives to ranks 11-12.
    scores = np.array([[10.0 - i for i in range(11)] + [100.0]], dtype=np.float64)
    expected_dcg = sum(1.0 / math.log2(r + 1) for r in range(2, 11))
    ndcg = sota_core.ndcg_at_10(scores, gains, ideal)
    np.testing.assert_allclose(
        ndcg,
        np.array([expected_dcg / expected_top10_sum]),
        rtol=0.0,
        atol=1e-15,
    )


def test_judgments_and_ndcg_value_errors():
    with pytest.raises(ValueError):
        sota_core.judgments(["q0"], np.array([1, 2, 3]), {"q0": {1: 1}})
    with pytest.raises(ValueError):
        sota_core.judgments(["q0", "q1"], np.array([[1, 2]]), {"q0": {1: 1}, "q1": {2: 1}})

    gains = np.array([[1.0, 0.0]])
    ideal = np.array([1.0])
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            sota_core.ndcg_at_10(np.array([[1.0, bad]]), gains, ideal)
    with pytest.raises(ValueError):
        sota_core.ndcg_at_10(np.array([1.0, 0.5]), gains, ideal)
    with pytest.raises(ValueError):
        sota_core.ndcg_at_10(np.array([[1.0, 0.5]]), np.array([[1.0]]), ideal)
    with pytest.raises(ValueError):
        sota_core.ndcg_at_10(np.array([[1.0, 0.5]]), gains, np.array([1.0, 1.0]))


def test_paired_bootstrap_determinism_types_and_errors():
    delta = np.array([0.4, -0.1, 0.0, 0.3, -0.2], dtype=np.float64)
    res1 = sota_core.paired_bootstrap(delta, draws=500, seed=19)
    res2 = sota_core.paired_bootstrap(delta.tolist(), draws=500, seed=19)
    assert res1 == res2

    idx = np.random.default_rng(19).integers(5, size=(500, 5))
    lo, hi = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5])
    assert math.isclose(res1["mean"], 0.08, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(res1["lo"], float(lo), rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(res1["hi"], float(hi), rel_tol=0.0, abs_tol=1e-15)
    assert res1["wins"] == 2
    assert res1["losses"] == 2

    for key in ("mean", "lo", "hi"):
        assert type(res1[key]) is float
    for key in ("wins", "losses"):
        assert type(res1[key]) is int

    const = sota_core.paired_bootstrap([0.25, 0.25, 0.25], draws=100, seed=7)
    assert const == {"mean": 0.25, "lo": 0.25, "hi": 0.25, "wins": 3, "losses": 0}

    with pytest.raises(ValueError):
        sota_core.paired_bootstrap([])
    with pytest.raises(ValueError):
        sota_core.paired_bootstrap(np.array([], dtype=np.float64))


def test_seen_mask_hand_computed():
    rels = {
        "tr0": {10: 2, 20: 0},
        "tr1": {30: 1},
        "te_seen": {30: 1, 99: 2},
        "te_train_zero_only": {20: 1},
        "te_test_zero_only": {10: 0},
        "te_disjoint": {40: 3},
    }
    mask = sota_core.seen_mask(
        ["te_seen", "te_train_zero_only", "te_test_zero_only", "te_disjoint", "te_unjudged"],
        ["tr0", "tr1"],
        rels,
    )
    assert mask.dtype == np.dtype(bool)
    np.testing.assert_array_equal(mask, np.array([True, False, False, False, False]))

    empty_train = sota_core.seen_mask(["te_seen"], [], rels)
    np.testing.assert_array_equal(empty_train, np.array([False]))

    empty_test = sota_core.seen_mask([], ["tr0"], rels)
    assert empty_test.dtype == np.dtype(bool)
    assert empty_test.shape == (0,)


def test_base_and_sota_features():
    dense = np.array([[0.9, 0.7, 0.5, 0.1], [0.5, 0.5, 0.5, 0.5]], dtype=np.float64)
    bm25 = np.array([[4.0, 2.0, 2.0, 0.0], [1.0, 3.0, 2.0, 0.0]], dtype=np.float64)
    ce = np.array([[1.0, 5.0, 5.0, 2.0], [3.0, 3.0, 3.0, 3.0]], dtype=np.float64)

    bf = sota_core.base_features(dense, bm25)
    assert bf.shape == (8, 6)
    np.testing.assert_allclose(bf[:4, 0], dense[0])
    np.testing.assert_allclose(bf[:4, 1], bm25[0])
    np.testing.assert_allclose(bf[:4, 4], np.log([1, 2, 3, 4]))
    np.testing.assert_allclose(bf[:4, 5], dense[0, 0] - dense[0])
    # Constant dense row -> zscore is 0.0 (std floored at 1e-8).
    np.testing.assert_allclose(bf[4:, 2], np.zeros(4))

    sf = sota_core.sota_features(dense, bm25, ce)
    assert sf.shape == (8, 10)
    np.testing.assert_array_equal(sf[:, :6], bf)
    np.testing.assert_allclose(sf[:4, 6], ce[0])
    # Row 0 ce=[1, 5, 5, 2]: stable descending order is cols [1, 2, 3, 0] -> 1-based ranks [4, 1, 2, 3].
    np.testing.assert_allclose(sf[:4, 8], np.log([4.0, 1.0, 2.0, 3.0]))
    np.testing.assert_allclose(sf[:4, 9], np.array([4.0, 0.0, 0.0, 3.0]))
    # Row 1 ce ties all equal -> dense order ranks [1, 2, 3, 4], best-minus-own all 0.
    np.testing.assert_allclose(sf[4:, 8], np.log([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_allclose(sf[4:, 9], np.zeros(4))

    with pytest.raises(ValueError):
        sota_core.base_features(dense, bm25[:, :2])
    with pytest.raises(ValueError):
        sota_core.sota_features(dense, bm25, ce[:, :2])


def test_fit_head_and_errors():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((20, 6))
    y = (x[:, 0] > 0).astype(int)
    head = sota_core.fit_head(x, y)
    m = head.decision_function(x)
    assert m.shape == (20,)
    assert np.isfinite(m).all()

    with pytest.raises(ValueError):
        sota_core.fit_head(x, np.zeros(20, dtype=int))
    with pytest.raises(ValueError):
        sota_core.fit_head(x, np.ones(20, dtype=int))
    with pytest.raises(ValueError):
        sota_core.fit_head(x, y[:10])


def test_doc_memory_exact_unseen_zero_and_row_independence():
    # Two train queries, k=2, n_docs=5. Doc 0 appears in both; doc 1 in q0; doc 2 in q1; docs 3,4 unseen.
    train_ids = np.array([[0, 1], [0, 2]], dtype=np.int64)
    train_qvec = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    y = np.array([1, 0, 0, 1], dtype=np.int64)
    margin = np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float64)

    mem = sota_core.DocMemory(train_ids, train_qvec, y, margin, n_docs=5)
    assert isinstance(mem.nbytes, int) and mem.nbytes > 0

    eval_ids = np.array([[0, 3, 2], [1, 4, 0]], dtype=np.int64)
    eval_qvec = np.array([[1.0, 0.0], [0.6, 0.8]], dtype=np.float64)
    beta, tau = 10.0, 0.5
    got = mem.correction(eval_ids, eval_qvec, beta=beta, tau=tau)
    assert got.dtype == np.float64
    assert got.shape == (2, 3)

    # Hand-compute row 0:
    # doc 0: train row 0 (q0, sim=1.0 >= 0.5, w=1.0), train row 2 (q1, sim=0.0 < 0.5 -> excluded)
    p0 = 1.0 / (1.0 + math.exp(-0.0))
    e0, h0 = 1.0 - p0, p0 * (1.0 - p0)
    exp_00 = e0 / (sota_core.LAMBDA + h0)
    assert math.isclose(got[0, 0], exp_00, rel_tol=0.0, abs_tol=1e-14)
    # doc 3: unseen -> exact 0.0
    assert got[0, 1] == 0.0 and math.copysign(1.0, got[0, 1]) == 1.0
    # doc 2: train row 3 (q1, sim=0.0 < 0.5) -> all below tau -> exact 0.0
    assert got[0, 2] == 0.0 and math.copysign(1.0, got[0, 2]) == 1.0

    # Hand-compute row 1, col 2 (doc 0, eval_q=[0.6, 0.8]):
    # sim with q0 = 0.6 >= 0.5, sim with q1 = 0.8 >= 0.5
    p2 = 1.0 / (1.0 + math.exp(0.5))
    e2, h2 = 0.0 - p2, p2 * (1.0 - p2)
    w0 = math.exp(beta * (0.6 - 1.0))
    w2 = math.exp(beta * (0.8 - 1.0))
    exp_12 = (w0 * e0 + w2 * e2) / (sota_core.LAMBDA + w0 * h0 + w2 * h2)
    assert math.isclose(got[1, 2], exp_12, rel_tol=0.0, abs_tol=1e-14)
    # doc 4 unseen -> exact 0.0
    assert got[1, 1] == 0.0

    # Row independence and determinism
    row1_only = mem.correction(eval_ids[1:2], eval_qvec[1:2], beta=beta, tau=tau)
    np.testing.assert_allclose(row1_only[0], got[1], rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(got, mem.correction(eval_ids, eval_qvec, beta=beta, tau=tau))

    # Validation errors
    with pytest.raises(ValueError):
        sota_core.DocMemory(np.array([[-1, 0]]), train_qvec[:1], y[:2], margin[:2], n_docs=5)
    with pytest.raises(ValueError):
        sota_core.DocMemory(np.array([[0, 5]]), train_qvec[:1], y[:2], margin[:2], n_docs=5)
    with pytest.raises(ValueError):
        sota_core.DocMemory(train_ids, train_qvec, np.array([0, 1, 2, 0]), margin, n_docs=5)
    with pytest.raises(ValueError):
        sota_core.DocMemory(train_ids, train_qvec[:1], y, margin, n_docs=5)
    with pytest.raises(ValueError):
        mem.correction(np.array([[0, 5]]), eval_qvec[:1], beta=10.0, tau=0.5)


def test_query_gate():
    tr = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    ev = np.array([[0.8, 0.6], [0.5, 0.5], [-1.0, 0.0]], dtype=np.float64)
    gate = sota_core.query_gate(ev, tr, tau=0.8)
    assert gate.dtype == np.dtype(bool)
    np.testing.assert_array_equal(gate, np.array([True, False, False]))
    assert sota_core.query_gate(ev[:0], tr, tau=0.5).shape == (0,)
    with pytest.raises(ValueError):
        sota_core.query_gate(ev, np.ones((2, 3)), tau=0.5)


def test_pair_terms():
    rng = np.random.default_rng(3)
    dvec = rng.standard_normal((15, 4)).astype(np.float32)
    dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)
    tr_q = rng.standard_normal((6, 4)).astype(np.float32)
    tr_q /= np.linalg.norm(tr_q, axis=1, keepdims=True)
    ev_q = rng.standard_normal((3, 4)).astype(np.float32)
    ev_q /= np.linalg.norm(ev_q, axis=1, keepdims=True)
    tr_ids = rng.integers(0, 15, size=(6, 4), dtype=np.int64)
    ev_ids = rng.integers(0, 15, size=(3, 4), dtype=np.int64)
    y = rng.integers(0, 2, size=24, dtype=np.int64)
    m_tr = rng.standard_normal(24).astype(np.float64)
    m_ev = rng.standard_normal((3, 4)).astype(np.float64)

    res, knn = sota_core.pair_terms(
        {"ids": tr_ids, "qvec": tr_q}, y, m_tr, {"ids": ev_ids, "qvec": ev_q}, m_ev, dvec
    )
    assert res.shape == (3, 4) and knn.shape == (3, 4)
    assert res.dtype == np.float64 and knn.dtype == np.float64
    assert np.isfinite(res).all() and np.isfinite(knn).all()


def test_select_config_ties_and_guard():
    # 4 queries, k=2; col 0 is relevant, col 1 is irrelevant.
    gains = np.tile([1.0, 0.0], (4, 1))
    ideal = np.ones(4, dtype=np.float64)
    # Base ranks col 1 above col 0 on all 4 queries (ndcg=1/log2(3) ~ 0.631).
    base = np.tile([0.0, 1.0], (4, 1))
    # Two candidates that both flip all 4 queries to perfect ndcg=1.0 (tie -> first must win).
    c1 = np.tile([2.0, 1.0], (4, 1))
    c2 = np.tile([3.0, 1.0], (4, 1))
    # Candidate that matches base (zero gain -> guard should reject).
    c_same = base.copy()

    sel = sota_core.select_config(
        [({"name": "same"}, c_same), ({"name": "first_best"}, c1), ({"name": "second_best"}, c2)],
        base,
        gains,
        ideal,
        guard=True,
    )
    assert sel["index"] == 1
    assert sel["params"] == {"name": "first_best"}
    assert sel["active"] is True
    assert sel["dev_best"] > sel["dev_base"]
    assert sel["dev_delta"]["lo"] > 0.0

    # Zero-gain candidate: guard=True -> active False; guard=False -> active True.
    sel_guarded = sota_core.select_config(
        [({"s": 0.0}, c_same)], base, gains, ideal, guard=True
    )
    assert sel_guarded["active"] is False
    assert sel_guarded["dev_delta"]["mean"] == 0.0

    sel_unguarded = sota_core.select_config(
        [({"s": 0.0}, c_same)], base, gains, ideal, guard=False
    )
    assert sel_unguarded["active"] is True
    assert set(sel_unguarded["dev_delta"].keys()) == {"mean", "lo", "hi"}

    with pytest.raises(ValueError):
        sota_core.select_config([], base, gains, ideal, guard=True)


def test_win_a_truth_table():
    pos = {"mean": 0.02, "lo": 0.01, "hi": 0.03, "wins": 10, "losses": 0}
    zero = {"mean": 0.0, "lo": -0.01, "hi": 0.01, "wins": 5, "losses": 5}
    neg_sig = {"mean": -0.02, "lo": -0.03, "hi": -0.01, "wins": 0, "losses": 10}
    unseen_harm = {"mean": -0.003, "lo": -0.01, "hi": 0.002, "wins": 2, "losses": 8}
    unseen_ok = {"mean": -0.002, "lo": -0.005, "hi": 0.001, "wins": 3, "losses": 7}

    # Harm via hi < 0
    r = sota_core.win_a(neg_sig, pos, zero)
    assert r["status"] == "harm" and r["pass"] is False and r["scope"] is None

    # Harm via unseen_drop > HARM_TOLERANCE overrides lo > 0
    r = sota_core.win_a(pos, pos, unseen_harm)
    assert r["status"] == "harm" and r["unseen_harm_ok"] is False and r["pass"] is False and r["scope"] is None

    # Boundary unseen_drop == HARM_TOLERANCE is ok -> win, seen_only
    r = sota_core.win_a(pos, pos, unseen_ok)
    assert r["unseen_harm_ok"] is True and r["status"] == "win" and r["pass"] is True and r["scope"] == "seen_only"

    # no_gain_no_harm
    r = sota_core.win_a(zero, zero, zero)
    assert r["status"] == "no_gain_no_harm" and r["pass"] is False and r["scope"] is None

    # All win scopes including empty groups (NFCorpus: unseen=None; FiQA: seen=None)
    assert sota_core.win_a(pos, pos, pos)["scope"] == "seen_and_unseen"
    r_nf = sota_core.win_a(pos, pos, None)
    assert r_nf["scope"] == "seen_only_unseen_untested"
    assert r_nf["unseen_drop"] is None and r_nf["unseen_harm_ok"] is None and r_nf["unseen_gain_significant"] is None
    r_fiqa = sota_core.win_a(pos, None, pos)
    assert r_fiqa["scope"] == "unseen_only" and r_fiqa["seen_gain_significant"] is None
    assert sota_core.win_a(pos, zero, pos)["scope"] == "unseen_only"
    assert sota_core.win_a(pos, zero, zero)["scope"] == "mixed"


def test_win_b_truth_table():
    fast_ms = {
        "minilm_gpu": 100.0,
        "sota_gpu": 200.0,
        "logistic_cpu": 1.0,
        "logistic_fast_cpu": 1.5,
    }
    slow_ms = {
        "minilm_gpu": 10.0,
        "sota_gpu": 20.0,
        "logistic_cpu": 1.0,
        "logistic_fast_cpu": 1.5,
    }
    sig_gain = {"mean": 0.03, "lo": 0.01, "hi": 0.05, "wins": 8, "losses": 2}
    ns_gain = {"mean": 0.01, "lo": -0.01, "hi": 0.03, "wins": 6, "losses": 4}

    # 1. head_alone_passes vs minilm, addon_needed vs sota
    ndcg = {"logistic": 0.50, "logistic_fast": 0.60, "minilm": 0.45, "sota": 0.60}
    groups = {"seen": ndcg, "unseen": ndcg}
    out = sota_core.win_b(ndcg, groups, fast_ms, sig_gain)
    assert "pass" not in out
    assert out["vs_minilm"]["status"] == "head_alone_passes"
    assert out["vs_minilm"]["pipeline_pass"] is True and out["vs_minilm"]["addon_pass"] is False
    assert out["vs_sota"]["status"] == "addon_needed"
    assert out["vs_sota"]["pipeline_pass"] is True and out["vs_sota"]["addon_pass"] is True
    assert out["pipeline_pass"] is True and out["addon_pass"] is True

    # 2. not_attributable when addon_gain is not significant
    out_na = sota_core.win_b(ndcg, groups, fast_ms, ns_gain)
    assert out_na["vs_sota"]["status"] == "not_attributable"
    assert out_na["vs_sota"]["pipeline_pass"] is True and out_na["vs_sota"]["addon_pass"] is False
    assert out_na["addon_pass"] is False

    # 3. seen_only when seen passes but unseen fails
    groups_so = {
        "seen": {"logistic": 0.40, "logistic_fast": 0.60, "minilm": 0.50, "sota": 0.60},
        "unseen": {"logistic": 0.40, "logistic_fast": 0.40, "minilm": 0.50, "sota": 0.60},
    }
    out_so = sota_core.win_b(
        {"logistic": 0.40, "logistic_fast": 0.50, "minilm": 0.50, "sota": 0.60},
        groups_so,
        fast_ms,
        sig_gain,
    )
    assert out_so["vs_minilm"]["status"] == "seen_only"
    assert out_so["vs_minilm"]["pipeline_pass"] is False and out_so["vs_minilm"]["addon_pass"] is False

    # 4. fails when speed_ok is False
    out_slow = sota_core.win_b(ndcg, groups, slow_ms, sig_gain)
    assert out_slow["vs_minilm"]["status"] == "fails"
    assert out_slow["vs_sota"]["status"] == "fails"
    assert out_slow["pipeline_pass"] is False and out_slow["addon_pass"] is False

    # 5. Empty unseen group (NFCorpus-like) & empty seen group (FiQA-like)
    out_nf = sota_core.win_b(ndcg, {"seen": ndcg, "unseen": None}, fast_ms, sig_gain)
    assert out_nf["vs_sota"]["with_addon"]["quality_unseen"] is None
    assert out_nf["vs_sota"]["status"] == "addon_needed"

    out_fiqa = sota_core.win_b(ndcg, {"seen": None, "unseen": ndcg}, fast_ms, sig_gain)
    assert out_fiqa["vs_sota"]["with_addon"]["quality_seen"] is None
    assert out_fiqa["vs_sota"]["with_addon"]["seen_ok"] is False

    # 6. per_query_ms=None -> speed & verdict fields are None, quality fields filled
    out_none = sota_core.win_b(ndcg, groups, None, sig_gain)
    assert out_none["pipeline_pass"] is None and out_none["addon_pass"] is None
    for comp in ("vs_minilm", "vs_sota"):
        assert out_none[comp]["status"] is None
        assert out_none[comp]["pipeline_pass"] is None
        assert out_none[comp]["addon_pass"] is None
        for arm_k in ("head_alone", "with_addon"):
            blk = out_none[comp][arm_k]
            assert isinstance(blk["quality_all"], bool)
            assert blk["speedup_gpu"] is None and blk["speed_ok"] is None
            assert blk["general_ok"] is None and blk["seen_ok"] is None


def test_signals_hand_computed():
    # 4 queries, k=12 so top-10 rescue/loss and beyond_cross_encoder are exercised.
    n, k = 4, 12
    base = np.tile(np.linspace(12.0, 1.0, k), (n, 1))
    gains = np.zeros((n, k), dtype=np.float64)
    # q0: relevant doc at col 11 (outside base top-10); positive correction rescues it.
    gains[0, 11] = 1.0
    # q1: relevant doc at col 9 (inside base top-10); negative correction loses it.
    gains[1, 9] = 1.0
    # q2, q3: relevant doc at col 0; no change.
    gains[2, 0] = 1.0
    gains[3, 0] = 1.0
    ideal = np.ones(n, dtype=np.float64)

    corr = np.zeros((n, k), dtype=np.float64)
    corr[0, 11] = 20.0  # rescues col 11 into rank 1
    corr[1, 9] = -10.0  # drops col 9 out of top 10

    in_mem = np.ones((n, k), dtype=bool)
    nn_sim = np.array([0.9, 0.2, 0.7, 0.4], dtype=np.float64)
    sota_scores = base.copy()  # sota also puts col 11 outside top 10 for q0

    sig = sota_core.signals(base, corr, gains, ideal, in_mem, nn_sim, sota_scores=sota_scores)
    assert sig["rescued"] == 1
    assert sig["lost"] == 1
    assert sig["corrections"]["positive"] == {"candidates": 1, "relevant_rate": 1.0}
    assert sig["corrections"]["negative"] == {"candidates": 1, "relevant_rate": 1.0}
    assert sig["corrections"]["zero"]["candidates"] == n * k - 2
    assert len(sig["by_similarity"]) == 4
    assert [b["nn_sim_min"] for b in sig["by_similarity"]] == [0.2, 0.4, 0.7, 0.9]
    assert sig["beyond_cross_encoder"] == {"documents": 1, "with_positive_correction": 1}

    sig_no_sota = sota_core.signals(base, corr, gains, ideal, in_mem, nn_sim, sota_scores=None)
    assert "beyond_cross_encoder" not in sig_no_sota


def _make_synthetic_dataset(seed: int = 11, unseen_doc: int = 29):
    rng = np.random.default_rng(seed)
    n_docs, d, k = 30, 8, 6
    n_train, n_dev, n_test = 12, 8, 8

    dvec = rng.standard_normal((n_docs, d)).astype(np.float32)
    dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)
    doc_ids = np.array([f"d{i:02d}" for i in range(n_docs)])

    splits = {
        "train": [f"tr{i:02d}" for i in range(n_train)],
        "dev": [f"dv{i:02d}" for i in range(n_dev)],
        "test": [f"te{i:02d}" for i in range(n_test)],
    }

    # Keep unseen_doc out of train_ids completely so we can verify exact 0 correction.
    def _sample_ids(n_q: int, pool: int, force_last_doc: int | None = None):
        rows = []
        for _ in range(n_q):
            row = rng.choice(pool, size=k, replace=False)
            if force_last_doc is not None:
                row[-1] = force_last_doc
            rows.append(row)
        return np.array(rows, dtype=np.int64)

    train_ids = _sample_ids(n_train, n_docs - 1)
    dev_ids = _sample_ids(n_dev, n_docs - 1)
    test_ids = _sample_ids(n_test, n_docs - 1, force_last_doc=unseen_doc)

    def _unit_q(n_q: int):
        q = rng.standard_normal((n_q, d)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        return q

    feat = {
        "doc_ids": doc_ids,
        "dvec": dvec,
        "train_qids": np.array(splits["train"]),
        "dev_qids": np.array(splits["dev"]),
        "test_qids": np.array(splits["test"]),
        "train_ids": train_ids,
        "dev_ids": dev_ids,
        "test_ids": test_ids,
        "train_qvec": _unit_q(n_train),
        "dev_qvec": _unit_q(n_dev),
        "test_qvec": _unit_q(n_test),
        "train_dense": np.sort(rng.uniform(0.2, 0.9, (n_train, k)), axis=1)[:, ::-1],
        "dev_dense": np.sort(rng.uniform(0.2, 0.9, (n_dev, k)), axis=1)[:, ::-1],
        "test_dense": np.sort(rng.uniform(0.2, 0.9, (n_test, k)), axis=1)[:, ::-1],
        "train_bm25": rng.uniform(0.0, 10.0, (n_train, k)),
        "dev_bm25": rng.uniform(0.0, 10.0, (n_dev, k)),
        "test_bm25": rng.uniform(0.0, 10.0, (n_test, k)),
        "train_sota": rng.standard_normal((n_train, k)),
        "dev_sota": rng.standard_normal((n_dev, k)),
        "test_sota": rng.standard_normal((n_test, k)),
        "test_minilm": rng.standard_normal((n_test, k)),
    }

    rels: dict[str, dict[int, int]] = {}
    for q, row in zip(splits["train"], train_ids):
        rels[q] = {int(row[0]): 2, int(row[1]): 1}
    for q, row in zip(splits["dev"], dev_ids):
        rels[q] = {int(row[0]): 1, int(row[2]): 1}
    for i, (q, row) in enumerate(zip(splits["test"], test_ids)):
        # Half test queries have doc from train_pos, half have only unseen_doc.
        rels[q] = {int(row[0]): 1} if i < n_test // 2 else {unseen_doc: 1}
    return feat, rels, splits


def _make_prep_timing(test_qids: list[str]):
    def stage(w: float) -> dict:
        return {
            "wall_s": w,
            "cpu_s": w,
            "device": "cuda",
            "queries": len(test_qids),
            "pairs": len(test_qids) * 6,
            "extrapolated": False,
        }
    return {
        "stages": {
            "corpus_encoding": stage(1.0),
            "query_encoding_test": stage(0.05),
            "retrieval_test": stage(0.01),
            "sota_scoring_train_dev": stage(2.0),
            "minilm_rerank_test_gpu": stage(0.8),
            "sota_rerank_test_gpu": stage(4.0),
            "minilm_rerank_test_cpu": {**stage(3.2), "device": "cpu", "queries": 16, "extrapolated": True},
            "sota_rerank_test_cpu": {**stage(16.0), "device": "cpu", "queries": 16, "extrapolated": True},
            "bm25_test": {**stage(0.008), "device": "cpu"},
        },
        "latency_sample": {
            "qids": test_qids[: min(16, len(test_qids))],
            "median_ms": {
                "shared_first_stage": 5.0,
                "minilm_gpu": 100.0,
                "sota_gpu": 500.0,
                "minilm_cpu": 200.0,
                "sota_cpu": 1000.0,
                "bm25_cpu": 1.0,
            },
        },
        "memory_bytes": {
            "peak_cuda_minilm": 100_000,
            "peak_cuda_sota": 500_000,
            "weights_minilm": 50_000,
            "weights_sota": 250_000,
        },
        "environment": {"device": "synthetic"},
    }


def test_fit_select_without_test_keys_and_evaluate_leakage_and_invariants():
    feat, rels, splits = _make_synthetic_dataset()

    # 1. fit_select must work with NO test_* keys in feat or splits.
    feat_no_test = {k: v for k, v in feat.items() if not k.startswith("test_")}
    splits_no_test = {"train": splits["train"], "dev": splits["dev"]}
    sel = sota_core.fit_select(feat_no_test, rels, splits_no_test)
    for base in ("logistic", "sota_cal"):
        assert set(sel[base].keys()) == {"fast", "hybrid", "pair", "knn", "doc_lookup", "ridge"}
        assert set(sel[base]["fast"].keys()) == {"active", "alpha", "beta", "tau", "dev_base", "dev_best", "dev_delta"}
        assert set(sel[base]["hybrid"].keys()) == {"active", "gamma", "tau_q", "dev_base", "dev_best", "dev_delta"}

    # 2. Force active fast arms to test unseen-doc-zero and test-label invariance.
    sel_active = copy.deepcopy(sel)
    for base in ("logistic", "sota_cal"):
        sel_active[base]["fast"]["active"] = True
        sel_active[base]["fast"]["alpha"] = 1.0
        sel_active[base]["fast"]["beta"] = 10.0
        sel_active[base]["fast"]["tau"] = -1.0

    prep_timing = _make_prep_timing(splits["test"])
    out1 = sota_core.evaluate(feat, rels, splits, sel_active, prep_timing=prep_timing)

    # Permute test labels completely -> scores and margins must be identical!
    rels_perm = copy.deepcopy(rels)
    test_vals = [rels[q] for q in splits["test"]]
    for q, shifted in zip(splits["test"], test_vals[1:] + test_vals[:1]):
        rels_perm[q] = shifted
    out2 = sota_core.evaluate(feat, rels_perm, splits, sel_active, prep_timing=prep_timing)

    assert set(out1["scores"].keys()) == set(sota_core.ARMS)
    for arm in sota_core.ARMS:
        np.testing.assert_array_equal(out1["scores"][arm], out2["scores"][arm])
    for mk in ("y_train", "logistic_train", "sota_cal_train", "logistic_test", "sota_cal_test"):
        np.testing.assert_array_equal(out1["margins"][mk], out2["margins"][mk])
    assert out1["margins"]["y_train"].dtype == np.int8
    assert out1["margins"]["logistic_train"].dtype == np.float64
    assert out1["margins"]["sota_cal_test"].dtype == np.float64

    # 3. Document in no train list (col -1 = doc 29) gets in_memory==False and exact 0.0 correction.
    assert not out1["in_memory"][:, -1].any()
    np.testing.assert_array_equal(out1["corrections"]["logistic_fast"][:, -1], np.zeros(len(splits["test"])))
    np.testing.assert_array_equal(out1["corrections"]["sota_cal_fast"][:, -1], np.zeros(len(splits["test"])))

    # 4. Compute block with prep_timing populated
    comp = out1["summary"]["compute"]
    assert comp["memory_bytes"]["doc_memory"] > 0
    assert comp["memory_bytes"]["pair_memory"] > 0
    assert comp["per_query_ms"]["logistic_fast_cpu"] == (
        comp["per_query_ms"]["logistic_cpu"] + comp["per_query_ms"]["fast_adapter_cpu"]
    )
    assert out1["summary"]["win_b"]["pipeline_pass"] is not None

    # 5. Inactive fast equals base exactly, inactive hybrid equals fast exactly, and prep_timing=None rules
    sel_inactive = copy.deepcopy(sel)
    for base in ("logistic", "sota_cal"):
        sel_inactive[base]["fast"]["active"] = False
        sel_inactive[base]["fast"]["alpha"] = 0.0
        sel_inactive[base]["hybrid"]["active"] = False
        sel_inactive[base]["hybrid"]["gamma"] = 0.0

    out_none = sota_core.evaluate(feat, rels, splits, sel_inactive, prep_timing=None)
    for base in ("logistic", "sota_cal"):
        np.testing.assert_array_equal(out_none["scores"][f"{base}_fast"], out_none["scores"][base])
        np.testing.assert_array_equal(out_none["scores"][f"{base}_hybrid"], out_none["scores"][f"{base}_fast"])
        assert out_none["summary"]["activation"][f"{base}_fast"]["nonzero_candidate_rate"] == 0.0
        assert out_none["summary"]["activation"][f"{base}_hybrid"]["nonzero_query_rate"] == 0.0

    comp_none = out_none["summary"]["compute"]
    assert comp_none["stages"]["bm25_test"] is None
    assert comp_none["stages"]["fast_score_test_logistic"]["wall_s"] > 0.0
    assert comp_none["per_query_ms"]["minilm_gpu"] is None
    assert comp_none["per_query_ms"]["logistic_fast_cpu"] is None
    assert comp_none["per_query_ms"]["fast_adapter_cpu"] > 0.0
    assert comp_none["per_query_ms"]["pair_cpu"] > 0.0
    assert comp_none["speedup"]["logistic_fast_vs_minilm_gpu"] is None
    assert comp_none["speedup"]["fast_adapter_vs_pair"] > 0.0
    assert out_none["summary"]["win_b"]["pipeline_pass"] is None
    assert out_none["summary"]["win_b"]["addon_pass"] is None

    # 6. Empty seen group (FiQA-like) and empty unseen group (NFCorpus-like)
    rels_all_unseen = copy.deepcopy(rels)
    for q in splits["test"]:
        rels_all_unseen[q] = {29: 1}
    out_unseen = sota_core.evaluate(feat, rels_all_unseen, splits, sel_inactive, prep_timing=None)
    assert out_unseen["summary"]["subgroups"]["seen"]["queries"] == 0
    assert out_unseen["summary"]["subgroups"]["seen"]["ndcg10"] is None

    rels_all_seen = copy.deepcopy(rels)
    tr_pos_doc = next(iter(rels[splits["train"][0]]))
    for q in splits["test"]:
        rels_all_seen[q] = {tr_pos_doc: 1}
    out_seen = sota_core.evaluate(feat, rels_all_seen, splits, sel_inactive, prep_timing=None)
    assert out_seen["summary"]["subgroups"]["unseen"]["queries"] == 0
    assert out_seen["summary"]["subgroups"]["unseen"]["ndcg10"] is None

    # 7. Unsorted/mismatched qids raises ValueError
    bad_feat = dict(feat, test_qids=feat["test_qids"][::-1])
    with pytest.raises(ValueError):
        sota_core.evaluate(bad_feat, rels, splits, sel_inactive, prep_timing=None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
