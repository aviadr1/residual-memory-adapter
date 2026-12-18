"""Core constants, query splits, models, selection, and evaluation for SOTA search reranking."""

import copy
import hashlib
from pathlib import Path
import sys
from time import perf_counter, process_time
from typing import Any

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

_SRC = Path(__file__).resolve().parents[3] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from residual_memory_adapter import RepresentationAdapter, UniversalExpertSpec  # noqa: E402

K = 30

ARMS = (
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

COMPARISONS = (
    ("logistic_ridge", "logistic"),
    ("logistic_knn", "logistic"),
    ("logistic_doc_lookup", "logistic"),
    ("logistic_pair", "logistic"),
    ("logistic_fast", "logistic"),
    ("logistic_hybrid", "logistic"),
    ("logistic_fast", "logistic_ridge"),
    ("logistic_fast", "logistic_knn"),
    ("logistic_fast", "logistic_doc_lookup"),
    ("logistic_hybrid", "logistic_fast"),
    ("logistic_hybrid", "logistic_pair"),
    ("sota_cal_ridge", "sota_cal"),
    ("sota_cal_knn", "sota_cal"),
    ("sota_cal_doc_lookup", "sota_cal"),
    ("sota_cal_pair", "sota_cal"),
    ("sota_cal_fast", "sota_cal"),
    ("sota_cal_hybrid", "sota_cal"),
    ("sota_cal_fast", "sota_cal_ridge"),
    ("sota_cal_fast", "sota_cal_knn"),
    ("sota_cal_fast", "sota_cal_doc_lookup"),
    ("sota_cal_hybrid", "sota_cal_fast"),
    ("sota_cal_hybrid", "sota_cal_pair"),
    ("logistic", "bge"),
    ("sota", "minilm"),
    ("sota_cal", "sota"),
    ("logistic_fast", "minilm"),
    ("logistic_fast", "sota"),
    ("logistic_fast", "sota_cal"),
    ("sota_cal_fast", "logistic_fast"),
)

ALPHAS = (0.25, 0.5, 1.0, 2.0)
BETAS = (5.0, 10.0, 20.0, 40.0)
TAUS = (-1.0, 0.6, 0.7, 0.8, 0.85, 0.9)
LAMBDA = 0.5
RIDGE_C = (0.001, 0.01, 0.1)

BOOT_DRAWS = 10000
BOOT_SEED = 42
GUARD_DRAWS = 2000
GUARD_SEED = 7
HARM_TOLERANCE = 0.002
MIN_SPEEDUP = 50.0
SOTA_RATIO = 0.99
DATASETS = ("nfcorpus", "scifact", "fiqa")

_DISCOUNTS = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))
_DISCOUNTS.setflags(write=False)


def comparison_key(a: str, b: str) -> str:
    return f"{a}__minus__{b}"


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def split_queries(
    queries: dict[str, str],
    parts: dict[str, set[str]],
) -> dict[str, list[str]]:
    train_ids = set(parts["train"])
    test_ids = set(parts["test"])
    has_dev = "dev" in parts and parts["dev"] is not None
    dev_ids = set(parts["dev"]) if has_dev else set()

    norm = {q: normalize_text(queries[q]) for q in train_ids | dev_ids | test_ids}
    if not has_dev:
        dev_ids = {
            q
            for q in train_ids
            if int(hashlib.sha256(norm[q].encode("utf-8")).hexdigest(), 16) % 5 == 0
        }
        train_ids -= dev_ids

    raw = {"test": test_ids, "dev": dev_ids, "train": train_ids}
    kept: dict[str, list[str]] = {}
    blocked: set[str] = set()
    for part in ("test", "dev", "train"):
        kept[part] = sorted(q for q in raw[part] if norm[q] not in blocked)
        blocked.update(norm[q] for q in kept[part])
    return {"train": kept["train"], "dev": kept["dev"], "test": kept["test"]}


def judgments(
    qids: list[str] | tuple[str, ...] | np.ndarray,
    ids: np.ndarray,
    rels: dict[str, dict[int, int | float]],
) -> tuple[np.ndarray, np.ndarray]:
    ids_arr = np.asarray(ids)
    if ids_arr.ndim != 2 or len(qids) != ids_arr.shape[0]:
        raise ValueError("ids must have shape (len(qids), k)")
    n, k = ids_arr.shape
    gains = np.zeros((n, k), dtype=np.float64)
    ideal = np.zeros(n, dtype=np.float64)
    for i, (q, row) in enumerate(zip(qids, ids_arr.tolist(), strict=True)):
        q_rels = rels.get(q, {})
        if q_rels:
            for j, doc_id in enumerate(row):
                gains[i, j] = float(q_rels.get(doc_id, 0.0))
            top_grades = [g for g in sorted(q_rels.values(), reverse=True) if g > 0][:10]
            if top_grades:
                ideal[i] = float(
                    sum(g * w for g, w in zip(top_grades, _DISCOUNTS))
                )
    return gains, ideal


def ndcg_at_10(
    scores: np.ndarray,
    gains: np.ndarray,
    ideal: np.ndarray,
) -> np.ndarray:
    scores_arr = np.asarray(scores, dtype=np.float64)
    gains_arr = np.asarray(gains, dtype=np.float64)
    ideal_arr = np.asarray(ideal, dtype=np.float64)
    if (
        scores_arr.ndim != 2
        or gains_arr.shape != scores_arr.shape
        or ideal_arr.shape != (scores_arr.shape[0],)
    ):
        raise ValueError("scores and gains must be (n, k) and ideal must be (n,)")
    if not np.isfinite(scores_arr).all():
        raise ValueError("scores must contain only finite values")
    order = np.argsort(-scores_arr, axis=1, kind="stable")[:, :10]
    dcg = np.take_along_axis(gains_arr, order, axis=1) @ _DISCOUNTS[: order.shape[1]]
    out = np.zeros(scores_arr.shape[0], dtype=np.float64)
    np.divide(dcg, ideal_arr, out=out, where=ideal_arr != 0)
    return out


def paired_bootstrap(
    delta: np.ndarray | list[float] | tuple[float, ...],
    draws: int = BOOT_DRAWS,
    seed: int = BOOT_SEED,
) -> dict[str, float | int]:
    arr = np.asarray(delta, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("delta must be a non-empty 1D sequence")
    if not np.isfinite(arr).all():
        raise ValueError("delta must contain only finite values")
    if draws <= 0:
        raise ValueError("draws must be positive")
    n = arr.shape[0]
    idx = np.random.default_rng(seed).integers(n, size=(draws, n))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return {
        "mean": float(arr.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "wins": int((arr > 0).sum()),
        "losses": int((arr < 0).sum()),
    }


def seen_mask(
    test_qids: list[str] | tuple[str, ...] | np.ndarray,
    train_qids: list[str] | tuple[str, ...] | np.ndarray,
    rels: dict[str, dict[int, int | float]],
) -> np.ndarray:
    train_pos_docs = {
        doc
        for q in train_qids
        for doc, grade in rels.get(q, {}).items()
        if grade > 0
    }
    return np.array(
        [
            any(
                grade > 0 and doc in train_pos_docs
                for doc, grade in rels.get(q, {}).items()
            )
            for q in test_qids
        ],
        dtype=bool,
    )


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(
        x.std(axis=1, keepdims=True), 1e-8
    )


def base_features(dense: np.ndarray, bm25: np.ndarray) -> np.ndarray:
    dense_arr = np.asarray(dense, dtype=np.float64)
    bm25_arr = np.asarray(bm25, dtype=np.float64)
    if dense_arr.ndim != 2 or bm25_arr.shape != dense_arr.shape:
        raise ValueError("dense and bm25 must be 2D arrays with matching shape (n, k)")
    _, k = dense_arr.shape
    logrank = np.broadcast_to(
        np.log(np.arange(1, k + 1, dtype=np.float64)), dense_arr.shape
    )
    return np.column_stack(
        [
            v.ravel()
            for v in (
                dense_arr,
                bm25_arr,
                _zscore(dense_arr),
                _zscore(bm25_arr),
                logrank,
                dense_arr[:, :1] - dense_arr,
            )
        ]
    )


def sota_features(dense: np.ndarray, bm25: np.ndarray, ce: np.ndarray) -> np.ndarray:
    base = base_features(dense, bm25)
    ce_arr = np.asarray(ce, dtype=np.float64)
    if ce_arr.shape != np.asarray(dense).shape:
        raise ValueError("ce must have the same shape (n, k) as dense and bm25")
    n, k = ce_arr.shape
    order = np.argsort(-ce_arr, axis=1, kind="stable")
    ranks = np.empty((n, k), dtype=np.float64)
    if n > 0 and k > 0:
        ranks[np.arange(n)[:, None], order] = np.arange(1, k + 1, dtype=np.float64)
        best_minus_own = ce_arr.max(axis=1, keepdims=True) - ce_arr
    else:
        best_minus_own = np.empty((n, k), dtype=np.float64)
    extra = np.column_stack(
        [
            v.ravel()
            for v in (
                ce_arr,
                _zscore(ce_arr),
                np.log(ranks),
                best_minus_own,
            )
        ]
    )
    return np.hstack((base, extra))


def fit_head(x: np.ndarray, y: np.ndarray):
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=int)
    if x_arr.ndim != 2 or y_arr.ndim != 1 or x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("x must be 2D and y must be 1D with matching row count")
    if np.unique(y_arr).size < 2:
        raise ValueError("y must contain at least two classes")
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
    pipe.fit(x_arr, y_arr)
    return pipe


class DocMemory:
    """Vectorised document-indexed residual memory over training candidate rows."""

    def __init__(
        self,
        ids: np.ndarray,
        qvec: np.ndarray,
        y: np.ndarray,
        margin: np.ndarray,
        n_docs: int,
    ) -> None:
        ids_arr = np.asarray(ids)
        if ids_arr.ndim != 2 or not np.issubdtype(ids_arr.dtype, np.integer):
            raise ValueError("ids must be a 2D integer array of shape (n, k)")
        if isinstance(n_docs, bool) or int(n_docs) < 0:
            raise ValueError("n_docs must be a non-negative integer")
        n_docs_int = int(n_docs)
        n, k = ids_arr.shape
        if ids_arr.size > 0 and (int(ids_arr.min()) < 0 or int(ids_arr.max()) >= n_docs_int):
            raise ValueError("ids contains out-of-range document indices")

        qvec_arr = np.ascontiguousarray(qvec, dtype=np.float64)
        if qvec_arr.ndim != 2 or qvec_arr.shape[0] != n:
            raise ValueError("qvec must have shape (n, d) matching ids.shape[0]")
        if not np.isfinite(qvec_arr).all():
            raise ValueError("qvec must contain only finite values")

        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim != 1 or y_arr.shape[0] != ids_arr.size:
            raise ValueError("y must have shape (n * k,)")
        if y_arr.size > 0 and not np.isin(y_arr, (0.0, 1.0)).all():
            raise ValueError("y must contain only 0 and 1 values")

        margin_arr = np.asarray(margin, dtype=np.float64)
        if margin_arr.ndim != 1 or margin_arr.shape[0] != ids_arr.size:
            raise ValueError("margin must have shape (n * k,)")
        if not np.isfinite(margin_arr).all():
            raise ValueError("margin must contain only finite values")

        flat = ids_arr.ravel()
        order = flat.argsort(kind="stable")
        self.n_docs = n_docs_int
        self.dim = int(qvec_arr.shape[1])
        self.offsets = np.r_[0, np.bincount(flat, minlength=n_docs_int).cumsum()].astype(
            np.int64, copy=False
        )
        self.query_idx = (order // k).astype(np.int32) if k > 0 else np.empty(0, dtype=np.int32)
        p = expit(margin_arr)
        self.e = np.ascontiguousarray((y_arr - p)[order], dtype=np.float64)
        self.h = np.ascontiguousarray((p * (1.0 - p))[order], dtype=np.float64)
        self.qvec = qvec_arr
        self.nbytes = int(
            self.offsets.nbytes
            + self.query_idx.nbytes
            + self.e.nbytes
            + self.h.nbytes
            + self.qvec.nbytes
        )

    def correction(
        self,
        ids: np.ndarray,
        qvec: np.ndarray,
        beta: float,
        tau: float,
    ) -> np.ndarray:
        ids_arr = np.asarray(ids)
        if ids_arr.ndim != 2 or not np.issubdtype(ids_arr.dtype, np.integer):
            raise ValueError("ids must be a 2D integer array of shape (m, k)")
        m, k_eval = ids_arr.shape
        if ids_arr.size > 0 and (int(ids_arr.min()) < 0 or int(ids_arr.max()) >= self.n_docs):
            raise ValueError("ids contains out-of-range document indices")

        q_eval = np.asarray(qvec, dtype=np.float64)
        if q_eval.ndim != 2 or q_eval.shape != (m, self.dim):
            raise ValueError("qvec must have shape (m, d) matching ids and memory dim")
        if not np.isfinite(q_eval).all():
            raise ValueError("qvec must contain only finite values")
        beta_f = float(beta)
        tau_f = float(tau)
        if not (np.isfinite(beta_f) and np.isfinite(tau_f)):
            raise ValueError("beta and tau must be finite")

        if ids_arr.size == 0 or self.qvec.shape[0] == 0:
            return np.zeros(ids_arr.shape, dtype=np.float64)

        docs = ids_arr.ravel()
        starts = self.offsets[docs]
        counts = self.offsets[docs + 1] - starts
        total_edges = int(counts.sum())
        if total_edges == 0:
            return np.zeros(ids_arr.shape, dtype=np.float64)

        target = np.repeat(np.arange(len(docs), dtype=np.int64), counts)
        within = np.arange(total_edges, dtype=np.int64) - np.repeat(
            counts.cumsum() - counts, counts
        )
        pos = starts[target] + within
        q_eval_idx = target // k_eval
        q_train_idx = self.query_idx[pos]

        # Advanced indexing gathers two float64 vectors per edge. Compare
        # their byte cost with the full cosine matrix, then tile either path.
        n_train = self.qvec.shape[0]
        budget = (32 * 1024**2) // q_eval.itemsize
        sim = np.empty(total_edges, dtype=np.float64)
        if 2 * self.dim * total_edges < m * n_train or n_train > budget:
            step = max(1, budget // max(1, 2 * self.dim))
            for start in range(0, total_edges, step):
                sl = slice(start, start + step)
                sim[sl] = np.einsum(
                    "ij,ij->i", q_eval[q_eval_idx[sl]], self.qvec[q_train_idx[sl]]
                )
        else:
            # Edges follow the flattened query/document order.
            rows = max(1, budget // n_train)
            lo = 0
            for start in range(0, m, rows):
                stop = min(m, start + rows)
                hi = int(np.searchsorted(q_eval_idx, stop))
                if hi > lo:
                    cosine = q_eval[start:stop] @ self.qvec.T
                    sim[lo:hi] = cosine[q_eval_idx[lo:hi] - start, q_train_idx[lo:hi]]
                    del cosine
                lo = hi

        sim = np.clip(sim, -1.0, 1.0)
        mask = sim >= tau_f
        if not mask.any():
            return np.zeros(ids_arr.shape, dtype=np.float64)

        t_m = target[mask]
        p_m = pos[mask]
        w = np.exp(beta_f * (sim[mask] - 1.0))
        num = np.bincount(t_m, weights=w * self.e[p_m], minlength=len(docs))
        den = LAMBDA + np.bincount(t_m, weights=w * self.h[p_m], minlength=len(docs))
        out = np.zeros(len(docs), dtype=np.float64)
        has_hit = np.bincount(t_m, minlength=len(docs)) > 0
        out[has_hit] = num[has_hit] / den[has_hit]
        return out.reshape(ids_arr.shape)


def query_gate(qvec: np.ndarray, train_qvec: np.ndarray, tau: float) -> np.ndarray:
    q_arr = np.asarray(qvec, dtype=np.float64)
    tr_arr = np.asarray(train_qvec, dtype=np.float64)
    if q_arr.ndim != 2 or tr_arr.ndim != 2 or q_arr.shape[1] != tr_arr.shape[1]:
        raise ValueError("qvec and train_qvec must be 2D arrays with matching embedding dim")
    if q_arr.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    if tr_arr.shape[0] == 0:
        return np.zeros((q_arr.shape[0],), dtype=bool)
    return ((q_arr @ tr_arr.T).max(axis=1) >= float(tau)).astype(bool)


def _pair_vectors(qvec: np.ndarray, dvec: np.ndarray, ids: np.ndarray) -> np.ndarray:
    k = ids.shape[1]
    q_f32 = np.asarray(qvec, dtype=np.float32)
    d_f32 = np.asarray(dvec, dtype=np.float32)
    return np.column_stack((np.repeat(q_f32, k, axis=0), d_f32[ids.ravel()]))


def _fit_pair_adapter(
    train: dict[str, np.ndarray],
    y: np.ndarray,
    margin_train: np.ndarray,
    dvec: np.ndarray,
) -> RepresentationAdapter:
    train_ids = np.asarray(train["ids"])
    y_arr = np.asarray(y, dtype=int).ravel()
    m_tr = np.asarray(margin_train, dtype=np.float64).ravel()
    if train_ids.ndim != 2 or y_arr.size != train_ids.size or m_tr.size != train_ids.size:
        raise ValueError("train ids, y, and margin_train sizes must match")
    local = UniversalExpertSpec("local", "local", kappa=20, lam=0.5)
    adapter = RepresentationAdapter(
        task="binary",
        window_size=len(y_arr),
        k_neighbors=64,
        experts=(local,),
    )
    train_phi = _pair_vectors(train["qvec"], dvec, train_ids)
    adapter.update(train_phi, m_tr, y_arr, t=0, update_meta=False)
    return adapter


def _score_pair_adapter(
    adapter: RepresentationAdapter,
    y_train: np.ndarray,
    evals: dict[str, np.ndarray],
    margin_eval: np.ndarray,
    dvec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    eval_ids = np.asarray(evals["ids"])
    m_ev_2d = np.asarray(margin_eval, dtype=np.float64).reshape(eval_ids.shape)
    eval_phi = _pair_vectors(evals["qvec"], dvec, eval_ids)
    prob, diag = adapter.predict_with_diagnostics(eval_phi, m_ev_2d.ravel(), t=0)
    residual = logit(np.clip(prob, 1e-12, 1.0 - 1e-12)).reshape(eval_ids.shape) - m_ev_2d
    sim = diag["top_neighbor_sim_or_d2"]
    weights = np.exp(np.clip(20.0 * (sim - sim.max(axis=1, keepdims=True)), -30.0, 0.0))
    hits = (weights * y_train[diag["top_neighbor_idx"]]).sum(axis=1)
    knn = logit((0.5 + hits) / (1.0 + weights.sum(axis=1))).reshape(eval_ids.shape)
    return residual.astype(np.float64, copy=False), knn.astype(np.float64, copy=False)


def pair_terms(
    train: dict[str, np.ndarray],
    y: np.ndarray,
    margin_train: np.ndarray,
    evals: dict[str, np.ndarray],
    margin_eval: np.ndarray,
    dvec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=int).ravel()
    adapter = _fit_pair_adapter(train, y_arr, margin_train, dvec)
    return _score_pair_adapter(adapter, y_arr, evals, margin_eval, dvec)


def select_config(
    candidates: list[tuple[dict[str, Any], np.ndarray]],
    base_scores: np.ndarray,
    gains: np.ndarray,
    ideal: np.ndarray,
    guard: bool,
) -> dict[str, Any]:
    if not candidates:
        raise ValueError("candidates must be non-empty")
    base_ndcg = ndcg_at_10(base_scores, gains, ideal)
    dev_base = float(base_ndcg.mean())

    best_idx = 0
    best_params: dict[str, Any] = {}
    best_ndcg = None
    best_mean = -np.inf
    for idx, (params, scores) in enumerate(candidates):
        cand_ndcg = ndcg_at_10(scores, gains, ideal)
        cand_mean = float(cand_ndcg.mean())
        if cand_mean > best_mean:
            best_idx = idx
            best_params = dict(params)
            best_ndcg = cand_ndcg
            best_mean = cand_mean

    assert best_ndcg is not None
    boot = paired_bootstrap(best_ndcg - base_ndcg, draws=GUARD_DRAWS, seed=GUARD_SEED)
    active = bool(boot["lo"] > 0.0) if guard else True
    return {
        "index": int(best_idx),
        "params": best_params,
        "active": active,
        "dev_base": dev_base,
        "dev_best": float(best_mean),
        "dev_delta": {
            "mean": float(boot["mean"]),
            "lo": float(boot["lo"]),
            "hi": float(boot["hi"]),
        },
    }


def win_a(
    delta: dict[str, float | int],
    seen_delta: dict[str, float | int] | None,
    unseen_delta: dict[str, float | int] | None,
) -> dict[str, Any]:
    mean = float(delta["mean"])
    lo = float(delta["lo"])
    hi = float(delta["hi"])
    gain_sig = bool(lo > 0.0)
    seen_sig = None if seen_delta is None else bool(float(seen_delta["lo"]) > 0.0)
    unseen_sig = None if unseen_delta is None else bool(float(unseen_delta["lo"]) > 0.0)
    unseen_drop = None if unseen_delta is None else float(-float(unseen_delta["mean"]))
    unseen_harm_ok = (
        None if unseen_drop is None else bool(unseen_drop <= HARM_TOLERANCE)
    )

    if hi < 0.0 or unseen_harm_ok is False:
        status = "harm"
    elif lo > 0.0:
        status = "win"
    else:
        status = "no_gain_no_harm"

    if status != "win":
        scope = None
    elif seen_sig is True and unseen_sig is True:
        scope = "seen_and_unseen"
    elif seen_sig is True and unseen_sig is False:
        scope = "seen_only"
    elif seen_sig is True and unseen_sig is None:
        scope = "seen_only_unseen_untested"
    elif unseen_sig is True and seen_sig is not True:
        scope = "unseen_only"
    else:
        scope = "mixed"

    return {
        "delta": mean,
        "lo": lo,
        "hi": hi,
        "gain_significant": gain_sig,
        "seen_gain_significant": seen_sig,
        "unseen_gain_significant": unseen_sig,
        "unseen_drop": unseen_drop,
        "unseen_harm_ok": unseen_harm_ok,
        "status": status,
        "scope": scope,
        "pass": bool(status == "win"),
    }


def win_b(
    ndcg: dict[str, float],
    groups: dict[str, dict[str, float] | None],
    per_query_ms: dict[str, float | None] | None,
    addon_gain: dict[str, float | int],
) -> dict[str, Any]:
    addon_sig = bool(float(addon_gain["lo"]) > 0.0)
    addon_block = {
        "mean": float(addon_gain["mean"]),
        "lo": float(addon_gain["lo"]),
        "hi": float(addon_gain["hi"]),
        "significant": addon_sig,
    }

    def _quality(vals: dict[str, float], arm: str, comp: str) -> bool:
        if comp == "minilm":
            return bool(float(vals[arm]) - float(vals["minilm"]) >= 0.0)
        return bool(float(vals[arm]) >= SOTA_RATIO * float(vals["sota"]))

    def _arm_block(arm: str, comp: str, cpu_key: str) -> dict[str, Any]:
        q_all = _quality(ndcg, arm, comp)
        seen_vals = groups.get("seen")
        unseen_vals = groups.get("unseen")
        q_seen = None if seen_vals is None else _quality(seen_vals, arm, comp)
        q_unseen = None if unseen_vals is None else _quality(unseen_vals, arm, comp)

        gpu_key = f"{comp}_gpu"
        if (
            per_query_ms is None
            or per_query_ms.get(gpu_key) is None
            or per_query_ms.get(cpu_key) is None
        ):
            return {
                "quality_all": q_all,
                "quality_seen": q_seen,
                "quality_unseen": q_unseen,
                "speedup_gpu": None,
                "speed_ok": None,
                "general_ok": None,
                "seen_ok": None,
            }

        speedup_gpu = float(per_query_ms[gpu_key]) / float(per_query_ms[cpu_key])
        speed_ok = bool(speedup_gpu >= MIN_SPEEDUP)
        general_ok = bool(speed_ok and q_all and (q_unseen is not False))
        seen_ok = bool(speed_ok and (q_seen is True))
        return {
            "quality_all": q_all,
            "quality_seen": q_seen,
            "quality_unseen": q_unseen,
            "speedup_gpu": float(speedup_gpu),
            "speed_ok": speed_ok,
            "general_ok": general_ok,
            "seen_ok": seen_ok,
        }

    def _comp_block(comp: str) -> dict[str, Any]:
        head_alone = _arm_block("logistic", comp, "logistic_cpu")
        with_addon = _arm_block("logistic_fast", comp, "logistic_fast_cpu")
        if head_alone["general_ok"] is None or with_addon["general_ok"] is None:
            return {
                "head_alone": head_alone,
                "with_addon": with_addon,
                "status": None,
                "pipeline_pass": None,
                "addon_pass": None,
            }
        if head_alone["general_ok"]:
            status = "head_alone_passes"
        elif with_addon["general_ok"] and addon_sig:
            status = "addon_needed"
        elif with_addon["general_ok"]:
            status = "not_attributable"
        elif with_addon["seen_ok"]:
            status = "seen_only"
        else:
            status = "fails"
        return {
            "head_alone": head_alone,
            "with_addon": with_addon,
            "status": status,
            "pipeline_pass": bool(head_alone["general_ok"] or with_addon["general_ok"]),
            "addon_pass": bool(status == "addon_needed"),
        }

    vs_minilm = _comp_block("minilm")
    vs_sota = _comp_block("sota")
    if vs_minilm["pipeline_pass"] is None or vs_sota["pipeline_pass"] is None:
        pipeline_pass = None
        addon_pass = None
    else:
        pipeline_pass = bool(vs_minilm["pipeline_pass"] or vs_sota["pipeline_pass"])
        addon_pass = bool(vs_minilm["addon_pass"] or vs_sota["addon_pass"])

    return {
        "addon_gain": addon_block,
        "vs_minilm": vs_minilm,
        "vs_sota": vs_sota,
        "pipeline_pass": pipeline_pass,
        "addon_pass": addon_pass,
    }


def signals(
    base_scores: np.ndarray,
    corrections: np.ndarray,
    gains: np.ndarray,
    ideal: np.ndarray,
    in_memory: np.ndarray,
    nn_sim: np.ndarray,
    sota_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    base_arr = np.asarray(base_scores, dtype=np.float64)
    corr_arr = np.asarray(corrections, dtype=np.float64)
    gains_arr = np.asarray(gains, dtype=np.float64)
    ideal_arr = np.asarray(ideal, dtype=np.float64)
    in_mem_arr = np.asarray(in_memory, dtype=bool)
    nn_sim_arr = np.asarray(nn_sim, dtype=np.float64)
    if (
        base_arr.ndim != 2
        or corr_arr.shape != base_arr.shape
        or gains_arr.shape != base_arr.shape
        or in_mem_arr.shape != base_arr.shape
        or ideal_arr.shape != (base_arr.shape[0],)
        or nn_sim_arr.shape != (base_arr.shape[0],)
    ):
        raise ValueError("mismatched input shapes in signals")

    arm_scores = base_arr + corr_arr
    base_ndcg = ndcg_at_10(base_arr, gains_arr, ideal_arr)
    arm_ndcg = ndcg_at_10(arm_scores, gains_arr, ideal_arr)
    promote_only = float(
        ndcg_at_10(base_arr + np.maximum(corr_arr, 0.0), gains_arr, ideal_arr).mean()
    )
    demote_only = float(
        ndcg_at_10(base_arr + np.minimum(corr_arr, 0.0), gains_arr, ideal_arr).mean()
    )

    rel_bool = gains_arr > 0.0
    corr_summary: dict[str, dict[str, int | float | None]] = {}
    for label, mask in (
        ("positive", corr_arr > 0.0),
        ("negative", corr_arr < 0.0),
        ("zero", corr_arr == 0.0),
    ):
        cnt = int(mask.sum())
        corr_summary[label] = {
            "candidates": cnt,
            "relevant_rate": None if cnt == 0 else float(rel_bool[mask].mean()),
        }

    base_top10 = np.argsort(-base_arr, axis=1, kind="stable")[:, :10]
    arm_top10 = np.argsort(-arm_scores, axis=1, kind="stable")[:, :10]
    base_rel10 = np.take_along_axis(rel_bool, base_top10, axis=1).sum(axis=1)
    arm_rel10 = np.take_along_axis(rel_bool, arm_top10, axis=1).sum(axis=1)
    rescued = int((arm_rel10 > base_rel10).sum())
    lost = int((arm_rel10 < base_rel10).sum())

    by_similarity = []
    for idx in np.array_split(np.argsort(nn_sim_arr, kind="stable"), 4):
        if len(idx) == 0:
            by_similarity.append(
                {
                    "queries": 0,
                    "nn_sim_min": None,
                    "nn_sim_max": None,
                    "base": None,
                    "arm": None,
                    "delta": None,
                }
            )
        else:
            b_mean = float(base_ndcg[idx].mean())
            a_mean = float(arm_ndcg[idx].mean())
            by_similarity.append(
                {
                    "queries": int(len(idx)),
                    "nn_sim_min": float(nn_sim_arr[idx].min()),
                    "nn_sim_max": float(nn_sim_arr[idx].max()),
                    "base": b_mean,
                    "arm": a_mean,
                    "delta": float((arm_ndcg[idx] - base_ndcg[idx]).mean()),
                }
            )

    out: dict[str, Any] = {
        "promote_only": promote_only,
        "demote_only": demote_only,
        "corrections": corr_summary,
        "rescued": rescued,
        "lost": lost,
        "by_similarity": by_similarity,
    }

    if sota_scores is not None:
        sota_arr = np.asarray(sota_scores, dtype=np.float64)
        if sota_arr.shape != base_arr.shape:
            raise ValueError("sota_scores must match base_scores shape")
        sota_top10 = np.argsort(-sota_arr, axis=1, kind="stable")[:, :10]
        beyond_docs = 0
        beyond_pos = 0
        for i in range(base_arr.shape[0]):
            sota_set = set(sota_top10[i].tolist())
            for col in arm_top10[i].tolist():
                if col not in sota_set and rel_bool[i, col]:
                    beyond_docs += 1
                    if corr_arr[i, col] > 0.0:
                        beyond_pos += 1
        out["beyond_cross_encoder"] = {
            "documents": int(beyond_docs),
            "with_positive_correction": int(beyond_pos),
        }

    return out


def _validate_split_qids(
    feat: dict[str, Any],
    splits: dict[str, list[str]],
    part: str,
) -> list[str]:
    qids = [str(q) for q in feat[f"{part}_qids"]]
    expected = [str(q) for q in splits[part]]
    if qids != sorted(qids) or qids != expected:
        raise ValueError(f"{part}_qids must be sorted and equal to splits[{part!r}]")
    return qids


def _fit_ridge(
    margin_train: np.ndarray,
    qd_train: np.ndarray,
    y_train: np.ndarray,
    margin_eval: np.ndarray,
    qd_eval: np.ndarray,
    c_values: tuple[float, ...],
    eval_shape: tuple[int, int],
) -> list[tuple[dict[str, float], np.ndarray]]:
    x_tr = np.column_stack((np.asarray(margin_train, dtype=np.float32), qd_train))
    x_ev = np.column_stack((np.asarray(margin_eval, dtype=np.float32).ravel(), qd_eval))
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_tr)
    x_ev = scaler.transform(x_ev)
    out = []
    for c in c_values:
        clf = LogisticRegression(C=c, max_iter=1000).fit(x_tr, y_train)
        scores = clf.decision_function(x_ev).reshape(eval_shape).astype(np.float64)
        out.append(({"C": float(c)}, scores))
    return out


def fit_select(
    feat: dict[str, Any],
    rels: dict[str, dict[int, int | float]],
    splits: dict[str, list[str]],
) -> dict[str, Any]:
    train_qids = _validate_split_qids(feat, splits, "train")
    dev_qids = _validate_split_qids(feat, splits, "dev")

    dvec = np.asarray(feat["dvec"], dtype=np.float32)
    n_docs = int(dvec.shape[0])
    train_ids = np.asarray(feat["train_ids"], dtype=np.int64)
    dev_ids = np.asarray(feat["dev_ids"], dtype=np.int64)
    train_qvec = np.asarray(feat["train_qvec"], dtype=np.float32)
    dev_qvec = np.asarray(feat["dev_qvec"], dtype=np.float32)

    train_gains, _ = judgments(train_qids, train_ids, rels)
    y_train = (train_gains.ravel() > 0.0).astype(int)
    dev_gains, dev_ideal = judgments(dev_qids, dev_ids, rels)

    x_log_tr = base_features(feat["train_dense"], feat["train_bm25"])
    x_log_dev = base_features(feat["dev_dense"], feat["dev_bm25"])
    head_log = fit_head(x_log_tr, y_train)
    log_tr_m = head_log.decision_function(x_log_tr).astype(np.float64)
    log_dev_m = head_log.decision_function(x_log_dev).reshape(dev_ids.shape).astype(np.float64)

    x_sota_tr = sota_features(feat["train_dense"], feat["train_bm25"], feat["train_sota"])
    x_sota_dev = sota_features(feat["dev_dense"], feat["dev_bm25"], feat["dev_sota"])
    head_sota = fit_head(x_sota_tr, y_train)
    sota_tr_m = head_sota.decision_function(x_sota_tr).astype(np.float64)
    sota_dev_m = head_sota.decision_function(x_sota_dev).reshape(dev_ids.shape).astype(np.float64)

    qd_train = np.repeat(train_qvec, train_ids.shape[1], axis=0) * dvec[train_ids.ravel()]
    qd_dev = np.repeat(dev_qvec, dev_ids.shape[1], axis=0) * dvec[dev_ids.ravel()]
    train_dict = {"ids": train_ids, "qvec": train_qvec}
    dev_dict = {"ids": dev_ids, "qvec": dev_qvec}

    result: dict[str, Any] = {}
    for base_name, tr_m, dev_m in (
        ("logistic", log_tr_m, log_dev_m),
        ("sota_cal", sota_tr_m, sota_dev_m),
    ):
        doc_mem = DocMemory(train_ids, train_qvec, y_train, tr_m, n_docs)

        fast_cands: list[tuple[dict[str, float], np.ndarray]] = []
        corr_cache: dict[tuple[float, float], np.ndarray] = {}
        for beta in BETAS:
            for tau in TAUS:
                corr = doc_mem.correction(dev_ids, dev_qvec, beta, tau)
                corr_cache[(beta, tau)] = corr
                for alpha in ALPHAS:
                    fast_cands.append(
                        ({"alpha": float(alpha), "beta": float(beta), "tau": float(tau)}, dev_m + alpha * corr)
                    )
        sel_fast = select_config(fast_cands, dev_m, dev_gains, dev_ideal, guard=True)
        fast_beta = float(sel_fast["params"]["beta"])
        fast_tau = float(sel_fast["params"]["tau"])
        fast_alpha = float(sel_fast["params"]["alpha"]) if sel_fast["active"] else 0.0
        fast_dev_scores = (
            dev_m + fast_alpha * corr_cache[(fast_beta, fast_tau)]
            if sel_fast["active"]
            else dev_m
        )

        doc_corr = doc_mem.correction(dev_ids, dev_qvec, beta=0.0, tau=-1.0)
        doc_cands = [
            ({"scale": float(s)}, dev_m + s * doc_corr)
            for s in (0.0,) + ALPHAS
        ]
        sel_doc = select_config(doc_cands, dev_m, dev_gains, dev_ideal, guard=False)

        pair_res, knn_logit = pair_terms(train_dict, y_train, tr_m, dev_dict, dev_m, dvec)
        pair_cands = [({"scale": float(s)}, dev_m + s * pair_res) for s in ALPHAS]
        sel_pair = select_config(pair_cands, dev_m, dev_gains, dev_ideal, guard=False)

        knn_cands = [({"scale": float(s)}, dev_m + s * knn_logit) for s in ALPHAS]
        sel_knn = select_config(knn_cands, dev_m, dev_gains, dev_ideal, guard=False)

        hyb_cands: list[tuple[dict[str, float], np.ndarray]] = []
        for tau_q in TAUS:
            gate = query_gate(dev_qvec, train_qvec, tau_q)
            gated_pair = gate[:, None] * pair_res
            for gamma in ALPHAS:
                hyb_cands.append(
                    ({"gamma": float(gamma), "tau_q": float(tau_q)}, fast_dev_scores + gamma * gated_pair)
                )
        sel_hyb = select_config(hyb_cands, fast_dev_scores, dev_gains, dev_ideal, guard=True)
        hyb_gamma = float(sel_hyb["params"]["gamma"]) if sel_hyb["active"] else 0.0
        hyb_tau_q = float(sel_hyb["params"]["tau_q"])

        ridge_cands = _fit_ridge(
            tr_m, qd_train, y_train, dev_m, qd_dev, RIDGE_C, dev_ids.shape
        )
        sel_ridge = select_config(ridge_cands, dev_m, dev_gains, dev_ideal, guard=False)

        result[base_name] = {
            "fast": {
                "active": bool(sel_fast["active"]),
                "alpha": fast_alpha,
                "beta": fast_beta,
                "tau": fast_tau,
                "dev_base": sel_fast["dev_base"],
                "dev_best": sel_fast["dev_best"],
                "dev_delta": sel_fast["dev_delta"],
            },
            "hybrid": {
                "active": bool(sel_hyb["active"]),
                "gamma": hyb_gamma,
                "tau_q": hyb_tau_q,
                "dev_base": sel_hyb["dev_base"],
                "dev_best": sel_hyb["dev_best"],
                "dev_delta": sel_hyb["dev_delta"],
            },
            "pair": {"scale": float(sel_pair["params"]["scale"])},
            "knn": {"scale": float(sel_knn["params"]["scale"])},
            "doc_lookup": {"scale": float(sel_doc["params"]["scale"])},
            "ridge": {"C": float(sel_ridge["params"]["C"])},
        }

    return result


def _stage_record(
    wall_s: float,
    cpu_s: float,
    queries: int,
    pairs: int,
    device: str = "cpu",
    extrapolated: bool = False,
) -> dict[str, Any]:
    return {
        "wall_s": float(wall_s),
        "cpu_s": float(cpu_s),
        "device": device,
        "queries": int(queries),
        "pairs": int(pairs),
        "extrapolated": bool(extrapolated),
    }


def _time_once(fn):
    w0 = perf_counter()
    c0 = process_time()
    out = fn()
    return out, perf_counter() - w0, process_time() - c0


def _time_median(fn, repeats: int = 5):
    runs = []
    out = None
    for _ in range(repeats):
        out, w, c = _time_once(fn)
        runs.append((w, c))
    runs.sort(key=lambda pair: pair[0])
    med_w, med_c = runs[repeats // 2]
    return out, med_w, med_c


def _adapter_nbytes(adapter: RepresentationAdapter) -> int:
    return int(
        sum(v.nbytes for v in vars(adapter).values() if isinstance(v, np.ndarray))
    )


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None:
        return None
    return float(num) / float(den)


def _end_to_end(
    shared: float | None, ce: float | None, lf: float | None
) -> float | None:
    if shared is None or ce is None or lf is None:
        return None
    return float(shared + ce) / float(shared + lf)


_PREP_STAGE_NAMES = (
    "corpus_encoding",
    "query_encoding_test",
    "retrieval_test",
    "sota_scoring_train_dev",
    "minilm_rerank_test_gpu",
    "sota_rerank_test_gpu",
    "minilm_rerank_test_cpu",
    "sota_rerank_test_cpu",
    "bm25_test",
)


def evaluate(
    feat: dict[str, Any],
    rels: dict[str, dict[int, int | float]],
    splits: dict[str, list[str]],
    selection: dict[str, Any],
    prep_timing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    train_qids = _validate_split_qids(feat, splits, "train")
    dev_qids = _validate_split_qids(feat, splits, "dev")
    test_qids = _validate_split_qids(feat, splits, "test")

    dvec = np.asarray(feat["dvec"], dtype=np.float32)
    n_docs = int(len(feat["doc_ids"]))
    if dvec.shape[0] != n_docs:
        raise ValueError("dvec row count must match doc_ids length")

    train_ids = np.asarray(feat["train_ids"], dtype=np.int64)
    test_ids = np.asarray(feat["test_ids"], dtype=np.int64)
    train_qvec = np.asarray(feat["train_qvec"], dtype=np.float32)
    test_qvec = np.asarray(feat["test_qvec"], dtype=np.float32)
    n_train, k_tr = train_ids.shape
    n_test, k_te = test_ids.shape

    train_gains, _ = judgments(train_qids, train_ids, rels)
    y_train = (train_gains.ravel() > 0.0).astype(int)

    # All model fitting and scoring happens before touching test labels.
    stages: dict[str, Any] = {}
    if prep_timing is not None:
        for name in _PREP_STAGE_NAMES:
            stages[name] = copy.deepcopy(prep_timing["stages"][name])
    else:
        for name in _PREP_STAGE_NAMES:
            stages[name] = None

    train_dict = {"ids": train_ids, "qvec": train_qvec}
    test_dict = {"ids": test_ids, "qvec": test_qvec}

    with threadpool_limits(limits=4):
        x_log_tr = base_features(feat["train_dense"], feat["train_bm25"])
        head_log, w, c = _time_once(lambda: fit_head(x_log_tr, y_train))
        stages["logistic_fit"] = _stage_record(w, c, n_train, n_train * k_tr)

        x_sota_tr = sota_features(
            feat["train_dense"], feat["train_bm25"], feat["train_sota"]
        )
        head_sota, w, c = _time_once(lambda: fit_head(x_sota_tr, y_train))
        stages["sota_cal_fit"] = _stage_record(w, c, n_train, n_train * k_tr)

        log_tr_m = head_log.decision_function(x_log_tr).astype(np.float64)
        sota_tr_m = head_sota.decision_function(x_sota_tr).astype(np.float64)

        log_test_m, w, c = _time_median(
            lambda: head_log.decision_function(
                base_features(feat["test_dense"], feat["test_bm25"])
            )
            .reshape(test_ids.shape)
            .astype(np.float64)
        )
        stages["logistic_score_test"] = _stage_record(w, c, n_test, n_test * k_te)

        sota_test_m, w, c = _time_median(
            lambda: head_sota.decision_function(
                sota_features(feat["test_dense"], feat["test_bm25"], feat["test_sota"])
            )
            .reshape(test_ids.shape)
            .astype(np.float64)
        )
        stages["sota_cal_score_test"] = _stage_record(w, c, n_test, n_test * k_te)

        doc_mem_log, w, c = _time_once(
            lambda: DocMemory(train_ids, train_qvec, y_train, log_tr_m, n_docs)
        )
        stages["doc_memory_fit"] = _stage_record(w, c, n_train, n_train * k_tr)
        doc_mem_sota = DocMemory(train_ids, train_qvec, y_train, sota_tr_m, n_docs)

        sel_log_fast = selection["logistic"]["fast"]
        raw_fast_log, w, c = _time_median(
            lambda: doc_mem_log.correction(
                test_ids, test_qvec, sel_log_fast["beta"], sel_log_fast["tau"]
            )
        )
        stages["fast_score_test_logistic"] = _stage_record(w, c, n_test, n_test * k_te)

        sel_sota_fast = selection["sota_cal"]["fast"]
        raw_fast_sota, w, c = _time_median(
            lambda: doc_mem_sota.correction(
                test_ids, test_qvec, sel_sota_fast["beta"], sel_sota_fast["tau"]
            )
        )
        stages["fast_score_test_sota_cal"] = _stage_record(w, c, n_test, n_test * k_te)

        pair_adapter_log, w, c = _time_once(
            lambda: _fit_pair_adapter(train_dict, y_train, log_tr_m, dvec)
        )
        stages["pair_memory_fit"] = _stage_record(w, c, n_train, n_train * k_tr)

        (pair_res_log, knn_log), w, c = _time_median(
            lambda: _score_pair_adapter(
                pair_adapter_log, y_train, test_dict, log_test_m, dvec
            )
        )
        stages["pair_score_test"] = _stage_record(w, c, n_test, n_test * k_te)

        pair_memory_bytes = _adapter_nbytes(pair_adapter_log)

        # Single-query latency sample under threadpool_limits(4).
        qid_to_idx = {q: i for i, q in enumerate(test_qids)}
        if prep_timing is not None:
            sample_qids = list(prep_timing["latency_sample"]["qids"])
            sample_idx = [qid_to_idx[q] for q in sample_qids]
        else:
            ranked_qids = sorted(
                test_qids,
                key=lambda q: hashlib.sha256(q.encode("utf-8")).hexdigest(),
            )[: min(16, n_test)]
            sample_idx = [qid_to_idx[q] for q in ranked_qids]

        head_ms_samples = []
        fast_ms_samples = []
        pair_ms_samples = []
        test_dense_arr = np.asarray(feat["test_dense"], dtype=np.float64)
        test_bm25_arr = np.asarray(feat["test_bm25"], dtype=np.float64)
        for idx in sample_idx:
            sl = slice(idx, idx + 1)
            t0 = perf_counter()
            head_log.decision_function(
                base_features(test_dense_arr[sl], test_bm25_arr[sl])
            )
            head_ms_samples.append(1000.0 * (perf_counter() - t0))

            t0 = perf_counter()
            doc_mem_log.correction(
                test_ids[sl], test_qvec[sl], sel_log_fast["beta"], sel_log_fast["tau"]
            )
            fast_ms_samples.append(1000.0 * (perf_counter() - t0))

            t0 = perf_counter()
            _score_pair_adapter(
                pair_adapter_log,
                y_train,
                {"ids": test_ids[sl], "qvec": test_qvec[sl]},
                log_test_m[sl],
                dvec,
            )
            pair_ms_samples.append(1000.0 * (perf_counter() - t0))

        pair_adapter_log = None

        pair_res_sota, knn_sota = pair_terms(
            train_dict, y_train, sota_tr_m, test_dict, sota_test_m, dvec
        )

        qd_train = np.repeat(train_qvec, k_tr, axis=0) * dvec[train_ids.ravel()]
        qd_test = np.repeat(test_qvec, k_te, axis=0) * dvec[test_ids.ravel()]
        log_ridge_scores = _fit_ridge(
            log_tr_m,
            qd_train,
            y_train,
            log_test_m,
            qd_test,
            (float(selection["logistic"]["ridge"]["C"]),),
            test_ids.shape,
        )[0][1]
        sota_ridge_scores = _fit_ridge(
            sota_tr_m,
            qd_train,
            y_train,
            sota_test_m,
            qd_test,
            (float(selection["sota_cal"]["ridge"]["C"]),),
            test_ids.shape,
        )[0][1]

    doc_lookup_log = doc_mem_log.correction(test_ids, test_qvec, beta=0.0, tau=-1.0)
    doc_lookup_sota = doc_mem_sota.correction(test_ids, test_qvec, beta=0.0, tau=-1.0)

    if sel_log_fast["active"]:
        log_fast_scores = log_test_m + float(sel_log_fast["alpha"]) * raw_fast_log
    else:
        log_fast_scores = log_test_m.copy()

    sel_log_hyb = selection["logistic"]["hybrid"]
    if sel_log_hyb["active"]:
        gate_log = query_gate(test_qvec, train_qvec, sel_log_hyb["tau_q"])
        log_hyb_scores = (
            log_fast_scores + float(sel_log_hyb["gamma"]) * gate_log[:, None] * pair_res_log
        )
    else:
        log_hyb_scores = log_fast_scores.copy()

    if sel_sota_fast["active"]:
        sota_fast_scores = sota_test_m + float(sel_sota_fast["alpha"]) * raw_fast_sota
    else:
        sota_fast_scores = sota_test_m.copy()

    sel_sota_hyb = selection["sota_cal"]["hybrid"]
    if sel_sota_hyb["active"]:
        gate_sota = query_gate(test_qvec, train_qvec, sel_sota_hyb["tau_q"])
        sota_hyb_scores = (
            sota_fast_scores
            + float(sel_sota_hyb["gamma"]) * gate_sota[:, None] * pair_res_sota
        )
    else:
        sota_hyb_scores = sota_fast_scores.copy()

    scores: dict[str, np.ndarray] = {
        "bge": np.asarray(feat["test_dense"], dtype=np.float64),
        "minilm": np.asarray(feat["test_minilm"], dtype=np.float64),
        "sota": np.asarray(feat["test_sota"], dtype=np.float64),
        "logistic": log_test_m,
        "logistic_ridge": log_ridge_scores,
        "logistic_knn": log_test_m + float(selection["logistic"]["knn"]["scale"]) * knn_log,
        "logistic_doc_lookup": log_test_m
        + float(selection["logistic"]["doc_lookup"]["scale"]) * doc_lookup_log,
        "logistic_pair": log_test_m
        + float(selection["logistic"]["pair"]["scale"]) * pair_res_log,
        "logistic_fast": log_fast_scores,
        "logistic_hybrid": log_hyb_scores,
        "sota_cal": sota_test_m,
        "sota_cal_ridge": sota_ridge_scores,
        "sota_cal_knn": sota_test_m
        + float(selection["sota_cal"]["knn"]["scale"]) * knn_sota,
        "sota_cal_doc_lookup": sota_test_m
        + float(selection["sota_cal"]["doc_lookup"]["scale"]) * doc_lookup_sota,
        "sota_cal_pair": sota_test_m
        + float(selection["sota_cal"]["pair"]["scale"]) * pair_res_sota,
        "sota_cal_fast": sota_fast_scores,
        "sota_cal_hybrid": sota_hyb_scores,
    }

    # Now evaluate against test labels (strictly after all scores are finalised).
    test_gains, test_ideal = judgments(test_qids, test_ids, rels)
    per_query = {arm: ndcg_at_10(scores[arm], test_gains, test_ideal) for arm in ARMS}
    ndcg10 = {arm: float(per_query[arm].mean()) for arm in ARMS}
    seen = seen_mask(test_qids, train_qids, rels)
    unseen = ~seen

    subgroups = {
        "seen": {
            "queries": int(seen.sum()),
            "ndcg10": {arm: float(per_query[arm][seen].mean()) for arm in ARMS}
            if seen.any()
            else None,
        },
        "unseen": {
            "queries": int(unseen.sum()),
            "ndcg10": {arm: float(per_query[arm][unseen].mean()) for arm in ARMS}
            if unseen.any()
            else None,
        },
    }

    paired: dict[str, dict[str, Any]] = {}
    for a, b in COMPARISONS:
        diff = per_query[a] - per_query[b]
        paired[comparison_key(a, b)] = {
            "all": paired_bootstrap(diff),
            "seen": paired_bootstrap(diff[seen]) if seen.any() else None,
            "unseen": paired_bootstrap(diff[unseen]) if unseen.any() else None,
        }

    corrections = {
        "logistic_fast": scores["logistic_fast"] - scores["logistic"],
        "sota_cal_fast": scores["sota_cal_fast"] - scores["sota_cal"],
    }

    activation: dict[str, dict[str, Any]] = {}
    for arm_name, active_flag, diff in (
        ("logistic_fast", sel_log_fast["active"], corrections["logistic_fast"]),
        (
            "logistic_hybrid",
            sel_log_hyb["active"],
            scores["logistic_hybrid"] - scores["logistic_fast"],
        ),
        ("sota_cal_fast", sel_sota_fast["active"], corrections["sota_cal_fast"]),
        (
            "sota_cal_hybrid",
            sel_sota_hyb["active"],
            scores["sota_cal_hybrid"] - scores["sota_cal_fast"],
        ),
    ):
        nz = diff != 0.0
        activation[arm_name] = {
            "active": bool(active_flag),
            "nonzero_candidate_rate": float(nz.mean()) if nz.size > 0 else 0.0,
            "nonzero_query_rate": float(nz.any(axis=1).mean()) if n_test > 0 else 0.0,
        }

    in_mem_docs = np.zeros(n_docs, dtype=bool)
    in_mem_docs[train_ids.ravel()] = True
    in_memory = in_mem_docs[test_ids]

    nn_sim = (
        np.asarray(test_qvec, dtype=np.float64)
        @ np.asarray(train_qvec, dtype=np.float64).T
    ).max(axis=1)

    ablations = {
        "logistic_fast_promote_only": ndcg_at_10(
            scores["logistic"] + np.maximum(corrections["logistic_fast"], 0.0),
            test_gains,
            test_ideal,
        ),
        "logistic_fast_demote_only": ndcg_at_10(
            scores["logistic"] + np.minimum(corrections["logistic_fast"], 0.0),
            test_gains,
            test_ideal,
        ),
        "sota_cal_fast_promote_only": ndcg_at_10(
            scores["sota_cal"] + np.maximum(corrections["sota_cal_fast"], 0.0),
            test_gains,
            test_ideal,
        ),
        "sota_cal_fast_demote_only": ndcg_at_10(
            scores["sota_cal"] + np.minimum(corrections["sota_cal_fast"], 0.0),
            test_gains,
            test_ideal,
        ),
    }

    fast_adapter_cpu = 1000.0 * stages["fast_score_test_logistic"]["wall_s"] / n_test
    pair_cpu = 1000.0 * stages["pair_score_test"]["wall_s"] / n_test

    med_head_ms = float(np.median(head_ms_samples)) if head_ms_samples else 0.0
    med_fast_ms = float(np.median(fast_ms_samples)) if fast_ms_samples else 0.0
    med_pair_ms = float(np.median(pair_ms_samples)) if pair_ms_samples else 0.0

    if prep_timing is not None:
        shared_first_stage = (
            1000.0
            * (
                stages["query_encoding_test"]["wall_s"]
                + stages["retrieval_test"]["wall_s"]
            )
            / n_test
        )
        minilm_gpu = 1000.0 * stages["minilm_rerank_test_gpu"]["wall_s"] / n_test
        sota_gpu = 1000.0 * stages["sota_rerank_test_gpu"]["wall_s"] / n_test
        minilm_cpu = 1000.0 * stages["minilm_rerank_test_cpu"]["wall_s"] / 16.0
        sota_cpu = 1000.0 * stages["sota_rerank_test_cpu"]["wall_s"] / 16.0
        logistic_cpu = (
            1000.0
            * (stages["bm25_test"]["wall_s"] + stages["logistic_score_test"]["wall_s"])
            / n_test
        )
        logistic_fast_cpu = logistic_cpu + fast_adapter_cpu

        prep_med = prep_timing["latency_sample"]["median_ms"]
        lat_logistic_cpu = float(prep_med["bm25_cpu"]) + med_head_ms
        latency_median_ms = {
            "shared_first_stage": float(prep_med["shared_first_stage"]),
            "minilm_gpu": float(prep_med["minilm_gpu"]),
            "sota_gpu": float(prep_med["sota_gpu"]),
            "minilm_cpu": float(prep_med["minilm_cpu"]),
            "sota_cpu": float(prep_med["sota_cpu"]),
            "logistic_cpu": float(lat_logistic_cpu),
            "logistic_fast_cpu": float(lat_logistic_cpu + med_fast_ms),
            "fast_adapter_cpu": float(med_fast_ms),
            "pair_cpu": float(med_pair_ms),
        }
        prep_mem = prep_timing["memory_bytes"]
        memory_bytes = {
            "peak_cuda_minilm": int(prep_mem["peak_cuda_minilm"]),
            "peak_cuda_sota": int(prep_mem["peak_cuda_sota"]),
            "weights_minilm": int(prep_mem["weights_minilm"]),
            "weights_sota": int(prep_mem["weights_sota"]),
            "doc_memory": int(doc_mem_log.nbytes),
            "pair_memory": int(pair_memory_bytes),
        }
    else:
        shared_first_stage = None
        minilm_gpu = None
        sota_gpu = None
        minilm_cpu = None
        sota_cpu = None
        logistic_cpu = None
        logistic_fast_cpu = None
        latency_median_ms = {
            "shared_first_stage": None,
            "minilm_gpu": None,
            "sota_gpu": None,
            "minilm_cpu": None,
            "sota_cpu": None,
            "logistic_cpu": None,
            "logistic_fast_cpu": None,
            "fast_adapter_cpu": float(med_fast_ms),
            "pair_cpu": float(med_pair_ms),
        }
        memory_bytes = {
            "peak_cuda_minilm": None,
            "peak_cuda_sota": None,
            "weights_minilm": None,
            "weights_sota": None,
            "doc_memory": int(doc_mem_log.nbytes),
            "pair_memory": int(pair_memory_bytes),
        }

    per_query_ms = {
        "shared_first_stage": shared_first_stage,
        "minilm_gpu": minilm_gpu,
        "sota_gpu": sota_gpu,
        "minilm_cpu": minilm_cpu,
        "sota_cpu": sota_cpu,
        "logistic_cpu": logistic_cpu,
        "logistic_fast_cpu": logistic_fast_cpu,
        "fast_adapter_cpu": float(fast_adapter_cpu),
        "pair_cpu": float(pair_cpu),
    }

    speedup = {
        "logistic_vs_minilm_gpu": _ratio(minilm_gpu, logistic_cpu),
        "logistic_vs_sota_gpu": _ratio(sota_gpu, logistic_cpu),
        "logistic_fast_vs_minilm_gpu": _ratio(minilm_gpu, logistic_fast_cpu),
        "logistic_fast_vs_sota_gpu": _ratio(sota_gpu, logistic_fast_cpu),
        "logistic_fast_vs_minilm_cpu": _ratio(minilm_cpu, logistic_fast_cpu),
        "logistic_fast_vs_sota_cpu": _ratio(sota_cpu, logistic_fast_cpu),
        "minilm_gpu_vs_cpu": _ratio(minilm_cpu, minilm_gpu),
        "sota_gpu_vs_cpu": _ratio(sota_cpu, sota_gpu),
        "fast_adapter_vs_pair": _ratio(pair_cpu, fast_adapter_cpu),
        "end_to_end_logistic_fast_vs_minilm_gpu": _end_to_end(
            shared_first_stage, minilm_gpu, logistic_fast_cpu
        ),
        "end_to_end_logistic_fast_vs_sota_gpu": _end_to_end(
            shared_first_stage, sota_gpu, logistic_fast_cpu
        ),
    }

    pos_counts = np.array(
        [sum(1 for g in rels.get(q, {}).values() if g > 0) for q in test_qids],
        dtype=np.float64,
    )
    recalls = np.zeros(n_test, dtype=np.float64)
    np.divide(
        np.count_nonzero(test_gains > 0.0, axis=1),
        pos_counts,
        out=recalls,
        where=pos_counts > 0.0,
    )

    p_primary = paired[comparison_key("sota_cal_fast", "sota_cal")]
    p_secondary = paired[comparison_key("sota_cal_hybrid", "sota_cal")]
    win_a_block = {
        "primary": win_a(p_primary["all"], p_primary["seen"], p_primary["unseen"]),
        "secondary": win_a(p_secondary["all"], p_secondary["seen"], p_secondary["unseen"]),
    }
    win_b_block = win_b(
        ndcg10,
        {"seen": subgroups["seen"]["ndcg10"], "unseen": subgroups["unseen"]["ndcg10"]},
        None if prep_timing is None else per_query_ms,
        paired[comparison_key("logistic_fast", "logistic")]["all"],
    )

    signals_block = {
        "logistic_fast": signals(
            scores["logistic"],
            corrections["logistic_fast"],
            test_gains,
            test_ideal,
            in_memory,
            nn_sim,
            sota_scores=None,
        ),
        "sota_cal_fast": signals(
            scores["sota_cal"],
            corrections["sota_cal_fast"],
            test_gains,
            test_ideal,
            in_memory,
            nn_sim,
            sota_scores=scores["sota"],
        ),
    }

    summary = {
        "documents": n_docs,
        "queries": {
            "train": int(len(train_qids)),
            "dev": int(len(dev_qids)),
            "test": int(len(test_qids)),
        },
        "train_pairs": int(train_ids.size),
        "train_positives": int(y_train.sum()),
        "recall30": float(recalls.mean()),
        "oracle_ndcg10": float(ndcg_at_10(test_gains, test_gains, test_ideal).mean()),
        "no_positive_retrieved": int(((test_gains > 0.0).sum(axis=1) == 0).sum()),
        "ndcg10": ndcg10,
        "subgroups": subgroups,
        "paired": paired,
        "selection": copy.deepcopy(selection),
        "activation": activation,
        "win_a": win_a_block,
        "win_b": win_b_block,
        "signals": signals_block,
        "compute": {
            "stages": stages,
            "per_query_ms": per_query_ms,
            "latency_sample": {
                "queries": int(len(sample_idx)),
                "median_ms": latency_median_ms,
            },
            "speedup": speedup,
            "memory_bytes": memory_bytes,
        },
    }

    margins = {
        "y_train": y_train.astype(np.int8),
        "logistic_train": log_tr_m.astype(np.float64),
        "sota_cal_train": sota_tr_m.astype(np.float64),
        "logistic_test": log_test_m.ravel().astype(np.float64),
        "sota_cal_test": sota_test_m.ravel().astype(np.float64),
    }

    return {
        "summary": summary,
        "scores": scores,
        "per_query": per_query,
        "seen": seen,
        "corrections": corrections,
        "in_memory": in_memory,
        "nn_sim": nn_sim,
        "ablations": ablations,
        "margins": margins,
    }
