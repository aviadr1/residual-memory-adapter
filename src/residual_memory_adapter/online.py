"""Online localized residual-memory adapter for frozen GBDTs (ResidualMemoryAdapter).

Wraps a frozen GBDT (LightGBM, CatBoost, XGBoost, or scikit-learn tree ensemble)
with a CPU-native streaming residual adapter:
  1. Frozen base model: zero tree mutation and instant rollback via ``disable()``.
  2. Hierarchical global-local decomposition: recency-weighted online global
     recalibration removes global base-rate / scale shift before localized
     kernel correction.
  3. Pseudo-Huber local IRLS (binary) and weighted ridge residual averaging
     (regression) over tree-leaf and feature-space neighbors, mitigating
     confident-margin Hessian collapse and L2 anchor bias on flipped slices.
  4. Unanchored isotropic local experts (``escape_iso_*``) to allow recovery
     when boundary rotation misaligns frozen GBDT split geometry.
  5. Heuristic lag tempering under delayed feedback: tracks drift velocity
     between fast and medium global recalibrators and damps extrapolation when
     labels lag behind queries (no-op at zero lag or zero drift).
  6. Multi-horizon expert aggregation via tempered Discounted Fixed-Share
     (binary) / Hedge or optional error-Gram mixing (regression), delayed
     feedback support, selective eviction of buffered rows (``evict(ids)``),
     and neighborhood diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .core import (
    CachedLeafEmbedder,
    _apply_aniso_scaler,
    _exact_topk_candidates,
    _fit_aniso_scaler,
    extract_feature_gain,
    extract_leaves,
    predict_base_value,
    sigmoid,
)


@dataclass(frozen=True)
class _ExpertSpec:
    name: str
    kind: str  # "frozen", "global", "local", "escape"
    global_hl: float
    local_hl: float = 0.0
    kappa: float = 0.0
    isig: float = 0.0
    lam: float = 1.0


DEFAULT_EXPERTS: tuple[_ExpertSpec, ...] = (
    _ExpertSpec("frozen_base", "frozen", global_hl=0.0),
    _ExpertSpec("global_fast", "global", global_hl=200.0),
    _ExpertSpec("global_med", "global", global_hl=800.0),
    # Raw-anchored local experts: surgical localized repair without polluting intact slices
    _ExpertSpec("local_raw_tree_fast", "local", global_hl=0.0, local_hl=200.0, kappa=20.0, isig=0.0, lam=0.8),
    _ExpertSpec("local_raw_hyb_med", "local", global_hl=0.0, local_hl=600.0, kappa=16.0, isig=6.0, lam=1.2),
    # Hierarchical global+local experts: optimal under simultaneous global + localized drift
    _ExpertSpec("local_fast_tree", "local", global_hl=200.0, local_hl=150.0, kappa=20.0, isig=0.0, lam=0.8),
    _ExpertSpec("local_fast_hyb", "local", global_hl=200.0, local_hl=150.0, kappa=16.0, isig=6.0, lam=0.8),
    _ExpertSpec("local_med_tree", "local", global_hl=500.0, local_hl=500.0, kappa=18.0, isig=0.0, lam=1.2),
    _ExpertSpec("local_med_hyb", "local", global_hl=500.0, local_hl=500.0, kappa=16.0, isig=6.0, lam=1.2),
    _ExpertSpec("local_slow_hyb", "local", global_hl=1600.0, local_hl=2000.0, kappa=16.0, isig=6.0, lam=2.5),
    # Unanchored isotropic local-empirical escape-hatch experts: recover from severe boundary
    # rotation where frozen tree splits & gain weights no longer align with drifting axes.
    _ExpertSpec("escape_iso_fast", "escape", global_hl=0.0, local_hl=250.0, isig=12.0, lam=1.0),
    _ExpertSpec("escape_iso_med", "escape", global_hl=0.0, local_hl=800.0, isig=8.0, lam=1.5),
)


def _apply_iso_scaler(X: np.ndarray, scaler) -> np.ndarray:
    """Isotropic robust arcsinh standardization (no GBDT feature-gain weighting)."""
    if scaler is None:
        return np.zeros((X.shape[0], 0), dtype=np.float32)
    num_cols, med, sc, _ = scaler
    Xn = np.asarray(X[:, num_cols], dtype=np.float64)
    Xi = np.where(np.isnan(Xn), med[None, :], Xn)
    Z = 3.0 * np.arcsinh(((Xi - med[None, :]) / sc[None, :]) / 3.0)
    return Z.astype(np.float32)


def _exact_topk_iso(
    Z_q: np.ndarray,
    Z_ref: np.ndarray,
    k_iso: int = 64,
    bs: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast batched exact top-k squared Euclidean retrieval in isotropic feature space."""
    nq, nref = Z_q.shape[0], Z_ref.shape[0]
    k = min(k_iso, nref)
    dim = max(Z_q.shape[1], 1)
    sq_ref = np.sum(Z_ref ** 2, axis=1)
    idx_out = np.empty((nq, k), dtype=np.int32)
    d2_out = np.empty((nq, k), dtype=np.float32)
    for s in range(0, nq, bs):
        e = min(s + bs, nq)
        m = e - s
        Zq = Z_q[s:e]
        sq_q = np.sum(Zq ** 2, axis=1)
        D2 = np.maximum(sq_q[:, None] + sq_ref[None, :] - 2.0 * (Zq @ Z_ref.T), 0.0) / dim
        if k >= nref:
            cands = np.broadcast_to(np.arange(nref, dtype=np.int32)[None, :], (m, nref))
        else:
            cands = np.argpartition(D2, k - 1, axis=1)[:, :k].astype(np.int32)
        rows_ar = np.arange(m)[:, None]
        idx_out[s:e] = cands
        d2_out[s:e] = D2[rows_ar, cands].astype(np.float32)
    return idx_out, d2_out


def exact_local_irls_step(
    W: np.ndarray,
    y_nb: np.ndarray,
    m_nb: np.ndarray,
    lam: float = 1.0,
    n_iter: int = 5,
    clip_r: float = 9.0,
    tau: float = 1.5,
) -> np.ndarray:
    """Vectorized damped exact local-likelihood IRLS with strictly convex Pseudo-Huber prior.

    Solves for each query row:
        min_r  sum_i W_i * BCE(y_i, m_nb_i + r) + lam * tau^2 * (sqrt(1 + (r / tau)^2) - 1)

    Two critical mathematical properties:
      1. Re-evaluating p(m_nb + r) and h = p(1 - p) at every iteration prevents the
         confident-margin Hessian collapse that breaks 1-step local Newton under abrupt flips.
      2. The strictly convex Pseudo-Huber prior behaves identically to L2 ridge (0.5 * lam * r^2)
         near r = 0 (zero-harm shrinkage on intact/stationary regions), while bounding the restoring
         gradient at |P'(r)| <= lam * tau so confident flipped slices (e.g. m0 = +5 -> -5) are
         not stalled by linear L2 anchor bias.
    """
    r = np.zeros(W.shape[0], dtype=np.float64)
    inv_t2 = 1.0 / max(tau * tau, 1e-6)
    for _ in range(n_iter):
        p = sigmoid(m_nb + r[:, None])
        s = np.sqrt(1.0 + (r * r) * inv_t2)
        g_prior = lam * r / s
        h_prior = lam / (s * s * s)
        g = np.sum(W * (y_nb - p), axis=1) - g_prior
        h = np.sum(W * np.maximum(p * (1.0 - p), 1e-4), axis=1) + h_prior + 1e-4
        step = np.clip(g / h, -3.0, 3.0)
        r = np.clip(r + step, -clip_r, clip_r)
    return r


def _fit_global_recal_binary(
    m0: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    half_life: float,
    init_ab: np.ndarray,
    l2: float = 1e-3,
) -> np.ndarray:
    """Recency-weighted online Platt calibration a * m0 + b with L2 prior toward (1, 0)."""
    if len(y) < 20:
        return np.array([1.0, 0.0], dtype=np.float64)
    decay = math.log(2.0) / max(half_life, 1.0)
    t_now = float(np.max(t))
    w = np.exp(-decay * np.maximum(t_now - t, 0.0)).astype(np.float64)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return np.array([1.0, 0.0], dtype=np.float64)
    w /= w_sum

    # Fast 6-step damped 2D Newton (much faster & more exact than Nelder-Mead!)
    ab = init_ab.astype(np.float64).copy()
    for _ in range(6):
        z = np.clip(ab[0] * m0 + ab[1], -30.0, 30.0)
        p = sigmoid(z)
        err = p - y
        h = np.maximum(p * (1.0 - p), 1e-5)
        g0 = float(np.sum(w * err * m0)) + l2 * (ab[0] - 1.0)
        g1 = float(np.sum(w * err)) + l2 * ab[1]
        h00 = float(np.sum(w * h * m0 * m0)) + l2
        h01 = float(np.sum(w * h * m0))
        h11 = float(np.sum(w * h)) + l2
        det = h00 * h11 - h01 * h01
        if det <= 1e-12:
            break
        d0 = (h11 * g0 - h01 * g1) / det
        d1 = (-h01 * g0 + h00 * g1) / det
        ab[0] = float(np.clip(ab[0] - np.clip(d0, -1.0, 1.0), 0.05, 4.0))
        ab[1] = float(np.clip(ab[1] - np.clip(d1, -1.5, 1.5), -6.0, 6.0))
        if abs(d0) + abs(d1) < 1e-5:
            break
    return ab


def _fit_global_recal_regression(
    m0: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    half_life: float,
    l2: float = 1e-2,
) -> np.ndarray:
    """Closed-form recency-weighted ridge recalibration a * m0 + b with prior toward (1, 0)."""
    if len(y) < 20:
        return np.array([1.0, 0.0], dtype=np.float64)
    decay = math.log(2.0) / max(half_life, 1.0)
    t_now = float(np.max(t))
    w = np.exp(-decay * np.maximum(t_now - t, 0.0)).astype(np.float64)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return np.array([1.0, 0.0], dtype=np.float64)
    w /= w_sum

    # Solve min_{a, b} sum w_i (a*m0_i + b - y_i)^2 + l2*((a-1)^2 + b^2)
    h00 = float(np.sum(w * m0 * m0)) + l2
    h01 = float(np.sum(w * m0))
    h11 = 1.0 + l2
    r0 = float(np.sum(w * m0 * y)) + l2
    r1 = float(np.sum(w * y))
    det = h00 * h11 - h01 * h01
    if det <= 1e-12:
        return np.array([1.0, 0.0], dtype=np.float64)
    a = float(np.clip((h11 * r0 - h01 * r1) / det, 0.0, 4.0))
    b = float((-h01 * r0 + h00 * r1) / det)
    return np.array([a, b], dtype=np.float64)


def _fit_gram_weights(gram: np.ndarray, initial: np.ndarray) -> np.ndarray:
    """Minimize historical squared mixture loss on the probability simplex."""
    # Subtracting a constant from every entry leaves the simplex optimum unchanged.
    centered = gram - gram[0, 0]
    scale = np.max(np.abs(centered))
    if scale == 0:
        return initial
    normalized = centered / scale
    result = minimize(
        lambda w: (0.5 * w @ normalized @ w, normalized @ w),
        initial,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(initial),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                     "jac": lambda w: np.ones_like(w)},
        options={"maxiter": 80, "ftol": 1e-10},
    )
    candidate = np.clip(result.x, 0, 1)
    mass = candidate.sum()
    if not np.isfinite(mass) or mass <= 0:
        return initial
    candidate /= mass
    if candidate @ normalized @ candidate > initial @ normalized @ initial:
        return initial
    return candidate


class ResidualMemoryAdapter:
    """Zero-Retraining Multi-Horizon Tree-Kernel IRLS Drift-Repair Memory for Frozen GBDTs.

    Parameters
    ----------
    base_model : fitted LightGBM, CatBoost, XGBoost, or scikit-learn tree ensemble
        Frozen production model (never modified or retrained).
    X_init : ndarray of shape (n_init, n_features)
        Representative reference features (e.g., training or validation split) used once to fit
        the anisotropic continuous scaler and cached Johnson-Lindenstrauss leaf projection.
    task : {"binary", "regression"}, default="binary"
        Prediction task.
    cat_features : list of int, optional
        Categorical feature column indices (excluded from continuous distance metric).
    window_size : int, default=5000
        Maximum number of recent labeled observations kept in the bounded sliding memory.
    k_tree : int, default=96
        Top tree-leaf neighbors retrieved per query via cached JL projection.
    k_cont : int, default=64
        Top anisotropic continuous neighbors retrieved per query.
    n_proj : int, default=96
        Johnson-Lindenstrauss projection dimension.
    n_irls : int, default=5
        Number of vectorized exact local IRLS iterations (binary task).
    meta_eta : float, default=0.15
        Fixed tempering learning rate for Discounted Fixed-Share multi-horizon aggregation.
        Tempers log-likelihood updates (fixed ``eta < 1``, not data-driven SafeBayes) to
        dampen posterior overconfidence and whipsawing on temporally autocorrelated streams.
    meta_forgetting : float, default=0.996
        Per-sample exponential discounting factor in Tempered Fixed-Share BMA/Hedge.
        Controls how rapidly the expert mixture adapts to regime switches (~250-row memory).
    fixed_share_rate : float, default=1e-4
        Per-sample switching hazard in continuous-time Fixed-Share mixing: for an update batch
        of `m` rows, `eps_m = 1 - (1 - fixed_share_rate)**m`, making weight dynamics invariant
        to streaming batch size while letting dormant experts wake up rapidly under abrupt drift.
    regression_mixture : {"hedge", "gram"}, default="hedge"
        Gram fits nonnegative weights summing to one using paired forecast
        errors, discounted per observed label with half-life window_size / 4.
        Hedge uses meta_eta, meta_forgetting and fixed_share_rate.
    lag_anchor : {"neutral", "frozen"}, default="neutral"
        Under delayed binary feedback, shrink the combined log odds toward
        zero (neutral) or toward the current row's frozen log odds.
    use_inv_leaf_size : bool, default=False
        If True, weights tree leaves by inverse sqrt leaf population (RF-GAP / TREX style).
    experts : tuple of _ExpertSpec, optional
        Custom multi-horizon expert bank; defaults to `DEFAULT_EXPERTS`.
    seed : int, default=42
        Random seed for deterministic JL projection.
    """

    def __init__(
        self,
        base_model: Any,
        X_init: np.ndarray,
        task: str = "binary",
        cat_features: list[int] | None = None,
        window_size: int = 5000,
        k_tree: int = 96,
        k_cont: int = 64,
        n_proj: int = 96,
        n_irls: int = 5,
        meta_eta: float = 0.15,
        meta_forgetting: float = 0.996,
        fixed_share_rate: float = 1e-4,
        use_inv_leaf_size: bool = False,
        k_iso: int = 64,
        enable_lag_tempering: bool = True,
        experts: tuple[_ExpertSpec, ...] | None = None,
        seed: int = 42,
        regression_mixture: str = "hedge",
        lag_anchor: str = "neutral",
    ):
        if task not in ("binary", "regression"):
            raise ValueError(f"Unsupported task={task!r}; expected 'binary' or 'regression'")
        if lag_anchor not in ("neutral", "frozen") or (task != "binary" and lag_anchor != "neutral"):
            raise ValueError("lag_anchor='frozen' is an opt-in binary setting; default is 'neutral'")
        self.lag_anchor = lag_anchor
        # Settings reused by rebase() when the base model is replaced.
        self._init_kwargs = dict(
            task=task, cat_features=cat_features, window_size=window_size, k_tree=k_tree,
            k_cont=k_cont, n_proj=n_proj, n_irls=n_irls, meta_eta=meta_eta,
            meta_forgetting=meta_forgetting, fixed_share_rate=fixed_share_rate,
            use_inv_leaf_size=use_inv_leaf_size, k_iso=k_iso,
            enable_lag_tempering=enable_lag_tempering, experts=experts, seed=seed,
            regression_mixture=regression_mixture, lag_anchor=lag_anchor,
        )
        X_init = np.asarray(X_init, dtype=np.float32)
        if regression_mixture not in ("hedge", "gram"):
            raise ValueError(f"Unsupported regression_mixture={regression_mixture!r}")
        if regression_mixture == "gram" and task != "regression":
            raise ValueError("The gram mixture requires a regression task")
        self.regression_mixture = regression_mixture
        self.base_model = base_model
        self.task = task
        self.cat_features = sorted(set(cat_features)) if cat_features else []
        self.num_cols = [j for j in range(X_init.shape[1]) if j not in self.cat_features]
        self.window_size = int(window_size)
        self.k_tree = int(k_tree)
        self.k_cont = int(k_cont)
        self.k_iso = int(k_iso)
        self.n_proj = int(n_proj)
        self.n_irls = int(n_irls)
        self.meta_eta = float(meta_eta)
        self.meta_forgetting = float(meta_forgetting)
        self.fixed_share_rate = float(fixed_share_rate)
        self.enable_lag_tempering = bool(enable_lag_tempering)
        self.experts = experts if experts is not None else DEFAULT_EXPERTS
        self._has_escape = any(e.kind == "escape" for e in self.experts) and (len(self.num_cols) > 0)
        self.enabled = True

        # Fit scaler and cached JL leaf embedder ONCE on X_init
        gain = extract_feature_gain(base_model, X_init.shape[1])
        self.scaler_ = _fit_aniso_scaler(X_init, self.num_cols, gain)
        lf_init = extract_leaves(base_model, X_init, self.cat_features)
        self.n_trees_ = lf_init.shape[1]
        self.leaf_dtype_ = np.int16 if int(lf_init.max()) < 30000 else np.int32
        self.embedder_ = CachedLeafEmbedder(
            lf_init, n_proj=self.n_proj, seed=seed, headroom=16, use_inv_leaf_size=use_inv_leaf_size
        )

        # Preallocated contiguous sliding-window memory buffers
        cap = self.window_size
        dz = len(self.num_cols)
        self._lf = np.empty((cap, self.n_trees_), dtype=self.leaf_dtype_)
        self._P = np.empty((cap, self.n_proj), dtype=np.float32)
        self._Za = np.empty((cap, dz), dtype=np.float32)
        self._Ziso = np.empty((cap, dz), dtype=np.float32) if self._has_escape else None
        self._y = np.empty(cap, dtype=np.float64)
        self._m0 = np.empty(cap, dtype=np.float64)
        self._t = np.empty(cap, dtype=np.float64)
        self._ids = np.empty(cap, dtype=np.int64)
        self._alive = np.zeros(cap, dtype=bool)
        self._count = 0
        self._next_t = 0.0
        self._next_id = 0

        # Distinct global recalibration horizons shared across experts
        self._global_hls = sorted({e.global_hl for e in self.experts if e.global_hl > 0.0})
        self.global_ab_: dict[float, np.ndarray] = {
            hl: np.array([1.0, 0.0], dtype=np.float64) for hl in self._global_hls
        }
        # Causal drift-rate variance EMA for MacKay Bayesian predictive lag tempering
        self._drift_var_ema = 0.0

        # Multi-horizon meta-weights (Discounted Fixed-Share BMA / Hedge)
        n_exp = len(self.experts)
        # Initialize with slight prior preference toward frozen/global until local evidence arrives
        init_w = np.ones(n_exp, dtype=np.float64)
        init_w[0] = 2.0
        self.expert_weights_ = init_w / init_w.sum()
        if regression_mixture == "gram":
            self._error_gram = np.zeros((n_exp, n_exp), dtype=np.float64)
        self.n_updates_ = 0
        self._reg_var_ema = 1.0  # online residual variance scale for regression Hedge

    def rebase(
        self,
        base_model: Any,
        X_ref: np.ndarray,
        X_mem: np.ndarray | None = None,
        y_mem: np.ndarray | None = None,
        t_mem: np.ndarray | float | None = None,
        keep_weights: bool = True,
    ) -> "ResidualMemoryAdapter":
        """Re-anchor on a retrained base model, keeping what was learned about the experts.

        Use this when you retrain the base model periodically. Memory is cleared because
        stored residuals were measured against the old model, then refilled from
        ``X_mem, y_mem``. Pass rows the new model did **not** train on, such as its
        early-stopping tail; residuals on training rows are too small and would shrink
        every correction. ``X_ref`` fits the neighbor geometry, as ``X_init`` does in the
        constructor.

        With ``keep_weights=True`` (default) the expert mixture weights and the error
        statistics behind them carry over. Resetting them at every retrain cost 1-3% on
        stationary streams in the retraining benchmark. Global recalibration and the
        drift-rate estimate restart, since they describe the old model's outputs.

        Sample ids returned by earlier ``update`` calls no longer refer to stored rows.
        The enabled/disabled state is preserved.
        """
        weights = self.expert_weights_.copy()
        var_ema = self._reg_var_ema
        gram = getattr(self, "_error_gram", None)
        n_updates = self.n_updates_
        enabled = self.enabled
        self.__init__(base_model, X_ref, **self._init_kwargs)
        if keep_weights:
            self.expert_weights_ = weights
            self._reg_var_ema = var_ema
            self.n_updates_ = n_updates
            if gram is not None:
                self._error_gram = gram
        self.enabled = enabled
        if X_mem is not None:
            if y_mem is None:
                raise ValueError("y_mem is required with X_mem")
            self.update(X_mem, y_mem, t=t_mem, update_meta=False)
        return self

    def disable(self) -> "ResidualMemoryAdapter":
        """Instant feature-flag rollback: returns exact frozen base model predictions."""
        self.enabled = False
        return self

    def enable(self) -> "ResidualMemoryAdapter":
        """Re-enable online drift-repair memory."""
        self.enabled = True
        return self

    @property
    def n_stored(self) -> int:
        return int(np.sum(self._alive[: self._count]))

    def _active_view(self):
        if self._count == 0:
            return None
        mask = self._alive[: self._count]
        if not np.any(mask):
            return None
        if np.all(mask):
            c = self._count
            ziso = self._Ziso[:c] if self._Ziso is not None else None
            return self._lf[:c], self._P[:c], self._Za[:c], ziso, self._y[:c], self._m0[:c], self._t[:c]
        ziso = self._Ziso[: self._count][mask] if self._Ziso is not None else None
        return (
            self._lf[: self._count][mask],
            self._P[: self._count][mask],
            self._Za[: self._count][mask],
            ziso,
            self._y[: self._count][mask],
            self._m0[: self._count][mask],
            self._t[: self._count][mask],
        )

    def _compact_and_append(
        self,
        lf: np.ndarray,
        P: np.ndarray,
        Za: np.ndarray,
        Ziso: np.ndarray | None,
        y: np.ndarray,
        m0: np.ndarray,
        t: np.ndarray,
        sample_ids: np.ndarray,
    ) -> None:
        m = len(y)
        if m == 0:
            return
        cap = self.window_size
        # If incoming batch alone exceeds cap, keep its newest cap rows
        if m >= cap:
            s = m - cap
            self._lf[:] = lf[s:].astype(self.leaf_dtype_, copy=False)
            self._P[:] = P[s:]
            self._Za[:] = Za[s:]
            if self._Ziso is not None and Ziso is not None:
                self._Ziso[:] = Ziso[s:]
            self._y[:] = y[s:]
            self._m0[:] = m0[s:]
            self._t[:] = t[s:]
            self._ids[:] = sample_ids[s:]
            self._alive[:] = True
            self._count = cap
            return

        # Compact out any evicted slots if we would overflow
        if self._count + m > cap:
            alive_mask = self._alive[: self._count]
            n_alive = int(np.sum(alive_mask))
            keep_old = min(n_alive, cap - m)
            if keep_old > 0:
                idx_alive = np.flatnonzero(alive_mask)[-keep_old:]
                self._lf[:keep_old] = self._lf[idx_alive]
                self._P[:keep_old] = self._P[idx_alive]
                self._Za[:keep_old] = self._Za[idx_alive]
                if self._Ziso is not None:
                    self._Ziso[:keep_old] = self._Ziso[idx_alive]
                self._y[:keep_old] = self._y[idx_alive]
                self._m0[:keep_old] = self._m0[idx_alive]
                self._t[:keep_old] = self._t[idx_alive]
                self._ids[:keep_old] = self._ids[idx_alive]
                self._alive[:keep_old] = True
            self._alive[keep_old:] = False
            self._count = keep_old

        c = self._count
        self._lf[c : c + m] = lf.astype(self.leaf_dtype_, copy=False)
        self._P[c : c + m] = P
        self._Za[c : c + m] = Za
        if self._Ziso is not None and Ziso is not None:
            self._Ziso[c : c + m] = Ziso
        self._y[c : c + m] = y
        self._m0[c : c + m] = m0
        self._t[c : c + m] = t
        self._ids[c : c + m] = sample_ids
        self._alive[c : c + m] = True
        self._count = c + m

    def evict(self, sample_ids: np.ndarray | list[int]) -> int:
        """Selectively unlearn/remove specific sample IDs from memory in O(window_size) without touching GBDT."""
        if self._count == 0:
            return 0
        id_set = np.asarray(sample_ids, dtype=np.int64)
        hit = self._alive[: self._count] & np.isin(self._ids[: self._count], id_set)
        n_removed = int(np.sum(hit))
        if n_removed > 0:
            self._alive[: self._count][hit] = False
            self._refit_global_recals()
        return n_removed

    def _refit_global_recals(self) -> None:
        view = self._active_view()
        if view is None:
            for hl in self._global_hls:
                self.global_ab_[hl] = np.array([1.0, 0.0], dtype=np.float64)
            self._drift_var_ema = 0.0
            return
        _, _, _, _, y_ref, m0_ref, t_ref = view
        for hl in self._global_hls:
            if self.task == "binary":
                self.global_ab_[hl] = _fit_global_recal_binary(
                    m0_ref, y_ref, t_ref, hl, self.global_ab_[hl]
                )
            else:
                self.global_ab_[hl] = _fit_global_recal_regression(m0_ref, y_ref, t_ref, hl)

        # Track causal drift-rate variance between fastest & medium global recalibrators
        if self.task == "binary" and len(self._global_hls) >= 2:
            af, bf = self.global_ab_[self._global_hls[0]]
            am, bm = self.global_ab_[self._global_hls[1]]
            dv2 = float((bf - bm) ** 2 + 0.5 * (af - am) ** 2)
            self._drift_var_ema = 0.9 * self._drift_var_ema + 0.1 * dv2

    def _evaluate_experts(
        self,
        X: np.ndarray,
        m0_q: np.ndarray,
        t_query: np.ndarray,
        lf_q: np.ndarray | None = None,
        P_q: np.ndarray | None = None,
        Za_q: np.ndarray | None = None,
        Ziso_q: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Evaluate all experts using shared neighbor retrieval passes.

        Returns
        -------
        expert_preds : ndarray of shape (n_experts, n_query)
            For `task='binary'`: predicted probabilities P(y=1) per expert.
            For `task='regression'`: predicted scalar values per expert.
        diag : dict
            Shared retrieval diagnostics (`n_eff`, `top_idx`, `top_kt`, `dt_stale`, etc.).
        """
        nq = len(X)
        n_exp = len(self.experts)
        expert_preds = np.empty((n_exp, nq), dtype=np.float64)

        view = self._active_view()
        has_mem = view is not None and len(view[4]) >= 32
        has_local_exp = any(e.kind == "local" for e in self.experts)

        idx = d2 = kt = dt = valid = None
        y_ref = m0_ref = t_ref = None
        idx_iso = d2_iso = dt_iso = y_nb_iso = ood_env_iso = None
        n_eff_out = np.zeros(nq, dtype=np.float64)
        dt_stale = 0.0

        if has_mem:
            lf_ref, P_ref, Za_ref, Ziso_ref, y_ref, m0_ref, t_ref = view
            dt_stale = max(float(np.mean(t_query)) - float(np.max(t_ref)) - float(nq), 0.0)
            if has_local_exp:
                if lf_q is None:
                    lf_q = extract_leaves(self.base_model, X, self.cat_features)
                if P_q is None:
                    P_q = self.embedder_.embed(lf_q)
                if Za_q is None:
                    Za_q = _apply_aniso_scaler(X, self.scaler_)

                need_cont = any(e.kind == "local" and e.isig > 0.0 for e in self.experts)
                idx, d2, kt = _exact_topk_candidates(
                    Za_q, Za_ref, P_q, P_ref, lf_q, lf_ref,
                    k_tree=self.k_tree, k_cont=self.k_cont if need_cont else 0, bs=512,
                )
                dt = np.maximum(t_query[:, None] - t_ref[idx], 0.0).astype(np.float32)
                valid = (d2 < 1e5) & (kt > -1e5)
                d2_min = np.min(np.where(valid, d2, np.float32(1e9)), axis=1).astype(np.float64)
                ood_env_cont = np.exp(-np.maximum(d2_min - 4.0, 0.0))
                ood_env_tree = np.exp(-np.maximum(d2_min - 16.0, 0.0) / 4.0)
                y_nb = y_ref[idx]
                m0_nb = m0_ref[idx]

            if self._has_escape and Ziso_ref is not None:
                if Ziso_q is None:
                    Ziso_q = _apply_iso_scaler(X, self.scaler_)
                idx_iso, d2_iso = _exact_topk_iso(Ziso_q, Ziso_ref, k_iso=self.k_iso, bs=512)
                dt_iso = np.maximum(t_query[:, None] - t_ref[idx_iso], 0.0).astype(np.float32)
                y_nb_iso = y_ref[idx_iso]
                d2_iso_min = np.min(d2_iso, axis=1).astype(np.float64)
                ood_env_iso = np.exp(-np.maximum(d2_iso_min - 4.0, 0.0))

        # Precompute global calibrated base margins per unique global_hl
        cal_q: dict[float, np.ndarray] = {}
        cal_nb: dict[float, np.ndarray] = {}
        for hl in self._global_hls:
            ab = self.global_ab_[hl]
            cal_q[hl] = ab[0] * m0_q + ab[1]
            if has_mem and has_local_exp:
                cal_nb[hl] = ab[0] * m0_nb + ab[1]

        base_pred = sigmoid(m0_q) if self.task == "binary" else m0_q
        dom_idx = int(np.argmax(self.expert_weights_))

        for ei, spec in enumerate(self.experts):
            if spec.kind == "frozen" or not has_mem:
                expert_preds[ei] = base_pred
            elif spec.kind == "global":
                z = cal_q[spec.global_hl]
                expert_preds[ei] = sigmoid(z) if self.task == "binary" else z
            elif spec.kind == "escape":
                if not self._has_escape or idx_iso is None:
                    expert_preds[ei] = base_pred
                    continue
                decay = np.float32(math.log(2.0) / max(spec.local_hl, 1.0))
                S = -np.float32(spec.isig) * d2_iso - decay * dt_iso
                W = np.exp(np.clip(S - np.max(S, axis=1, keepdims=True), -30.0, 0.0)).astype(np.float64)
                w_sum = np.sum(W, axis=1)
                if self.task == "binary":
                    prior = 0.5
                    pred_loc = (np.sum(W * y_nb_iso, axis=1) + spec.lam * prior) / (w_sum + spec.lam)
                    expert_preds[ei] = ood_env_iso * pred_loc + (1.0 - ood_env_iso) * base_pred
                else:
                    prior_reg = cal_q[self._global_hls[-1]] if self._global_hls else m0_q
                    pred_loc = (np.sum(W * y_nb_iso, axis=1) + spec.lam * prior_reg) / (w_sum + spec.lam)
                    expert_preds[ei] = ood_env_iso * pred_loc + (1.0 - ood_env_iso) * prior_reg
                if ei == dom_idx:
                    w_sq = np.sum(W * W, axis=1) + 1e-12
                    n_eff_out = (w_sum * w_sum) / w_sq
            else:
                decay = np.float32(math.log(2.0) / max(spec.local_hl, 1.0))
                S = -np.float32(spec.isig) * d2 + np.float32(spec.kappa) * kt - decay * dt
                S_v = np.where(valid, S, np.float32(-1e9))
                W = np.where(
                    valid,
                    np.exp(np.clip(S_v - np.max(S_v, axis=1, keepdims=True), -30.0, 0.0)),
                    np.float32(0.0),
                ).astype(np.float64)

                m_base_q = cal_q[spec.global_hl] if spec.global_hl > 0.0 else m0_q
                m_base_nb = cal_nb[spec.global_hl] if spec.global_hl > 0.0 else m0_nb

                if self.task == "binary":
                    r = exact_local_irls_step(W, y_nb, m_base_nb, lam=spec.lam, n_iter=self.n_irls)
                else:
                    num = np.sum(W * (y_nb - m_base_nb), axis=1)
                    den = np.sum(W, axis=1) + spec.lam
                    r = num / den

                r = r * (ood_env_cont if spec.isig > 0.0 else ood_env_tree)
                z = m_base_q + r
                expert_preds[ei] = sigmoid(z) if self.task == "binary" else z

                # Track effective sample size for the currently highest-weighted local expert
                if ei == dom_idx:
                    w_sum = np.sum(W, axis=1)
                    w_sq = np.sum(W * W, axis=1) + 1e-12
                    n_eff_out = (w_sum * w_sum) / w_sq

        diag = {
            "lf_q": lf_q,
            "P_q": P_q,
            "Za_q": Za_q,
            "Ziso_q": Ziso_q,
            "n_eff": n_eff_out,
            "dt_stale": dt_stale,
            "top_idx": idx[:, :5] if idx is not None else None,
            "top_kt": kt[:, :5] if kt is not None else None,
        }
        return expert_preds, diag

    def _combine_experts(self, expert_preds: np.ndarray) -> np.ndarray:
        """Mix expert predictions using current Discounted Fixed-Share BMA / Hedge weights."""
        return np.asarray(self.expert_weights_ @ expert_preds, dtype=np.float64)

    def _lag_temper_scale(self, dt_stale: float) -> float:
        """MacKay (1992) Bayesian probit-logistic predictive tempering under delayed feedback.

        Returns 1.0 identically when feedback is instant (`dt_stale == 0`) or the stream
        is stationary (`_drift_var_ema ~ 0`). Under non-zero drift and stale labels, widens
        predictive uncertainty according to Brownian blind-spot variance.
        """
        if (
            not self.enable_lag_tempering
            or self.task != "binary"
            or dt_stale <= 0.0
            or self._drift_var_ema <= 1e-8
            or len(self._global_hls) < 2
        ):
            return 1.0
        hl_gap = max(0.5 * (self._global_hls[1] - self._global_hls[0]), 1.0)
        sig2_blind = self._drift_var_ema * (dt_stale / hl_gap)
        return float(1.0 / math.sqrt(1.0 + (math.pi / 8.0) * sig2_blind))

    def _update_meta_weights(self, expert_preds: np.ndarray, y: np.ndarray) -> None:
        """Strictly causal prequential update of multi-horizon expert weights.

        Uses tempered Discounted Fixed-Share (binary) / Hedge (regression) updates.
        Fixed tempering (`meta_eta < 1`) dampens posterior overconfidence and whipsawing
        under temporally autocorrelated streams while preserving rapid switching under drift.
        """
        n_exp, m = expert_preds.shape
        if m == 0:
            return
        if getattr(self, "regression_mixture", "hedge") == "gram":
            # Cross-products of the forecasts made before these labels arrived.
            errors = expert_preds - y[None, :]
            decay = math.exp(-math.log(2.0) / max(1.0, self.window_size / 4))
            recency = decay ** np.arange(m - 1, -1, -1, dtype=np.float64)
            self._error_gram *= decay ** m
            self._error_gram += (errors * recency) @ errors.T
            self.expert_weights_ = _fit_gram_weights(self._error_gram, self.expert_weights_)
            return

        log_w = np.log(np.maximum(self.expert_weights_, 1e-15))
        rho = self.meta_forgetting
        exps = rho ** np.arange(m - 1, -1, -1, dtype=np.float64)
        if self.task == "binary":
            p_c = np.clip(expert_preds, 1e-6, 1.0 - 1e-6)
            # Per-sample log-likelihood matrix: (n_exp, m)
            ll_mat = y[None, :] * np.log(p_c) + (1.0 - y[None, :]) * np.log(1.0 - p_c)
            log_w = (rho ** m) * log_w + self.meta_eta * (ll_mat @ exps)
        else:
            sq_err = (expert_preds - y[None, :]) ** 2
            # Update robust residual variance scale from frozen base (expert 0)
            batch_mse0 = float(np.mean(sq_err[0]))
            if self.n_updates_ == 0:
                self._reg_var_ema = max(batch_mse0, 1e-6)
            else:
                self._reg_var_ema = 0.9 * self._reg_var_ema + 0.1 * max(batch_mse0, 1e-6)
            eta = (0.5 * self.meta_eta) / max(self._reg_var_ema, 1e-6)
            log_w = (rho ** m) * log_w - eta * (sq_err @ exps)

        log_w -= float(np.max(log_w))
        w = np.exp(log_w)
        w /= float(np.sum(w))
        # Batch-size invariant continuous-time Fixed-Share mixing floor
        eps = 1.0 - (1.0 - self.fixed_share_rate) ** m
        self.expert_weights_ = (1.0 - eps) * w + (eps / n_exp)

    def predict_with_diagnostics(
        self,
        X: np.ndarray,
        t: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Predict with full regime, uncertainty, and case-based neighborhood diagnostics."""
        X = np.asarray(X, dtype=np.float32)
        nq = len(X)
        m0_q = predict_base_value(self.base_model, X, self.cat_features, task=self.task)
        if not self.enabled:
            pred = sigmoid(m0_q) if self.task == "binary" else m0_q
            return pred, {"enabled": False, "expert_weights": self.report_weights(), "m0": m0_q}

        if t is None:
            t_query = self._next_t + np.arange(nq, dtype=np.float64)
        elif np.ndim(t) == 0:
            t_query = np.full(nq, float(t), dtype=np.float64)
        else:
            t_query = np.asarray(t, dtype=np.float64)

        expert_preds, diag = self._evaluate_experts(X, m0_q, t_query)
        pred = self._combine_experts(expert_preds)
        lag_scale = self._lag_temper_scale(diag["dt_stale"])
        if lag_scale < 0.999999:
            p_c = np.clip(pred, 1e-6, 1.0 - 1e-6)
            logit = np.log(p_c / (1.0 - p_c))
            anchor = m0_q if getattr(self, "lag_anchor", "neutral") == "frozen" else 0.0
            pred = sigmoid(lag_scale * logit + (1.0 - lag_scale) * anchor)

        base_pred = sigmoid(m0_q) if self.task == "binary" else m0_q
        diag_out = {
            "enabled": True,
            "m0": m0_q,
            "base_pred": base_pred,
            "delta_pred": pred - base_pred,
            "expert_preds": expert_preds,
            "expert_weights": self.report_weights(),
            "dominant_expert": self.experts[int(np.argmax(self.expert_weights_))].name,
            "n_eff": diag["n_eff"],
            "dt_stale": diag["dt_stale"],
            "lag_temper_scale": lag_scale,
            "top_neighbor_idx": diag["top_idx"],
            "top_neighbor_kt": diag["top_kt"],
            "t_query": t_query,
        }
        return pred, diag_out

    def predict_proba(self, X: np.ndarray, t: np.ndarray | float | None = None) -> np.ndarray:
        """Predict calibrated binary class probabilities [P(y=0), P(y=1)]."""
        if self.task != "binary":
            raise ValueError("predict_proba is only valid when task='binary'")
        p1, _ = self.predict_with_diagnostics(X, t=t)
        p1 = np.clip(p1, 1e-12, 1.0 - 1e-12)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, t: np.ndarray | float | None = None) -> np.ndarray:
        """Predict class labels (binary) or scalar targets (regression)."""
        out, _ = self.predict_with_diagnostics(X, t=t)
        if self.task == "binary":
            return (out >= 0.5).astype(np.int64)
        return out

    def update(
        self,
        X: np.ndarray,
        y: np.ndarray,
        t: np.ndarray | float | None = None,
        sample_ids: np.ndarray | list[int] | None = None,
        expert_preds: np.ndarray | None = None,
        update_meta: bool = True,
    ) -> np.ndarray:
        """Ingest newly labeled observations into memory and update online meta-weights.

        Strictly causal: evaluates prequential expert predictions BEFORE appending `(X, y)`
        to the memory buffer (or uses caller-supplied `expert_preds` saved at prediction time
        for exact delayed-feedback accounting).

        Returns
        -------
        assigned_ids : ndarray of int64
            Sample IDs stored in memory (can later be passed to `evict(sample_ids)`).
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64).ravel()
        m = len(y)
        if m == 0:
            return np.empty(0, dtype=np.int64)

        if t is None:
            t_obs = self._next_t + np.arange(m, dtype=np.float64)
        elif np.ndim(t) == 0:
            t_obs = np.full(m, float(t), dtype=np.float64)
        else:
            t_obs = np.asarray(t, dtype=np.float64).ravel()
        self._next_t = max(self._next_t, float(np.max(t_obs)) + 1.0)

        if sample_ids is None:
            ids = np.arange(self._next_id, self._next_id + m, dtype=np.int64)
            self._next_id += m
        else:
            ids = np.asarray(sample_ids, dtype=np.int64).ravel()
            self._next_id = max(self._next_id, int(np.max(ids)) + 1)

        m0_obs = predict_base_value(self.base_model, X, self.cat_features, task=self.task)
        lf_obs = extract_leaves(self.base_model, X, self.cat_features)
        P_obs = self.embedder_.embed(lf_obs)
        Za_obs = _apply_aniso_scaler(X, self.scaler_)
        Ziso_obs = _apply_iso_scaler(X, self.scaler_) if self._has_escape else None

        # 1) Strictly causal prequential meta-weight update BEFORE adding new rows to memory
        if update_meta:
            if expert_preds is None:
                exp_p, _ = self._evaluate_experts(
                    X, m0_obs, t_obs, lf_q=lf_obs, P_q=P_obs, Za_q=Za_obs, Ziso_q=Ziso_obs
                )
            else:
                exp_p = np.asarray(expert_preds, dtype=np.float64)
            self._update_meta_weights(exp_p, y)

        # 2) Append to bounded sliding memory & refresh global recalibration parameters
        self._compact_and_append(lf_obs, P_obs, Za_obs, Ziso_obs, y, m0_obs, t_obs, ids)
        self._refit_global_recals()
        self.n_updates_ += m
        return ids

    def report_weights(self) -> dict[str, float]:
        """Return current human-readable multi-horizon expert weights."""
        return {spec.name: round(float(w), 4) for spec, w in zip(self.experts, self.expert_weights_)}


# Name from before the rename, kept for existing imports.
OnlineMNMK = ResidualMemoryAdapter
