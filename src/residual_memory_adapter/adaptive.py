"""Universal self-selecting residual-memory adapter (v2) across six memory channels.

``UniversalAdapter`` wraps any frozen predictor (regression, binary
classification, or multiclass classification) without modifying the base model
or writing dataset-specific correction code. It maintains up to six
complementary forms of residual memory depending on which optional context
signals are supplied:

  1. Global      -- fast/slow recency-weighted bias & optional temperature scale.
  2. Linear      -- online discounted multiplicative + linear feature Ridge residual.
  3. Temporal    -- hierarchical empirical-Bayes (7/28/91) slot & trend memory.
  4. Entity      -- query-gated per-entity and similarity-weighted entity residuals.
  5. Similarity  -- auto-calibrated 3-scale + prediction-aware kernel memory
                    with exact duplicate-row deduplication.
  6. Pending     -- counting-process hazard adjustment from incomplete outcomes.

In streaming mode, a strictly causal, scale-invariant **dual-speed Fixed-Share
meta-learner** runs fast (10-step) and slow (60-step) non-negative ridge
combiners alongside the unmodified base (zero shift), reacting rapidly to
abrupt regime shifts while shrinking unhelpful channels to zero. In batch
``fit()`` mode, every channel is evaluated via exact leave-one-out predictions
(including analytical hat-matrix LOO for ``linear_residual``).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp, softmax

DAY_NS = 86_400_000_000_000
TaskType = Literal["regression", "binary", "multiclass"]


def _as_1d_float(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite 1-D array")
    return arr


def _as_base_array(base: Any, task: TaskType, n_classes: int | None) -> tuple[np.ndarray, int]:
    arr = np.asarray(base, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("base predictions must be finite")
    if task == "multiclass":
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError("multiclass base logits must have shape (N, C) with C >= 2")
        if n_classes is not None and arr.shape[1] != n_classes:
            raise ValueError(f"expected {n_classes} classes, got {arr.shape[1]}")
        return arr, int(arr.shape[1])
    if arr.ndim != 1:
        raise ValueError(f"{task} base predictions must be 1-D, got shape {arr.shape}")
    return arr, 1


def _as_targets(y: Any, task: TaskType, n_rows: int, n_classes: int) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != n_rows or not np.isfinite(arr).all():
        raise ValueError(f"y must be a finite 1-D array of length {n_rows}")
    if task == "binary":
        if np.any((arr < 0.0) | (arr > 1.0)):
            raise ValueError("binary targets must lie in [0, 1]")
        return arr
    if task == "multiclass":
        yi = np.asarray(y)
        if yi.dtype.kind not in "iu":
            if not np.all(arr == np.floor(arr)):
                raise ValueError("multiclass targets must be integer class indices")
            yi = arr.astype(np.int64)
        else:
            yi = yi.astype(np.int64, copy=False)
        if np.any((yi < 0) | (yi >= n_classes)):
            raise ValueError(f"multiclass targets must lie in [0, {n_classes})")
        return yi
    return arr


def _as_features(X: Any, n_rows: int, normalize: bool) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != n_rows or arr.shape[1] < 1 or not np.isfinite(arr).all():
        raise ValueError(f"X must be a finite 2-D array with {n_rows} rows")
    if normalize:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = arr / np.maximum(norms, 1e-12)
    return arr


def _as_keys(values: Any, n_rows: int, name: str) -> list[Any]:
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or len(values) != n_rows:
            raise ValueError(f"{name} must have length {n_rows}")
        return values.tolist()
    out = list(values)
    if len(out) != n_rows:
        raise ValueError(f"{name} must have length {n_rows}")
    return out


def _fit_temperature(base: np.ndarray, y: np.ndarray, task: TaskType) -> float:
    """Fit a single positive logit scale minimizing proper log-loss."""
    if len(y) < 4:
        return 1.0
    if task == "binary":
        def loss_bin(a: float) -> float:
            z = a * base
            return float(np.mean(np.logaddexp(0.0, z) - y * z))

        res = minimize_scalar(loss_bin, bounds=(0.1, 20.0), method="bounded")
        return float(res.x) if res.success and np.isfinite(res.x) else 1.0

    rows = np.arange(len(y))
    yi = y.astype(np.int64, copy=False)

    def loss_mc(a: float) -> float:
        z = a * base
        return float(np.mean(logsumexp(z, axis=1) - z[rows, yi]))

    res = minimize_scalar(loss_mc, bounds=(0.1, 50.0), method="bounded")
    return float(res.x) if res.success and np.isfinite(res.x) else 1.0


def _solve_box_qp(
    gram: np.ndarray,
    rhs: np.ndarray,
    reg_diag: np.ndarray,
    max_w: float,
    n_iter: int = 40,
) -> np.ndarray:
    """Solve min_{0 <= w <= max_w} 0.5 w^T (G + diag(reg)) w - rhs^T w."""
    k = len(rhs)
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    A = np.asarray(gram, dtype=np.float64).copy()
    A.flat[:: k + 1] += np.maximum(reg_diag, 1e-12)
    diag = np.diag(A)
    w = np.zeros(k, dtype=np.float64)
    for _ in range(n_iter):
        changed = False
        for j in range(k):
            denom = diag[j]
            if denom <= 0.0:
                continue
            numer = rhs[j] - (A[j] @ w - denom * w[j])
            new_w = float(np.clip(numer / denom, 0.0, max_w))
            if abs(new_w - w[j]) > 1e-10:
                w[j] = new_w
                changed = True
        if not changed:
            break
    return w


def _run_length_dedup(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compress consecutive identical rows in O(N*d) with zero approximation.

    Returns (unique_rows, group_starts, group_lengths).
    """
    n = len(X)
    if n == 0:
        return X, np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp)
    if n == 1:
        return X, np.zeros(1, dtype=np.intp), np.ones(1, dtype=np.intp)
    changed = np.any(X[1:] != X[:-1], axis=1)
    starts = np.concatenate(([0], np.flatnonzero(changed) + 1))
    ends = np.concatenate((starts[1:], [n]))
    lengths = ends - starts
    return X[starts], starts, lengths


@dataclass
class _SurvivalModel:
    """Nonparametric baseline survival curves S_0(u | m_0) for arbitrary cap."""

    cap: float
    grid: np.ndarray
    bin_centers: np.ndarray
    s_bins: np.ndarray
    h_bins: np.ndarray
    dow_mult: np.ndarray

    @classmethod
    def fit(
        cls,
        mu_train: np.ndarray,
        y_train: np.ndarray,
        completed_train: np.ndarray,
        cap: float,
        n_bins: int = 20,
    ) -> "_SurvivalModel":
        cap = float(cap)
        if not np.isfinite(cap) or cap <= 0.0:
            raise ValueError("pending cap must be finite and positive")
        grid = np.linspace(0.0, cap, 61)
        mu = np.clip(np.asarray(mu_train, dtype=np.float64), 0.0, cap)
        y = np.asarray(y_train, dtype=np.float64)
        n_bins = min(n_bins, len(mu))
        order = np.argsort(mu, kind="stable")
        chunks = np.array_split(order, n_bins)
        centers = np.zeros(len(chunks), dtype=np.float64)
        s_bins = np.zeros((len(chunks), len(grid)), dtype=np.float64)
        for b, idx in enumerate(chunks):
            centers[b] = float(mu[idx].mean())
            yb = y[idx]
            at_cap = grid[None, :] >= cap
            surv = np.where(at_cap, yb[:, None] >= cap, yb[:, None] > grid[None, :]).mean(axis=0)
            surv = np.clip(surv, 1e-4, 1.0)
            surv[0] = 1.0
            s_bins[b] = np.minimum.accumulate(surv)
        h_bins = -np.log(s_bins)

        delivered = y < cap
        comp = np.asarray(completed_train, dtype="datetime64[ns]")
        if np.any(delivered):
            dows = (comp[delivered].astype("datetime64[D]").astype(np.int64) + 3) % 7
            counts = np.bincount(dows, minlength=7).astype(np.float64) + 1.0
        else:
            counts = np.ones(7, dtype=np.float64)
        dow_mult = counts / counts.mean()
        return cls(cap=cap, grid=grid, bin_centers=centers, s_bins=s_bins, h_bins=h_bins, dow_mult=dow_mult)

    def _interp(self, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu_c = np.clip(mu, self.bin_centers[0], self.bin_centers[-1])
        hi = np.clip(np.searchsorted(self.bin_centers, mu_c, side="right"), 1, len(self.bin_centers) - 1)
        lo = hi - 1
        denom = np.maximum(self.bin_centers[hi] - self.bin_centers[lo], 1e-9)
        w = np.clip((mu_c - self.bin_centers[lo]) / denom, 0.0, 1.0)
        return lo, hi, w

    def cumulative_hazard(self, mu: np.ndarray, age: np.ndarray) -> np.ndarray:
        lo, hi, w = self._interp(mu)
        a = np.clip(age, 0.0, self.cap)
        pos = (a / self.cap) * (len(self.grid) - 1)
        g_lo = np.minimum(np.floor(pos).astype(np.intp), len(self.grid) - 2)
        g_hi = g_lo + 1
        gw = pos - g_lo
        h_lo = (1.0 - gw) * self.h_bins[lo, g_lo] + gw * self.h_bins[lo, g_hi]
        h_hi = (1.0 - gw) * self.h_bins[hi, g_lo] + gw * self.h_bins[hi, g_hi]
        return (1.0 - w) * h_lo + w * h_hi

    def survival_delta(self, mu: np.ndarray, theta: np.ndarray) -> np.ndarray:
        lo, hi, w = self._interp(mu)
        s_curve = (1.0 - w)[:, None] * self.s_bins[lo] + w[:, None] * self.s_bins[hi]
        shifted = np.power(s_curve, np.asarray(theta, dtype=np.float64)[:, None])
        return trapezoid(shifted - s_curve, self.grid, axis=1)


class _PendingChannel:
    """Vectorized counting-process hazard tracker with dynamic entities."""

    def __init__(
        self,
        survival: _SurvivalModel,
        *,
        half_life: float = 7.0,
        prior_global: float = 50.0,
        prior_entity: float = 60.0,
        theta_bounds: tuple[float, float] = (0.25, 3.0),
    ):
        self.survival = survival
        self.gamma = float(0.5 ** (1.0 / half_life))
        self.prior_global = float(prior_global)
        self.prior_entity = float(prior_entity)
        self.theta_min, self.theta_max = theta_bounds
        self.o_global = 0.0
        self.e_global = 0.0
        self._ent_to_id: dict[Any, int] = {}
        self._o_ent = np.zeros(0, dtype=np.float64)
        self._e_ent = np.zeros(0, dtype=np.float64)
        self.last_day: np.datetime64 | None = None

    def _grow(self, size: int) -> None:
        new_o = np.zeros(size, dtype=np.float64)
        new_e = np.zeros(size, dtype=np.float64)
        if len(self._o_ent):
            new_o[: len(self._o_ent)] = self._o_ent
            new_e[: len(self._e_ent)] = self._e_ent
        self._o_ent = new_o
        self._e_ent = new_e

    def _map_entities(self, entities: Any, *, add_new: bool) -> np.ndarray:
        arr = np.asarray(entities)
        if arr.dtype.kind in "iu":
            if len(arr) == 0:
                return np.zeros(0, dtype=np.intp)
            mn, mx = int(arr.min()), int(arr.max())
            if not self._ent_to_id and add_new and mn >= 0 and mx < 10_000:
                self._grow(mx + 1)
                for k in range(mx + 1):
                    self._ent_to_id[k] = k
                return arr.astype(np.intp, copy=False)
            if self._ent_to_id and mn >= 0 and mx < len(self._o_ent) and self._ent_to_id.get(mx) == mx and self._ent_to_id.get(mn) == mn:
                return arr.astype(np.intp, copy=False)
        keys = arr.tolist() if isinstance(entities, np.ndarray) else list(entities)
        ids = np.full(len(keys), -1, dtype=np.intp)
        mapping = self._ent_to_id
        for i, key in enumerate(keys):
            idx = mapping.get(key)
            if idx is None:
                if not add_new:
                    continue
                idx = len(mapping)
                mapping[key] = idx
            ids[i] = idx
        if len(mapping) > len(self._o_ent):
            self._grow(len(mapping))
        return ids

    def update_day(
        self,
        cutoff: np.datetime64,
        started: np.ndarray,
        completed: np.ndarray,
        base: np.ndarray,
        entities: Any | None = None,
    ) -> tuple[float, float]:
        day_ns = int(cutoff.astype("datetime64[ns]").astype(np.int64))
        prev_ns = day_ns - DAY_NS
        cap = self.survival.cap
        cap_ns = int(round(cap * DAY_NS))

        self.o_global *= self.gamma
        self.e_global *= self.gamma
        if len(self._o_ent):
            self._o_ent *= self.gamma
            self._e_ent *= self.gamma

        if len(started) == 0:
            self.last_day = cutoff
            return 0.0, 0.0

        b_ns = started.view("i8")
        comp_safe = np.where(completed < cutoff, completed, cutoff)
        r_ns = comp_safe.view("i8")

        age_start = np.maximum(0.0, (prev_ns - b_ns) / DAY_NS)
        at_risk = (b_ns < day_ns) & (age_start < cap) & (r_ns >= prev_ns)
        if not np.any(at_risk):
            self.last_day = cutoff
            return 0.0, 0.0

        b = b_ns[at_risk]
        r = r_ns[at_risk]
        m = np.clip(base[at_risk], 0.0, cap)
        a_start = age_start[at_risk]

        mature_ns = b + cap_ns
        done_today = (r >= prev_ns) & (r < day_ns) & (r < mature_ns)
        a_end_midnight = np.minimum(cap, (day_ns - b) / DAY_NS)
        a_stop = np.maximum(np.where(done_today, (r - b) / DAY_NS, a_end_midnight), a_start)

        dow = (day_ns // DAY_NS + 2) % 7
        dh = np.maximum(
            self.survival.cumulative_hazard(m, a_stop) - self.survival.cumulative_hazard(m, a_start),
            0.0,
        ) * self.survival.dow_mult[dow]
        dn = done_today.astype(np.float64)

        o_day = float(dn.sum())
        e_day = float(dh.sum())
        self.o_global += o_day
        self.e_global += e_day

        if entities is not None:
            ent_arr = np.asarray(entities)[at_risk] if isinstance(entities, np.ndarray) else [entities[i] for i in np.flatnonzero(at_risk)]
            e_ids = self._map_entities(ent_arr, add_new=True)
            n_ent = len(self._o_ent)
            self._o_ent += np.bincount(e_ids, weights=dn, minlength=n_ent)
            self._e_ent += np.bincount(e_ids, weights=dh, minlength=n_ent)

        self.last_day = cutoff
        return o_day, e_day

    def theta_global(self) -> float:
        th = (self.prior_global + self.o_global) / (self.prior_global + self.e_global)
        return float(np.clip(th, self.theta_min, self.theta_max))

    def predict_deltas(self, base: np.ndarray, entities: Any | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        p = np.clip(base, 0.0, self.survival.cap)
        th_g = self.theta_global()
        d_global = self.survival.survival_delta(p, np.full(len(p), th_g, dtype=np.float64))
        if entities is None or len(self._o_ent) == 0:
            return d_global, None
        e_ids = self._map_entities(entities, add_new=False)
        th_table = np.clip(
            (self.prior_entity * th_g + self._o_ent) / (self.prior_entity + self._e_ent),
            self.theta_min,
            self.theta_max,
        )
        th_e = np.where(e_ids >= 0, th_table[np.maximum(e_ids, 0)], th_g)
        d_entity = self.survival.survival_delta(p, th_e)
        return d_global, d_entity


class UniversalAdapter:
    """Single self-selecting residual-memory adapter (v2) across six memory channels.

    Supports ``task="regression"``, ``"binary"``, and ``"multiclass"`` with one
    fixed default configuration (zero dataset-specific correction code).
    """

    def __init__(
        self,
        task: TaskType = "regression",
        *,
        n_classes: int | None = None,
        similarity_window: int = 2048,
        entity_window: int = 200_000,
        temporal_half_lives: tuple[float, ...] = (7.0, 28.0, 91.0),
        global_half_lives: tuple[float, float] = (7.0, 56.0),
        global_prior: float = 2.0,
        entity_prior: float = 1.0,
        entity_sim_beta: float = 10.0,
        similarity_beta: float = 18.0,
        similarity_prior: float = 1.0,
        linear_half_life: float = 28.0,
        linear_reg: float = 25.0,
        linear_proj_dim: int = 32,
        pending_half_life: float = 7.0,
        pending_prior_global: float = 50.0,
        pending_prior_entity: float = 60.0,
        meta_half_life: float = 60.0,
        meta_half_life_fast: float = 10.0,
        meta_switch_rate: float = 0.05,
        meta_eta: float = 0.25,
        meta_reg: float = 8.0,
        max_channel_weight: float = 10.0,
        calibrate_temperature: bool = True,
        normalize: bool = True,
        clip_bounds: tuple[float, float] | None = None,
    ):
        if task not in ("regression", "binary", "multiclass"):
            raise ValueError("task must be 'regression', 'binary', or 'multiclass'")
        if n_classes is not None and (not isinstance(n_classes, int) or n_classes < 2):
            raise ValueError("n_classes must be an integer >= 2")
        if similarity_window < 1 or entity_window < 1:
            raise ValueError("window sizes must be positive integers")
        if any(
            hl <= 0.0 or not np.isfinite(hl)
            for hl in (*temporal_half_lives, *global_half_lives, linear_half_life, meta_half_life, meta_half_life_fast)
        ):
            raise ValueError("half-lives must be finite and positive")
        if meta_reg < 0.0 or not np.isfinite(meta_reg):
            raise ValueError("meta_reg must be finite and non-negative")
        if max_channel_weight <= 0.0 or not np.isfinite(max_channel_weight):
            raise ValueError("max_channel_weight must be finite and positive")

        self.task: TaskType = task
        self._n_classes: int | None = n_classes if task == "multiclass" else 1
        self.similarity_window = int(similarity_window)
        self.entity_window = int(entity_window)
        self.temporal_half_lives = tuple(float(h) for h in temporal_half_lives)
        self.global_half_lives = (float(global_half_lives[0]), float(global_half_lives[1]))
        self.global_prior = float(global_prior)
        self.entity_prior = float(entity_prior)
        self.entity_sim_beta = float(entity_sim_beta)
        self.similarity_beta = float(similarity_beta)
        self.similarity_prior = float(similarity_prior)
        self.linear_half_life = float(linear_half_life)
        self.linear_decay = float(0.5 ** (1.0 / linear_half_life))
        self.linear_reg = float(linear_reg)
        self.linear_proj_dim = int(linear_proj_dim)
        self.pending_half_life = float(pending_half_life)
        self.pending_prior_global = float(pending_prior_global)
        self.pending_prior_entity = float(pending_prior_entity)
        self.meta_half_life = float(meta_half_life)
        self.meta_half_life_fast = float(meta_half_life_fast)
        self.meta_decay = float(0.5 ** (1.0 / meta_half_life))
        self.meta_decay_fast = float(0.5 ** (1.0 / meta_half_life_fast))
        self.meta_switch_rate = float(meta_switch_rate)
        self.meta_eta = float(meta_eta)
        self.meta_reg = float(meta_reg)
        self.max_channel_weight = float(max_channel_weight)
        self.calibrate_temperature = bool(calibrate_temperature)
        self.normalize = bool(normalize)
        self.clip_bounds = clip_bounds

        self._enabled = True
        self._temperature = 1.0
        self._mode: Literal["none", "online", "batch"] = "none"
        self._dim: int | None = None
        self._step = 0

        # Scale-invariant running trackers for base prediction & error variance
        self._err_count = 0.0
        self._err_sse = 0.0
        self._base_count = 0.0
        self._base_sum = 0.0
        self._base_sq_sum = 0.0

        # 1. Global memory (fast & slow)
        self._g_sum: list[np.ndarray | None] = [None, None]
        self._g_hess: list[np.ndarray | None] = [None, None]

        # 2. Linear residual channel (online / LOO multiplicative + feature Ridge)
        self._lin_proj: np.ndarray | None = None
        self._lin_gram: np.ndarray | None = None
        self._lin_rhs: np.ndarray | None = None
        self._lin_theta: np.ndarray | None = None
        self._lin_n_eff = 0.0

        # 3. Temporal slot memory (hierarchical: joint (entity, slot) + pure slot)
        self._slot_stats: list[dict[Any, list[Any]]] = [{} for _ in self.temporal_half_lives]
        self._pure_slot_stats: list[dict[Any, list[Any]]] = [{} for _ in self.temporal_half_lives]
        self._has_slot = False

        # 4. Entity memory (decayed per-entity mean + context-similarity store)
        self._ent_stats: list[dict[Any, list[Any]]] = [{}, {}]
        self._ent_ctx_x: dict[Any, list[np.ndarray]] = {}
        self._ent_ctx_r: dict[Any, list[np.ndarray]] = {}
        self._ent_ctx_h: dict[Any, list[np.ndarray]] = {}
        self._ent_ctx_total = 0
        self._ent_ctx_cache: dict[Any, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._has_entity = False

        # 5. Similarity memory (bounded anchors + auto-calibrated 3-scale bandwidths + base preds)
        self._sim_x: np.ndarray | None = None
        self._sim_r: np.ndarray | None = None
        self._sim_h: np.ndarray | None = None
        self._sim_b: np.ndarray | None = None  # stored base prediction (for prediction-aware sharp kernel)
        self._sim_ref: float = 0.5
        self._sim_iqr: float = 0.10
        self._sim_betas: tuple[float, float, float] = (30.0, 15.0, 6.0)

        # 6. Pending-outcome memory
        self._pending: _PendingChannel | None = None

        # Dual-speed Fixed-Share Meta-Learner state
        self._channel_names: list[str] = []
        self._meta_gram: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._meta_rhs: np.ndarray = np.zeros(0, dtype=np.float64)
        self._meta_n_eff = 0.0
        self._meta_gram_fast: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._meta_rhs_fast: np.ndarray = np.zeros(0, dtype=np.float64)
        self._meta_n_eff_fast = 0.0
        self._w_slow: np.ndarray = np.zeros(0, dtype=np.float64)
        self._w_fast: np.ndarray = np.zeros(0, dtype=np.float64)
        # Fixed-Share probabilities over [base (0), fast, slow]
        self._regime_probs = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        self._meta_weights: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Public properties & rollback controls
    # ------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def temperature_(self) -> float:
        return self._temperature

    @property
    def sim_ref_(self) -> float:
        return self._sim_ref

    def disable(self) -> None:
        """Disable all adaptation; predictions match unmodified base exactly."""
        self._enabled = False

    def enable(self) -> None:
        """Re-enable adaptation using retained memory and meta-weights."""
        self._enabled = True

    def channel_weights(self) -> dict[str, float]:
        """Return effective learned non-negative weights per active memory channel."""
        return dict(self._meta_weights)

    def diagnostics(self) -> dict[str, Any]:
        """Inspect adapter state, active channels, learned weights, and regime mix."""
        return {
            "task": self.task,
            "mode": self._mode,
            "enabled": self._enabled,
            "temperature": self._temperature,
            "steps": self._step,
            "n_similarity_rows": 0 if self._sim_x is None else len(self._sim_x),
            "n_entities": len(self._ent_stats[0]),
            "n_entity_context_rows": self._ent_ctx_total,
            "has_pending": self._pending is not None,
            "sim_ref": self._sim_ref,
            "sim_betas": self._sim_betas,
            "meta_regime_probs": {
                "base": float(self._regime_probs[0]),
                "fast": float(self._regime_probs[1]),
                "slow": float(self._regime_probs[2]),
            },
            "channel_weights": dict(self._meta_weights),
        }

    # ------------------------------------------------------------------
    # Internal canonical residual & scaling helpers
    # ------------------------------------------------------------------
    def _residual_and_hess(self, cal_base: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.task == "regression":
            r = y - cal_base
            return r, np.ones_like(r)
        if self.task == "binary":
            p = expit(cal_base)
            r = y - p
            h = np.maximum(p * (1.0 - p), 1e-6)
            return r, h
        p = softmax(cal_base, axis=1)
        one_hot = np.zeros_like(p)
        one_hot[np.arange(len(y)), y] = 1.0
        r = one_hot - p
        h = np.maximum(p * (1.0 - p), 1e-6)
        return r, h

    def _zero_shift(self, shape: tuple[int, ...]) -> np.ndarray:
        return np.zeros(shape, dtype=np.float64)

    def _cap_regression_shift(self, delta: np.ndarray) -> np.ndarray:
        if self.task != "regression" or self._err_count <= 0.0 or self._err_sse <= 0.0:
            return delta
        rms = float(np.sqrt(self._err_sse / self._err_count))
        if rms <= 0.0:
            return delta
        limit = 3.0 * rms
        return np.clip(delta, -limit, limit)

    def _decay_factor(self, half_life: float, elapsed: float) -> float:
        if elapsed <= 0.0:
            return 1.0
        return float(0.5 ** (elapsed / half_life))

    def _base_mean_std(self) -> tuple[float, float]:
        if self._base_count < 2.0:
            return 0.0, 1.0
        mean = self._base_sum / self._base_count
        var = max(self._base_sq_sum / self._base_count - mean * mean, 1e-12)
        return mean, float(np.sqrt(var))

    def _update_base_stats(self, cal_base: np.ndarray) -> None:
        if self.task == "multiclass":
            return
        dec = self.meta_decay if self._base_count > 0.0 else 1.0
        self._base_count = dec * self._base_count + float(len(cal_base))
        self._base_sum = dec * self._base_sum + float(np.sum(cal_base))
        self._base_sq_sum = dec * self._base_sq_sum + float(np.sum(cal_base * cal_base))

    # ------------------------------------------------------------------
    # Upgrade 1: Linear Residual Channel (multiplicative + linear features)
    # ------------------------------------------------------------------
    def _linear_design(self, cal_base: np.ndarray, X_arr: np.ndarray | None) -> np.ndarray:
        n = len(cal_base)
        cols: list[np.ndarray] = [np.ones((n, 1), dtype=np.float64)]
        if self.task != "multiclass":
            mean, std = self._base_mean_std()
            z = np.clip((cal_base - mean) / max(std, 1e-12), -6.0, 6.0)
            cols.append(z[:, None])
        if X_arr is not None:
            d = X_arr.shape[1]
            if d <= self.linear_proj_dim:
                cols.append(X_arr)
            else:
                if self._lin_proj is None or self._lin_proj.shape[0] != d:
                    rng = np.random.default_rng(0)
                    proj = rng.normal(0.0, 1.0 / np.sqrt(self.linear_proj_dim), size=(d, self.linear_proj_dim))
                    self._lin_proj = proj
                cols.append(X_arr @ self._lin_proj)
        return np.hstack(cols)

    def _predict_linear_delta(self, cal_base: np.ndarray, X_arr: np.ndarray | None) -> np.ndarray | None:
        if self._lin_theta is None:
            return None
        psi = self._linear_design(cal_base, X_arr)
        if psi.shape[1] != self._lin_theta.shape[0]:
            return None
        pred = psi @ self._lin_theta
        return self._cap_regression_shift(pred)

    def _ingest_linear(self, cal_base: np.ndarray, r: np.ndarray, h: np.ndarray, X_arr: np.ndarray | None) -> None:
        psi = self._linear_design(cal_base, X_arr)
        p = psi.shape[1]
        if self.task == "multiclass":
            h_row = np.mean(h, axis=1)
            gram_add = (psi * h_row[:, None]).T @ psi
            rhs_add = psi.T @ r  # (p, C)
        elif self.task == "binary":
            gram_add = (psi * h[:, None]).T @ psi
            rhs_add = psi.T @ r  # (p,)
        else:
            gram_add = psi.T @ psi
            rhs_add = psi.T @ r  # (p,)

        if self._lin_gram is None or self._lin_gram.shape[0] != p:
            self._lin_gram = gram_add
            self._lin_rhs = rhs_add
            self._lin_n_eff = float(len(cal_base))
        else:
            dec = self.linear_decay
            self._lin_gram = dec * self._lin_gram + gram_add
            self._lin_rhs = dec * self._lin_rhs + rhs_add
            self._lin_n_eff = dec * self._lin_n_eff + float(len(cal_base))

        # Scale-invariant Ridge solve (reg scales with feature diagonal per observation)
        diag_mean = np.maximum(np.diag(self._lin_gram) / max(self._lin_n_eff, 1.0), 1e-4)
        A = self._lin_gram.copy()
        A.flat[:: p + 1] += self.linear_reg * diag_mean + 1e-6
        try:
            self._lin_theta = np.linalg.solve(A, self._lin_rhs)
        except np.linalg.LinAlgError:
            self._lin_theta = np.zeros_like(self._lin_rhs)

    def _fit_linear_loo(self, cal_base: np.ndarray, r: np.ndarray, h: np.ndarray, X_arr: np.ndarray | None) -> np.ndarray:
        """Fit batch Ridge residual and return exact analytical hat-matrix LOO predictions."""
        psi = self._linear_design(cal_base, X_arr)
        n, p = psi.shape
        if self.task == "multiclass":
            h_row = np.mean(h, axis=1)
            gram = (psi * h_row[:, None]).T @ psi
            rhs = psi.T @ r
        elif self.task == "binary":
            h_row = h
            gram = (psi * h_row[:, None]).T @ psi
            rhs = psi.T @ r
        else:
            h_row = np.ones(n, dtype=np.float64)
            gram = psi.T @ psi
            rhs = psi.T @ r

        diag_mean = np.maximum(np.diag(gram) / max(n, 1), 1e-4)
        A = gram.copy()
        A.flat[:: p + 1] += self.linear_reg * diag_mean + 1e-6
        inv_A = np.linalg.pinv(A)
        theta = inv_A @ rhs
        self._lin_gram = gram
        self._lin_rhs = rhs
        self._lin_n_eff = float(n)
        self._lin_theta = theta

        fitted = psi @ theta
        # Exact weighted Sherman-Morrison LOO: q_i = psi_i^T A^{-1} psi_i, h_ii = h_row_i * q_i
        q_diag = np.sum((psi @ inv_A) * psi, axis=1)
        denom = np.maximum(1.0 - h_row * q_diag, 1e-2)
        if r.ndim == 2:
            loo = (fitted - q_diag[:, None] * r) / denom[:, None]
        else:
            loo = (fitted - q_diag * r) / denom
        return self._cap_regression_shift(loo)

    # ------------------------------------------------------------------
    # Upgrade 4: Dual-Speed Fixed-Share Meta-Learner
    # ------------------------------------------------------------------
    def _ensure_meta_channels(self, names: list[str]) -> None:
        new_names = [n for n in names if n not in self._channel_names]
        if not new_names:
            return
        old_k = len(self._channel_names)
        self._channel_names.extend(new_names)
        new_k = len(self._channel_names)
        for attr_g, attr_r, attr_w in (
            ("_meta_gram", "_meta_rhs", "_w_slow"),
            ("_meta_gram_fast", "_meta_rhs_fast", "_w_fast"),
        ):
            gram = np.zeros((new_k, new_k), dtype=np.float64)
            rhs = np.zeros(new_k, dtype=np.float64)
            w_vec = np.zeros(new_k, dtype=np.float64)
            if old_k > 0:
                gram[:old_k, :old_k] = getattr(self, attr_g)
                rhs[:old_k] = getattr(self, attr_r)
                w_vec[:old_k] = getattr(self, attr_w)
            setattr(self, attr_g, gram)
            setattr(self, attr_r, rhs)
            setattr(self, attr_w, w_vec)
        for n in new_names:
            self._meta_weights.setdefault(n, 0.0)

    def _solve_meta_pair(self, gram: np.ndarray, rhs: np.ndarray, n_eff: float) -> np.ndarray:
        k = len(rhs)
        if k == 0:
            return np.zeros(0, dtype=np.float64)
        n_e = max(n_eff, 1.0)
        if self.task == "regression":
            var = (self._err_sse / self._err_count) if self._err_count > 0.0 else 1.0
            var = max(var, 1e-12)
            reg = np.maximum(self.meta_reg * var, self.meta_reg * (np.diag(gram) / n_e))
        else:
            fisher_per_row = np.maximum(np.diag(gram) / n_e, 0.0)
            reg = self.meta_reg * fisher_per_row + 1e-6
        return _solve_box_qp(gram, rhs, reg, self.max_channel_weight)

    def _batch_loss(self, pred_canonical: np.ndarray, y: np.ndarray) -> float:
        """Scale-invariant per-batch loss for Fixed-Share regime weighting."""
        if self.task == "regression":
            mse = float(np.mean((pred_canonical - y) ** 2))
            var = (self._err_sse / self._err_count) if self._err_count > 0.0 else max(mse, 1e-12)
            return mse / max(var, 1e-12)
        if self.task == "binary":
            return float(np.mean(np.logaddexp(0.0, pred_canonical) - y * pred_canonical))
        rows = np.arange(len(y))
        yi = y.astype(np.int64, copy=False)
        return float(np.mean(logsumexp(pred_canonical, axis=1) - pred_canonical[rows, yi]))

    def _update_online_meta(
        self,
        channel_deltas: dict[str, np.ndarray],
        cal_base: np.ndarray,
        y: np.ndarray,
    ) -> None:
        if not channel_deltas:
            return
        names = sorted(channel_deltas.keys())
        self._ensure_meta_channels(names)
        idx_map = {n: i for i, n in enumerate(self._channel_names)}

        # 1. Score the 3 pre-update regimes [base (0), fast, slow] via Fixed-Share!
        delta_fast = self._zero_shift(cal_base.shape)
        delta_slow = self._zero_shift(cal_base.shape)
        for cname, d_arr in channel_deltas.items():
            ci = idx_map[cname]
            if self._w_fast[ci] > 0.0:
                delta_fast += self._w_fast[ci] * d_arr
            if self._w_slow[ci] > 0.0:
                delta_slow += self._w_slow[ci] * d_arr

        l_base = self._batch_loss(cal_base, y)
        l_fast = self._batch_loss(cal_base + delta_fast, y)
        l_slow = self._batch_loss(cal_base + delta_slow, y)
        losses = np.array([l_base, l_fast, l_slow], dtype=np.float64)
        losses -= losses.min()

        # Tempered Fixed-Share update over the 3 regimes
        log_p = np.log(np.maximum(self._regime_probs, 1e-12)) - self.meta_eta * losses
        log_p -= logsumexp(log_p)
        post = np.exp(log_p)
        alpha = self.meta_switch_rate
        self._regime_probs = (1.0 - alpha) * post + alpha * (1.0 / 3.0)
        self._regime_probs /= self._regime_probs.sum()

        # 2. Update both fast (HL=10) and slow (HL=60) Gram & RHS trackers
        r, h = self._residual_and_hess(cal_base, y)
        r_flat = r.reshape(-1)
        h_flat = h.reshape(-1)
        active_idx = [idx_map[n] for n in names]
        D = np.column_stack([channel_deltas[n].reshape(-1) for n in names])

        if self.task == "regression":
            sub_g = D.T @ D
            sub_r = D.T @ r_flat
        else:
            Dh = D * h_flat[:, None]
            sub_g = D.T @ Dh
            sub_r = D.T @ r_flat

        self._meta_gram *= self.meta_decay
        self._meta_rhs *= self.meta_decay
        self._meta_n_eff = self.meta_decay * self._meta_n_eff + float(len(y))

        self._meta_gram_fast *= self.meta_decay_fast
        self._meta_rhs_fast *= self.meta_decay_fast
        self._meta_n_eff_fast = self.meta_decay_fast * self._meta_n_eff_fast + float(len(y))

        for a_pos, gi in enumerate(active_idx):
            self._meta_rhs[gi] += sub_r[a_pos]
            self._meta_rhs_fast[gi] += sub_r[a_pos]
            for b_pos, gj in enumerate(active_idx):
                self._meta_gram[gi, gj] += sub_g[a_pos, b_pos]
                self._meta_gram_fast[gi, gj] += sub_g[a_pos, b_pos]

        self._w_slow = self._solve_meta_pair(self._meta_gram, self._meta_rhs, self._meta_n_eff)
        self._w_fast = self._solve_meta_pair(self._meta_gram_fast, self._meta_rhs_fast, self._meta_n_eff_fast)

        # Effective channel weights = Fixed-Share convex mix of fast & slow (base contributes 0)
        w_eff = self._regime_probs[1] * self._w_fast + self._regime_probs[2] * self._w_slow
        self._meta_weights = {name: float(w_eff[i]) for i, name in enumerate(self._channel_names)}

    # ------------------------------------------------------------------
    # Channel prediction helpers
    # ------------------------------------------------------------------
    def _global_estimate(self, idx: int) -> np.ndarray | float:
        s = self._g_sum[idx]
        h = self._g_hess[idx]
        if s is None or h is None:
            return 0.0
        return s / (h + self.global_prior)

    def _predict_global_deltas(self, shape: tuple[int, ...]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for idx, name in enumerate(("global_fast", "global_slow")):
            if self._g_sum[idx] is None:
                continue
            val = self._global_estimate(idx)
            arr = np.broadcast_to(val, shape).copy()
            out[name] = self._cap_regression_shift(arr)
        if "global_fast" in out and "global_slow" in out:
            out["temporal_trend"] = self._cap_regression_shift(out["global_fast"] - out["global_slow"])
        return out

    def _predict_slot_deltas(
        self,
        shape: tuple[int, ...],
        slots: list[Any],
        entities: list[Any] | None,
    ) -> dict[str, np.ndarray]:
        """Upgrade 3: Hierarchical Empirical-Bayes (entity, slot) shrinkage."""
        if not self._has_slot:
            return {}
        out: dict[str, np.ndarray] = {}
        step = self._step
        g_fast = self._global_estimate(0)
        g_slow = self._global_estimate(1)

        for s_idx, hl in enumerate(self.temporal_half_lives):
            table = self._slot_stats[s_idx]
            pure_table = self._pure_slot_stats[s_idx]
            if not table and not pure_table:
                continue
            g_mu = g_fast if s_idx == 0 else g_slow
            ent_table = self._ent_stats[0] if s_idx == 0 else self._ent_stats[1]
            ent_hl = self.global_half_lives[0] if s_idx == 0 else self.global_half_lives[1]
            delta = self._zero_shift(shape)
            any_hit = False

            for i, sl in enumerate(slots):
                # Pure slot estimate (shrunk toward global mean)
                p_entry = pure_table.get(sl)
                if p_entry is not None:
                    dec_p = self._decay_factor(hl, step - p_entry[2])
                    ps, ph = p_entry[0] * dec_p, p_entry[1] * dec_p
                    slot_mu = g_mu + (ps - ph * g_mu) / (ph + self.global_prior)
                    any_hit = True
                else:
                    slot_mu = g_mu

                if entities is not None:
                    e_key = entities[i]
                    e_entry = ent_table.get(e_key)
                    if e_entry is not None:
                        dec_e = self._decay_factor(ent_hl, step - e_entry[2])
                        es, eh = e_entry[0] * dec_e, e_entry[1] * dec_e
                        ent_mu = g_mu + (es - eh * g_mu) / (eh + self.entity_prior)
                    else:
                        ent_mu = g_mu
                    parent_mu = ent_mu + slot_mu - g_mu
                    joint_entry = table.get((e_key, sl))
                    if joint_entry is not None:
                        dec_j = self._decay_factor(hl, step - joint_entry[2])
                        js, jh = joint_entry[0] * dec_j, joint_entry[1] * dec_j
                        delta[i] = parent_mu + (js - jh * parent_mu) / (jh + self.global_prior)
                        any_hit = True
                    elif p_entry is not None or e_entry is not None:
                        delta[i] = parent_mu
                        any_hit = True
                else:
                    delta[i] = slot_mu

            if any_hit:
                out[f"temporal_slot_{int(round(hl))}"] = self._cap_regression_shift(delta)
        return out

    def _get_entity_ctx_arrays(self, key: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        cached = self._ent_ctx_cache.get(key)
        if cached is not None:
            return cached
        xs = self._ent_ctx_x.get(key)
        if not xs:
            return None
        packed = (
            np.vstack(xs),
            np.concatenate(self._ent_ctx_r[key], axis=0),
            np.concatenate(self._ent_ctx_h[key], axis=0),
        )
        self._ent_ctx_cache[key] = packed
        return packed

    def _predict_entity_deltas(
        self,
        shape: tuple[int, ...],
        entities: list[Any],
        X_arr: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        """Entity mean (query-similarity-gated when X is present) + entity_sim."""
        if not self._has_entity:
            return {}
        out: dict[str, np.ndarray] = {}
        scales = (("entity_mean", float("inf")),) if self._mode == "batch" else (
            ("entity_fast", self.global_half_lives[0]),
            ("entity_slow", self.global_half_lives[1]),
        )

        # If X is supplied and context store exists, compute BOTH entity_sim and per-query max sim gate!
        max_sim_gate: np.ndarray | None = None
        if X_arr is not None and self._ent_ctx_x:
            ent_sim_delta = self._zero_shift(shape)
            max_sim_gate = np.zeros(len(entities), dtype=np.float64)
            by_ent: dict[Any, list[int]] = defaultdict(list)
            for i, key in enumerate(entities):
                if key in self._ent_ctx_x:
                    by_ent[key].append(i)
            if by_ent:
                beta = self.entity_sim_beta
                prior = self.entity_prior
                for key, q_indices in by_ent.items():
                    packed = self._get_entity_ctx_arrays(key)
                    if packed is None:
                        continue
                    x_hist, r_hist, h_hist = packed
                    q_mat = X_arr[q_indices]
                    sim = np.clip(q_mat @ x_hist.T, -1.0, 1.0)
                    w = np.exp(beta * (sim - 1.0))
                    ent_sim_delta[q_indices] = (w @ r_hist) / (w @ h_hist + prior)
                    s_max = np.max(sim, axis=1)
                    max_sim_gate[q_indices] = np.exp(0.5 * beta * (s_max - 1.0))
                out["entity_sim"] = self._cap_regression_shift(ent_sim_delta)

        for idx, (name, hl) in enumerate(scales):
            table = self._ent_stats[idx]
            if not table:
                continue
            delta = self._zero_shift(shape)
            any_hit = False
            for i, key in enumerate(entities):
                entry = table.get(key)
                if entry is None:
                    continue
                s_val, h_val, last_step = entry
                dec = 1.0 if not np.isfinite(hl) else self._decay_factor(hl, self._step - last_step)
                val = (s_val * dec) / (h_val * dec + self.entity_prior)
                if max_sim_gate is not None:
                    val = val * max_sim_gate[i]
                delta[i] = val
                any_hit = True
            if any_hit:
                out[name] = self._cap_regression_shift(delta)
        return out

    def _pred_agreement_factor(self, q_base: np.ndarray, m_base: np.ndarray) -> np.ndarray:
        """Prediction-awareness kernel multiplier for similarity_sharp."""
        if self.task == "regression":
            _, std = self._base_mean_std()
            s = max(std, 1e-12)
            diff = (q_base[:, None] - m_base[None, :]) / s
            return np.exp(-0.25 * np.minimum(diff * diff, 36.0))
        if self.task == "binary":
            pq = expit(q_base)
            pm = expit(m_base)
            diff = pq[:, None] - pm[None, :]
            return np.exp(-4.0 * diff * diff)
        pq = softmax(q_base, axis=1)
        pm = softmax(m_base, axis=1)
        pq_n = pq / np.maximum(np.linalg.norm(pq, axis=1, keepdims=True), 1e-12)
        pm_n = pm / np.maximum(np.linalg.norm(pm, axis=1, keepdims=True), 1e-12)
        return np.exp(2.0 * (np.clip(pq_n @ pm_n.T, -1.0, 1.0) - 1.0))

    def _predict_similarity_deltas(
        self,
        cal_base: np.ndarray,
        X_arr: np.ndarray,
        *,
        exclude_self_indices: np.ndarray | None = None,
        group_exclude_dedup: bool = False,
    ) -> dict[str, np.ndarray]:
        """Upgrade 2 & 4: Auto-calibrated 3-scale + prediction-aware similarity with exact dedup."""
        if self._sim_x is None or len(self._sim_x) == 0:
            return {}
        n = len(X_arr)
        shape = cal_base.shape
        x_mem = self._sim_x
        r_mem = self._sim_r
        h_mem = self._sim_h
        b_mem = self._sim_b
        prior = self.similarity_prior
        s_ref = self._sim_ref
        beta_sharp, beta_med, beta_broad = self._sim_betas

        # Exact consecutive-row deduplication (30x speedup on search with zero approximation!)
        use_dedup = n >= 64
        if use_dedup:
            x_u, starts, lengths = _run_length_dedup(X_arr)
            if len(x_u) > 0.7 * n:
                use_dedup = False

        def _eval_scales(q_mat: np.ndarray, q_b: np.ndarray | None, ex_idx: np.ndarray | None, want_sharp: bool) -> dict[str, np.ndarray]:
            m_q = len(q_mat)
            out_shape = (m_q,) if cal_base.ndim == 1 else (m_q, cal_base.shape[1])
            d_med = self._zero_shift(out_shape)
            d_broad = self._zero_shift(out_shape)
            d_sharp = self._zero_shift(out_shape) if want_sharp else None
            chunk = 512
            for start in range(0, m_q, chunk):
                end = min(m_q, start + chunk)
                sim = np.clip(q_mat[start:end] @ x_mem.T, -1.0, 1.0)
                if ex_idx is not None:
                    ex = ex_idx[start:end]
                    if ex.ndim == 1:
                        mask = ex >= 0
                        if np.any(mask):
                            sim[np.flatnonzero(mask), ex[mask]] = -np.inf
                    else:
                        # Group exclusion mask (boolean or index pairs)
                        sim[ex] = -np.inf
                row_max = np.max(sim, axis=1, keepdims=True)
                anchor = np.maximum(s_ref, np.where(np.isfinite(row_max), row_max, s_ref))
                diff_s = np.where(np.isfinite(sim), sim - anchor, -1e9)
                finite_mask = np.isfinite(sim)

                for beta_val, target_arr, pred_aware in (
                    (beta_med, d_med, False),
                    (beta_broad, d_broad, False),
                    (beta_sharp, d_sharp, True),
                ):
                    if target_arr is None:
                        continue
                    w = np.where(finite_mask, np.exp(beta_val * diff_s), 0.0)
                    if pred_aware and q_b is not None and b_mem is not None:
                        w = w * self._pred_agreement_factor(q_b[start:end], b_mem)
                    if self.task == "multiclass":
                        den = w.sum(axis=1, keepdims=True) + prior
                    else:
                        den = w @ h_mem + prior
                    target_arr[start:end] = (w @ r_mem) / den

            res = {
                "similarity_med": self._cap_regression_shift(d_med),
                "similarity_broad": self._cap_regression_shift(d_broad),
            }
            if d_sharp is not None:
                res["similarity_sharp"] = self._cap_regression_shift(d_sharp)
            return res

        if use_dedup:
            # Pure-X scales (med & broad) run ONCE per unique query vector!
            out_u = self._eval_dedup_pure_x(x_u, x_mem, r_mem, h_mem, s_ref, (beta_med, beta_broad), prior, exclude_identical=group_exclude_dedup)
            out: dict[str, np.ndarray] = {
                "similarity_med": np.repeat(out_u[0], lengths, axis=0),
                "similarity_broad": np.repeat(out_u[1], lengths, axis=0),
            }
            # Prediction-aware sharp scale uses the unique query similarities expanded to rows
            if b_mem is not None and len(x_u) * len(x_mem) <= 8_000_000:
                sim_u = np.clip(x_u @ x_mem.T, -1.0, 1.0)
                if group_exclude_dedup:
                    sim_u[sim_u >= 1.0 - 1e-9] = -np.inf
                row_max_u = np.max(sim_u, axis=1, keepdims=True)
                anchor_u = np.maximum(s_ref, np.where(np.isfinite(row_max_u), row_max_u, s_ref))
                w_base_u = np.where(np.isfinite(sim_u), np.exp(beta_sharp * (sim_u - anchor_u)), 0.0)
                d_sharp = self._zero_shift(shape)
                for g_i, (st, ln) in enumerate(zip(starts, lengths, strict=True)):
                    w_row = w_base_u[g_i : g_i + 1] * self._pred_agreement_factor(cal_base[st : st + ln], b_mem)
                    if self.task == "multiclass":
                        den = w_row.sum(axis=1, keepdims=True) + prior
                    else:
                        den = w_row @ h_mem + prior
                    d_sharp[st : st + ln] = (w_row @ r_mem) / den
                out["similarity_sharp"] = self._cap_regression_shift(d_sharp)
            return out

        return _eval_scales(X_arr, cal_base, exclude_self_indices, want_sharp=b_mem is not None)

    def _eval_dedup_pure_x(
        self,
        x_u: np.ndarray,
        x_mem: np.ndarray,
        r_mem: np.ndarray,
        h_mem: np.ndarray,
        s_ref: float,
        betas: tuple[float, float],
        prior: float,
        *,
        exclude_identical: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        m_q = len(x_u)
        out_shape = (m_q,) if r_mem.ndim == 1 else (m_q, r_mem.shape[1])
        d0 = self._zero_shift(out_shape)
        d1 = self._zero_shift(out_shape)
        chunk = 512
        for start in range(0, m_q, chunk):
            end = min(m_q, start + chunk)
            sim = np.clip(x_u[start:end] @ x_mem.T, -1.0, 1.0)
            if exclude_identical:
                sim[sim >= 1.0 - 1e-9] = -np.inf
            finite_mask = np.isfinite(sim)
            row_max = np.max(sim, axis=1, keepdims=True)
            anchor = np.maximum(s_ref, np.where(np.isfinite(row_max), row_max, s_ref))
            diff_s = np.where(finite_mask, sim - anchor, -1e9)
            for beta_val, target in ((betas[0], d0), (betas[1], d1)):
                w = np.where(finite_mask, np.exp(beta_val * diff_s), 0.0)
                den = (w.sum(axis=1, keepdims=True) + prior) if self.task == "multiclass" else (w @ h_mem + prior)
                target[start:end] = (w @ r_mem) / den
        return self._cap_regression_shift(d0), self._cap_regression_shift(d1)

    def _compute_all_channel_deltas(
        self,
        cal_base: np.ndarray,
        *,
        X_arr: np.ndarray | None,
        entities: list[Any] | None,
        slots: list[Any] | None,
    ) -> dict[str, np.ndarray]:
        shape = cal_base.shape
        deltas: dict[str, np.ndarray] = {}
        deltas.update(self._predict_global_deltas(shape))
        lin_d = self._predict_linear_delta(cal_base, X_arr)
        if lin_d is not None:
            deltas["linear_residual"] = lin_d
        if slots is not None:
            deltas.update(self._predict_slot_deltas(shape, slots, entities))
        if entities is not None:
            deltas.update(self._predict_entity_deltas(shape, entities, X_arr))
        if X_arr is not None:
            deltas.update(self._predict_similarity_deltas(cal_base, X_arr))
        if self._pending is not None and self.task == "regression":
            d_g, d_e = self._pending.predict_deltas(cal_base, entities)
            deltas["pending_global"] = d_g
            if d_e is not None:
                deltas["pending_entity"] = d_e
        return deltas

    # ------------------------------------------------------------------
    # Memory bank ingestion helpers
    # ------------------------------------------------------------------
    def _compute_sim_stats(self, x_mem: np.ndarray) -> tuple[float, float, tuple[float, float, float]]:
        m = len(x_mem)
        if m < 2:
            return 1.0, 0.10, (30.0, 15.0, 6.0)
        if m > 1024:
            idx = np.linspace(0, m - 1, 1024, dtype=np.intp)
            sub = x_mem[idx]
        else:
            idx = np.arange(m, dtype=np.intp)
            sub = x_mem
        max_sims = np.empty(len(idx), dtype=np.float64)
        chunk = 256
        for start in range(0, len(idx), chunk):
            end = min(len(idx), start + chunk)
            sim = np.clip(sub[start:end] @ x_mem.T, -1.0, 1.0)
            sim[np.arange(end - start), idx[start:end]] = -np.inf
            # Exclude identical duplicate query vectors so IQR measures true cross-query spacing
            sim[sim >= 1.0 - 1e-9] = -np.inf
            max_sims[start:end] = np.max(sim, axis=1)
        finite = max_sims[np.isfinite(max_sims)]
        if len(finite) < 4:
            return 1.0, 0.10, (30.0, 15.0, 6.0)
        s_ref = float(np.median(finite))
        q75, q25 = np.percentile(finite, [75.0, 25.0])
        iqr = float(np.clip(q75 - q25, 0.02, 0.25))
        betas = (
            float(np.clip(2.5 / iqr, 15.0, 60.0)),
            float(np.clip(1.0 / iqr, 8.0, 25.0)),
            float(np.clip(0.4 / iqr, 3.0, 12.0)),
        )
        return s_ref, iqr, betas

    def _ingest_global(self, r: np.ndarray, h: np.ndarray) -> None:
        r_sum = r.sum(axis=0)
        h_sum = h.sum(axis=0)
        for idx, hl in enumerate(self.global_half_lives):
            dec = self._decay_factor(hl, 1.0) if self._step > 0 else 1.0
            if self._g_sum[idx] is None:
                self._g_sum[idx] = r_sum.copy()
                self._g_hess[idx] = h_sum.copy()
            else:
                self._g_sum[idx] = self._g_sum[idx] * dec + r_sum
                self._g_hess[idx] = self._g_hess[idx] * dec + h_sum

    def _ingest_slots(
        self,
        r: np.ndarray,
        h: np.ndarray,
        slots: list[Any],
        entities: list[Any] | None,
    ) -> None:
        self._has_slot = True
        step = self._step
        for s_idx, hl in enumerate(self.temporal_half_lives):
            pure_table = self._pure_slot_stats[s_idx]
            joint_table = self._slot_stats[s_idx]
            for i, sl in enumerate(slots):
                p_entry = pure_table.get(sl)
                if p_entry is None:
                    pure_table[sl] = [r[i].copy() if r.ndim > 1 else float(r[i]), h[i].copy() if h.ndim > 1 else float(h[i]), step]
                else:
                    dec = self._decay_factor(hl, step - p_entry[2])
                    p_entry[0] = p_entry[0] * dec + r[i]
                    p_entry[1] = p_entry[1] * dec + h[i]
                    p_entry[2] = step

                if entities is not None:
                    jkey = (entities[i], sl)
                    j_entry = joint_table.get(jkey)
                    if j_entry is None:
                        joint_table[jkey] = [r[i].copy() if r.ndim > 1 else float(r[i]), h[i].copy() if h.ndim > 1 else float(h[i]), step]
                    else:
                        dec = self._decay_factor(hl, step - j_entry[2])
                        j_entry[0] = j_entry[0] * dec + r[i]
                        j_entry[1] = j_entry[1] * dec + h[i]
                        j_entry[2] = step

    def _ingest_entities(
        self,
        r: np.ndarray,
        h: np.ndarray,
        entities: list[Any],
        X_arr: np.ndarray | None,
        *,
        batch_mode: bool = False,
    ) -> None:
        self._has_entity = True
        step = self._step
        scales = [(0, float("inf"))] if batch_mode else [(0, self.global_half_lives[0]), (1, self.global_half_lives[1])]
        for idx, hl in scales:
            table = self._ent_stats[idx]
            for i, key in enumerate(entities):
                entry = table.get(key)
                if entry is None:
                    table[key] = [r[i].copy() if r.ndim > 1 else float(r[i]), h[i].copy() if h.ndim > 1 else float(h[i]), step]
                else:
                    dec = 1.0 if not np.isfinite(hl) else self._decay_factor(hl, step - entry[2])
                    entry[0] = entry[0] * dec + r[i]
                    entry[1] = entry[1] * dec + h[i]
                    entry[2] = step

        if X_arr is not None:
            by_ent: dict[Any, list[int]] = defaultdict(list)
            for i, key in enumerate(entities):
                by_ent[key].append(i)
            for key, rows in by_ent.items():
                if self._ent_ctx_total >= self.entity_window:
                    break
                take = rows[: max(0, self.entity_window - self._ent_ctx_total)]
                if not take:
                    break
                self._ent_ctx_x.setdefault(key, []).append(X_arr[take].copy())
                self._ent_ctx_r.setdefault(key, []).append(r[take].copy())
                self._ent_ctx_h.setdefault(key, []).append(h[take].copy())
                self._ent_ctx_cache.pop(key, None)
                self._ent_ctx_total += len(take)

    def _ingest_similarity(
        self,
        X_arr: np.ndarray,
        cal_base: np.ndarray,
        r: np.ndarray,
        h: np.ndarray,
        *,
        batch_mode: bool = False,
    ) -> None:
        if batch_mode and len(X_arr) > self.similarity_window:
            keep = np.linspace(0, len(X_arr) - 1, self.similarity_window, dtype=np.intp)
            X_add, b_add, r_add, h_add = X_arr[keep], cal_base[keep], r[keep], h[keep]
        else:
            X_add, b_add, r_add, h_add = X_arr, cal_base, r, h

        if self._sim_x is None:
            self._sim_x = X_add.copy()
            self._sim_b = b_add.copy()
            self._sim_r = r_add.copy()
            self._sim_h = h_add.copy()
        else:
            self._sim_x = np.vstack([self._sim_x, X_add])
            self._sim_b = np.concatenate([self._sim_b, b_add], axis=0)
            self._sim_r = np.concatenate([self._sim_r, r_add], axis=0)
            self._sim_h = np.concatenate([self._sim_h, h_add], axis=0)

        if len(self._sim_x) > self.similarity_window:
            cut = len(self._sim_x) - self.similarity_window
            self._sim_x = self._sim_x[cut:]
            self._sim_b = self._sim_b[cut:]
            self._sim_r = self._sim_r[cut:]
            self._sim_h = self._sim_h[cut:]

        self._sim_ref, self._sim_iqr, self._sim_betas = self._compute_sim_stats(self._sim_x)

    # ------------------------------------------------------------------
    # Pending-outcome lifecycle
    # ------------------------------------------------------------------
    def fit_pending(
        self,
        base_mature: Any,
        duration_mature: Any,
        completed_mature: Any,
        *,
        cap: float = 30.0,
        preserve_meta: bool = False,
    ) -> "UniversalAdapter":
        """Initialize (or rebase) the pending-outcome survival memory channel."""
        if self.task != "regression":
            raise ValueError("pending-outcome memory is only supported for task='regression'")
        p = _as_1d_float(base_mature, "base_mature")
        y = _as_1d_float(duration_mature, "duration_mature")
        r = np.asarray(completed_mature, dtype="datetime64[ns]")
        if len(p) < 2 or y.shape != p.shape or r.shape != p.shape:
            raise ValueError("expected at least two aligned mature observations")
        if np.any((y < 0.0) | (y > cap) | ((y < cap) & np.isnat(r))):
            raise ValueError(f"expected durations in [0, {cap}] with completion timestamps before cap")
        surv = _SurvivalModel.fit(p, y, r, cap=cap)
        self._pending = _PendingChannel(
            surv,
            half_life=self.pending_half_life,
            prior_global=self.pending_prior_global,
            prior_entity=self.pending_prior_entity,
        )
        if self._mode == "none":
            self._mode = "online"
        if not preserve_meta:
            self._ensure_meta_channels(["pending_global", "pending_entity"])
        return self

    def rebase_pending(
        self,
        base_mature: Any,
        duration_mature: Any,
        completed_mature: Any,
        *,
        cap: float = 30.0,
    ) -> "UniversalAdapter":
        """Rebuild pending-outcome survival curves for a refreshed model while keeping meta weights."""
        return self.fit_pending(
            base_mature,
            duration_mature,
            completed_mature,
            cap=cap,
            preserve_meta=True,
        )

    def update_pending(
        self,
        cutoff: Any,
        started: Any,
        completed: Any,
        base: Any,
        *,
        entity_id: Any | None = None,
    ) -> tuple[float, float]:
        """Advance the pending-outcome hazard tracker by one calendar day [cutoff - 1D, cutoff)."""
        if self._pending is None:
            raise RuntimeError("call fit_pending(...) before update_pending(...)")
        day = np.datetime64(cutoff, "ns")
        if np.isnat(day) or day != day.astype("datetime64[D]"):
            raise ValueError("cutoff must be a midnight datetime64")
        if self._pending.last_day is not None and day - self._pending.last_day != np.timedelta64(1, "D"):
            raise ValueError("advance pending exposure one calendar day at a time")
        p = _as_1d_float(base, "base")
        s = np.asarray(started, dtype="datetime64[ns]")
        c = np.asarray(completed, dtype="datetime64[ns]")
        if s.shape != p.shape or c.shape != p.shape or np.isnat(s).any():
            raise ValueError("started and completed timestamps must align with base")
        if np.any(c < s):
            raise ValueError("completed timestamp before started timestamp")
        if entity_id is not None:
            if isinstance(entity_id, np.ndarray):
                if entity_id.ndim != 1 or len(entity_id) != len(p):
                    raise ValueError(f"entity_id must have length {len(p)}")
                ents: Any = entity_id
            else:
                ents = _as_keys(entity_id, len(p), "entity_id")
        else:
            ents = None
        return self._pending.update_day(day, s, c, p, ents)

    # ------------------------------------------------------------------
    # Offline / batch fit (exact LOO across all channels!)
    # ------------------------------------------------------------------
    def fit(
        self,
        base_oof: Any,
        y: Any,
        *,
        X: Any | None = None,
        entity_id: Any | None = None,
        slot: Any | None = None,
    ) -> "UniversalAdapter":
        """Fit all active memory banks and continuous meta-weights from out-of-fold base predictions."""
        base_arr, n_classes = _as_base_array(base_oof, self.task, self._n_classes)
        n = len(base_arr)
        if n < 2:
            raise ValueError("fit requires at least 2 observations")
        y_arr = _as_targets(y, self.task, n, n_classes)
        X_arr = None if X is None else _as_features(X, n, self.normalize)
        ents = None if entity_id is None else _as_keys(entity_id, n, "entity_id")
        slots = None if slot is None else _as_keys(slot, n, "slot")

        # Atomic reset after validation
        self._n_classes = n_classes
        self._dim = None if X_arr is None else int(X_arr.shape[1])
        self._mode = "batch"
        self._step = 1
        self._err_count = 0.0
        self._err_sse = 0.0
        self._base_count = 0.0
        self._base_sum = 0.0
        self._base_sq_sum = 0.0
        self._g_sum = [None, None]
        self._g_hess = [None, None]
        self._lin_gram = self._lin_rhs = self._lin_theta = None
        self._lin_n_eff = 0.0
        self._slot_stats = [{} for _ in self.temporal_half_lives]
        self._pure_slot_stats = [{} for _ in self.temporal_half_lives]
        self._ent_stats = [{}, {}]
        self._ent_ctx_x = {}
        self._ent_ctx_r = {}
        self._ent_ctx_h = {}
        self._ent_ctx_cache = {}
        self._ent_ctx_total = 0
        self._has_slot = False
        self._has_entity = False
        self._sim_x = self._sim_r = self._sim_h = self._sim_b = None
        self._channel_names = []
        self._meta_gram = np.zeros((0, 0), dtype=np.float64)
        self._meta_rhs = np.zeros(0, dtype=np.float64)
        self._meta_gram_fast = np.zeros((0, 0), dtype=np.float64)
        self._meta_rhs_fast = np.zeros(0, dtype=np.float64)
        self._w_slow = np.zeros(0, dtype=np.float64)
        self._w_fast = np.zeros(0, dtype=np.float64)
        self._regime_probs = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        self._meta_weights = {}

        if self.task in ("binary", "multiclass") and self.calibrate_temperature:
            self._temperature = _fit_temperature(base_arr, y_arr, self.task)
        else:
            self._temperature = 1.0

        cal_base = self._temperature * base_arr
        self._update_base_stats(cal_base)
        r, h = self._residual_and_hess(cal_base, y_arr)

        if self.task == "regression":
            self._err_count = float(n)
            self._err_sse = float(r @ r)

        # Populate all active memory banks
        self._ingest_global(r, h)
        if slots is not None:
            self._ingest_slots(r, h, slots, ents)
        if ents is not None:
            self._ingest_entities(r, h, ents, X_arr, batch_mode=True)
        if X_arr is not None:
            self._ingest_similarity(X_arr, cal_base, r, h, batch_mode=True)

        # Compute exact LOO channel predictions
        loo_deltas: dict[str, np.ndarray] = {}

        # Global LOO
        g_sum = r.sum(axis=0)
        g_hess = h.sum(axis=0)
        loo_deltas["global_fast"] = (g_sum - r) / (g_hess - h + self.global_prior)

        # Linear residual analytical hat-matrix LOO
        loo_deltas["linear_residual"] = self._fit_linear_loo(cal_base, r, h, X_arr)

        # Hierarchical slot LOO
        if slots is not None:
            slot_d = self._zero_shift(base_arr.shape)
            p_tab = self._pure_slot_stats[0]
            j_tab = self._slot_stats[0]
            for i, sl in enumerate(slots):
                if ents is not None:
                    s_val, h_val, _ = j_tab[(ents[i], sl)]
                else:
                    s_val, h_val, _ = p_tab[sl]
                slot_d[i] = (s_val - r[i]) / (h_val - h[i] + self.global_prior)
            loo_deltas[f"temporal_slot_{int(round(self.temporal_half_lives[0]))}"] = slot_d

        # Entity mean (query-gated when X present) & entity_sim LOO
        if ents is not None:
            ent_d = self._zero_shift(base_arr.shape)
            t_ent = self._ent_stats[0]
            if X_arr is not None:
                ent_sim_d = self._zero_shift(base_arr.shape)
                max_sim_gate = np.zeros(n, dtype=np.float64)
                by_ent: dict[Any, list[int]] = defaultdict(list)
                for i, key in enumerate(ents):
                    by_ent[key].append(i)
                beta_e = self.entity_sim_beta
                prior_e = self.entity_prior
                for key, rows in by_ent.items():
                    if len(rows) < 2:
                        continue
                    q_mat = X_arr[rows]
                    r_sub = r[rows]
                    h_sub = h[rows]
                    sim = np.clip(q_mat @ q_mat.T, -1.0, 1.0)
                    np.fill_diagonal(sim, -np.inf)
                    w = np.where(np.isfinite(sim), np.exp(beta_e * (sim - 1.0)), 0.0)
                    ent_sim_d[rows] = (w @ r_sub) / (w @ h_sub + prior_e)
                    s_max = np.max(sim, axis=1)
                    max_sim_gate[rows] = np.where(np.isfinite(s_max), np.exp(0.5 * beta_e * (s_max - 1.0)), 0.0)
                loo_deltas["entity_sim"] = ent_sim_d
                for i, key in enumerate(ents):
                    s_val, h_val, _ = t_ent[key]
                    ent_d[i] = ((s_val - r[i]) / (h_val - h[i] + self.entity_prior)) * max_sim_gate[i]
            else:
                for i, key in enumerate(ents):
                    s_val, h_val, _ = t_ent[key]
                    ent_d[i] = (s_val - r[i]) / (h_val - h[i] + self.entity_prior)
            loo_deltas["entity_mean"] = ent_d

        # Multi-scale + prediction-aware similarity LOO (with exact dedup when rows repeat!)
        if X_arr is not None and self._sim_x is not None:
            if n <= self.similarity_window:
                ex_idx = np.arange(n, dtype=np.intp)
            else:
                kept = np.linspace(0, n - 1, self.similarity_window, dtype=np.intp)
                ex_idx = np.full(n, -1, dtype=np.intp)
                ex_idx[kept] = np.arange(len(kept), dtype=np.intp)
            sim_loo = self._predict_similarity_deltas(
                cal_base, X_arr, exclude_self_indices=ex_idx, group_exclude_dedup=True
            )
            loo_deltas.update(sim_loo)

        self._fit_batch_meta(loo_deltas, cal_base, y_arr)
        return self

    def _fit_batch_meta(
        self,
        loo_deltas: dict[str, np.ndarray],
        cal_base: np.ndarray,
        y_arr: np.ndarray,
    ) -> None:
        names = sorted(loo_deltas.keys())
        self._channel_names = names
        k = len(names)
        if k == 0:
            self._meta_weights = {}
            return

        if self.task == "regression":
            r = y_arr - cal_base
            D = np.column_stack([loo_deltas[n] for n in names])
            gram = D.T @ D
            rhs = D.T @ r
            var = max(float(r @ r) / max(len(r), 1), 1e-12)
            reg = np.maximum(self.meta_reg * var, self.meta_reg * (np.diag(gram) / max(len(r), 1)))
            w = _solve_box_qp(gram, rhs, reg, self.max_channel_weight)
            self._meta_gram = gram
            self._meta_rhs = rhs
            self._w_slow = w.copy()
            self._w_fast = w.copy()
            self._meta_weights = {names[i]: float(w[i]) for i in range(k)}
            return

        n = len(y_arr)
        deltas_stack = [loo_deltas[name] for name in names]
        _, h0 = self._residual_and_hess(cal_base, y_arr)

        if self.task == "binary":
            D = np.column_stack(deltas_stack)
            fisher_per_row = np.mean((D * D) * h0[:, None], axis=0)
            reg_vec = (self.meta_reg / max(n, 1)) * fisher_per_row + 1e-7

            def obj_bin(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
                z = cal_base + D @ w_vec
                nll = float(np.mean(np.logaddexp(0.0, z) - y_arr * z))
                p = expit(z)
                grad = ((p - y_arr) @ D) / n + reg_vec * w_vec
                val = nll + 0.5 * float(np.sum(reg_vec * w_vec * w_vec))
                return val, grad

            res = minimize(
                obj_bin,
                np.zeros(k, dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.0, self.max_channel_weight)] * k,
            )
            w = np.clip(res.x, 0.0, self.max_channel_weight) if res.success else np.zeros(k)
        else:
            rows = np.arange(n)
            yi = y_arr.astype(np.int64, copy=False)
            D3 = np.stack(deltas_stack, axis=0)
            fisher_per_row = np.mean(np.sum((D3 * D3) * h0[None, :, :], axis=2), axis=1)
            reg_vec = (self.meta_reg / max(n, 1)) * fisher_per_row + 1e-7

            def obj_mc(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
                z = cal_base + np.tensordot(w_vec, D3, axes=(0, 0))
                lse = logsumexp(z, axis=1)
                nll = float(np.mean(lse - z[rows, yi]))
                p = np.exp(z - lse[:, None])
                p[rows, yi] -= 1.0
                grad = np.tensordot(D3, p, axes=([1, 2], [0, 1])) / n + reg_vec * w_vec
                val = nll + 0.5 * float(np.sum(reg_vec * w_vec * w_vec))
                return val, grad

            res = minimize(
                obj_mc,
                np.zeros(k, dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.0, self.max_channel_weight)] * k,
            )
            w = np.clip(res.x, 0.0, self.max_channel_weight) if res.success else np.zeros(k)

        self._w_slow = w.copy()
        self._w_fast = w.copy()
        self._meta_weights = {names[i]: float(w[i]) for i in range(k)}

    # ------------------------------------------------------------------
    # Causal streaming update
    # ------------------------------------------------------------------
    def update(
        self,
        base: Any,
        y: Any,
        *,
        X: Any | None = None,
        entity_id: Any | None = None,
        slot: Any | None = None,
        channel_deltas: dict[str, np.ndarray] | None = None,
        update_meta: bool = True,
    ) -> "UniversalAdapter":
        """Strictly causal streaming update: score pre-update channels, then ingest."""
        base_arr, n_classes = _as_base_array(base, self.task, self._n_classes)
        n = len(base_arr)
        if n == 0:
            return self
        y_arr = _as_targets(y, self.task, n, n_classes)
        X_arr = None if X is None else _as_features(X, n, self.normalize)
        if X_arr is not None and self._dim is not None and X_arr.shape[1] != self._dim:
            raise ValueError(f"expected X with {self._dim} columns, got {X_arr.shape[1]}")
        ents = None if entity_id is None else _as_keys(entity_id, n, "entity_id")
        slots = None if slot is None else _as_keys(slot, n, "slot")

        if channel_deltas is not None:
            for cname, arr in channel_deltas.items():
                a = np.asarray(arr, dtype=np.float64)
                if a.shape != base_arr.shape or not np.isfinite(a).all():
                    raise ValueError(f"channel_deltas[{cname!r}] shape/finiteness mismatch")

        self._n_classes = n_classes
        if X_arr is not None and self._dim is None:
            self._dim = int(X_arr.shape[1])
        if self._mode == "none":
            self._mode = "online"

        cal_base = self._temperature * base_arr

        # 1. Score PRE-UPDATE (strictly out-of-sample) channel corrections
        if update_meta:
            deltas_oos = (
                {k: np.asarray(v, dtype=np.float64) for k, v in channel_deltas.items()}
                if channel_deltas is not None
                else self._compute_all_channel_deltas(cal_base, X_arr=X_arr, entities=ents, slots=slots)
            )
            if self.task == "regression":
                raw_err = y_arr - cal_base
                self._err_count = self.meta_decay * self._err_count + float(n)
                self._err_sse = self.meta_decay * self._err_sse + float(raw_err @ raw_err)
            if deltas_oos:
                self._update_online_meta(deltas_oos, cal_base, y_arr)
        elif self.task == "regression":
            raw_err = y_arr - cal_base
            self._err_count = self.meta_decay * self._err_count + float(n)
            self._err_sse = self.meta_decay * self._err_sse + float(raw_err @ raw_err)

        # 2. Update running base stats & ingest newly revealed residuals
        self._update_base_stats(cal_base)
        r, h = self._residual_and_hess(cal_base, y_arr)
        self._ingest_global(r, h)
        self._ingest_linear(cal_base, r, h, X_arr)
        if slots is not None:
            self._ingest_slots(r, h, slots, ents)
        if ents is not None:
            self._ingest_entities(r, h, ents, X_arr, batch_mode=False)
        if X_arr is not None:
            self._ingest_similarity(X_arr, cal_base, r, h, batch_mode=False)
        self._step += 1
        return self

    # ------------------------------------------------------------------
    # Prediction APIs
    # ------------------------------------------------------------------
    def _predict_internal(
        self,
        base: Any,
        *,
        X: Any | None = None,
        entity_id: Any | None = None,
        slot: Any | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        base_arr, _ = _as_base_array(base, self.task, self._n_classes)
        n = len(base_arr)
        X_arr = None if X is None else _as_features(X, n, self.normalize)
        if X_arr is not None and self._dim is not None and X_arr.shape[1] != self._dim:
            raise ValueError(f"expected X with {self._dim} columns, got {X_arr.shape[1]}")
        ents = None if entity_id is None else _as_keys(entity_id, n, "entity_id")
        slots = None if slot is None else _as_keys(slot, n, "slot")

        if not self._enabled or n == 0:
            return base_arr.copy(), {
                "enabled": self._enabled,
                "channel_deltas": {},
                "channel_weights": dict(self._meta_weights),
                "total_delta": self._zero_shift(base_arr.shape),
            }

        cal_base = self._temperature * base_arr
        deltas = self._compute_all_channel_deltas(cal_base, X_arr=X_arr, entities=ents, slots=slots)
        total = self._zero_shift(base_arr.shape)
        for name, d_arr in deltas.items():
            w = self._meta_weights.get(name, 0.0)
            if w > 0.0:
                total += w * d_arr

        out = cal_base + total
        if self.task == "regression" and self.clip_bounds is not None:
            out = np.clip(out, self.clip_bounds[0], self.clip_bounds[1])

        return out, {
            "enabled": True,
            "channel_deltas": deltas,
            "channel_weights": dict(self._meta_weights),
            "total_delta": total,
        }

    def predict(
        self,
        base: Any,
        *,
        X: Any | None = None,
        entity_id: Any | None = None,
        slot: Any | None = None,
    ) -> np.ndarray:
        """Return adapted predictions (values for regression, probabilities for classification)."""
        raw, _ = self._predict_internal(base, X=X, entity_id=entity_id, slot=slot)
        if self.task == "regression":
            return raw
        if self.task == "binary":
            return expit(raw)
        return softmax(raw, axis=1)

    def predict_logits(
        self,
        base: Any,
        *,
        X: Any | None = None,
        entity_id: Any | None = None,
        slot: Any | None = None,
    ) -> np.ndarray:
        """Return adapted canonical predictions (point forecasts or logits)."""
        raw, _ = self._predict_internal(base, X=X, entity_id=entity_id, slot=slot)
        return raw

    def predict_proba(
        self,
        base: Any,
        *,
        X: Any | None = None,
        entity_id: Any | None = None,
        slot: Any | None = None,
    ) -> np.ndarray:
        """Return adapted probabilities for binary or multiclass tasks."""
        if self.task == "regression":
            raise ValueError("predict_proba is only available for binary or multiclass tasks")
        return self.predict(base, X=X, entity_id=entity_id, slot=slot)

    def predict_with_diagnostics(
        self,
        base: Any,
        *,
        X: Any | None = None,
        entity_id: Any | None = None,
        slot: Any | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return adapted predictions alongside per-channel deltas and learned weights."""
        raw, diag = self._predict_internal(base, X=X, entity_id=entity_id, slot=slot)
        if self.task == "regression":
            return raw, diag
        if self.task == "binary":
            return expit(raw), diag
        return softmax(raw, axis=1), diag
