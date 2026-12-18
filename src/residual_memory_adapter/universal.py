"""Universal Residual Memory Adapter (RepresentationAdapter).

Experimental nonparametric + linear-residual streaming adapter for frozen
predictors exposing ``(phi(x), m0(x))`` — an embedding/feature vector ``phi``
and frozen base logits or predictions ``m0`` (e.g. CLIP/VLM embeddings, frozen
text encoder/LLM hidden states, tabular foundation model representations, or
black-box predictors).

Capabilities:
  1. Frozen backbone & head: zero backpropagation, instant ``disable()`` rollback.
  2. Multi-task support: ``"binary"``, ``"multiclass"``, and ``"regression"``.
  3. Optional 3-scale residual hierarchy (``include_linear_residual=True``):
       Scale 0: Frozen base anchor ``m0``.
       Scale 1: Recency-weighted global recalibration (active-support temperature
                + optional class bias for multiclass, Platt for binary, affine
                ridge for regression).
       Scale 2: Frozen-anchored recency-weighted ridge-logistic / ridge-softmax /
                ridge linear residual solved via NumPy Jacobi-preconditioned
                Newton-CG.
       Scale 3: Pseudo-Huber local IRLS (stacked on Scale 2, Scale 1, or Scale 0)
                plus unanchored ``escape_*`` experts.
  4. Heuristic lag tempering (``enable_lag_tempering=True``) for delayed-feedback
     windows (no-op at zero lag or zero drift).
  5. Tempered Discounted Fixed-Share aggregation with selective buffer eviction
     (``evict(sample_ids)``). With ``exact_interleaved=True``, replays surviving
     post-eviction batches to recompute interleaved meta-scores (higher cost than
     fast buffer-only eviction; see ``docs/standards-and-gaps.md`` for caveats).
  6. Representation geometry diagnostic (``diagnose_representation``) computing
     participation ratio ``PR(phi)``, linear predictability ``R^2(phi -> m0)``,
     and pairwise cosine concentration as an exploratory heuristic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .core import sigmoid
from .online import (
    _fit_global_recal_binary,
    _fit_global_recal_regression,
    exact_local_irls_step,
)


@dataclass(frozen=True)
class UniversalExpertSpec:
    """Configuration for a single expert inside ``RepresentationAdapter``."""

    name: str
    kind: str  # "frozen", "global", "linear", "local", "local_on_linear", "escape"
    global_hl: float = 0.0
    local_hl: float = 0.0
    kappa: float = 15.0
    lam: float = 1.0
    linear_hl: float = 0.0
    linear_l2: float = 4.0


UNIVERSAL_DEFAULT_EXPERTS: tuple[UniversalExpertSpec, ...] = (
    UniversalExpertSpec("frozen_base", "frozen", global_hl=0.0),
    UniversalExpertSpec("global_fast", "global", global_hl=200.0),
    UniversalExpertSpec("global_med", "global", global_hl=800.0),
    # Raw-anchored local experts: surgical localized repair without disturbing intact classes
    UniversalExpertSpec("local_raw_sharp_fast", "local", global_hl=0.0, local_hl=200.0, kappa=25.0, lam=0.8),
    UniversalExpertSpec("local_raw_broad_med", "local", global_hl=0.0, local_hl=600.0, kappa=12.0, lam=1.2),
    # Hierarchical global+local experts: optimal under simultaneous global + localized shift
    UniversalExpertSpec("local_hier_sharp_fast", "local", global_hl=200.0, local_hl=150.0, kappa=25.0, lam=0.8),
    UniversalExpertSpec("local_hier_mid_med", "local", global_hl=500.0, local_hl=500.0, kappa=15.0, lam=1.2),
    UniversalExpertSpec("local_hier_broad_slow", "local", global_hl=1600.0, local_hl=2000.0, kappa=10.0, lam=2.5),
    # Unanchored escape-hatch experts: recover when frozen head m0 is severely inverted
    UniversalExpertSpec("escape_fast", "escape", global_hl=0.0, local_hl=250.0, kappa=20.0, lam=1.0),
    UniversalExpertSpec("escape_med", "escape", global_hl=0.0, local_hl=800.0, kappa=12.0, lam=1.5),
)


UNIVERSAL_3SCALE_EXPERTS: tuple[UniversalExpertSpec, ...] = (
    UniversalExpertSpec("frozen_base", "frozen"),
    UniversalExpertSpec("global_fast", "global", global_hl=200.0),
    UniversalExpertSpec("global_med", "global", global_hl=800.0),
    # Scale 2: Frozen-anchored recency-weighted Ridge linear semantic residuals
    UniversalExpertSpec("lin_sharp", "linear", linear_hl=250.0, linear_l2=1.0),
    UniversalExpertSpec("lin_fast", "linear", linear_hl=500.0, linear_l2=2.5),
    UniversalExpertSpec("lin_med", "linear", linear_hl=1600.0, linear_l2=6.0),
    # Scale 3: Exact Pseudo-Huber local IRLS stacked ON TOP of linear semantic residuals
    UniversalExpertSpec(
        "local_on_lin_sharp", "local_on_linear", linear_hl=250.0, linear_l2=1.0, local_hl=150.0, kappa=22.0, lam=1.2
    ),
    UniversalExpertSpec(
        "local_on_lin_med", "local_on_linear", linear_hl=1600.0, linear_l2=6.0, local_hl=600.0, kappa=14.0, lam=1.5
    ),
    # Raw & global-anchored local + unanchored escape experts
    UniversalExpertSpec("local_raw_sharp_fast", "local", global_hl=0.0, local_hl=200.0, kappa=25.0, lam=0.8),
    UniversalExpertSpec("local_hier_mid_med", "local", global_hl=500.0, local_hl=500.0, kappa=15.0, lam=1.2),
    UniversalExpertSpec("escape_fast", "escape", local_hl=250.0, kappa=20.0, lam=1.0),
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis."""
    z = np.asarray(logits, dtype=np.float64)
    z_max = np.max(z, axis=-1, keepdims=True)
    e = np.exp(np.clip(z - z_max, -60.0, 0.0))
    return e / np.sum(e, axis=-1, keepdims=True)


def _normalize_rows(X: np.ndarray) -> np.ndarray:
    """L2-normalize rows to unit length in float32."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[:, None]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, np.float32(1e-8))


def diagnose_representation(
    phi: np.ndarray,
    m0: np.ndarray,
    metric: str = "cosine",
    max_cosine_samples: int = 512,
) -> dict[str, Any]:
    """Exploratory geometric diagnostic for a frozen representation ``(phi, m0)``.

    Heuristically measures whether ``phi(x)`` preserves variance and effective rank
    *orthogonal* to the frozen decision axis ``m0(x)`` (not a validated law; see
    ``docs/standards-and-gaps.md`` and ``review/reviewer-reply.md``), controlling for
    output dimension ``C`` via projection onto ``phi_perp = (I - P_{m0}) phi``:
      - ``participation_ratio``: Effective rank ``PR(phi) = (sum lambda_k)^2 / sum lambda_k^2``.
      - ``orthogonal_pr``: Effective rank ``PR(phi_perp)`` of the residual subspace orthogonal
        to ``m0`` (invariant to the raw ``C``-dimensional class-mean span).
      - ``r2_phi_from_m0``: Raw fraction of ``phi`` variance linearly explained by ``m0``.
      - ``orthogonal_var_frac``: Raw orthogonal variance fraction ``1 - R^2(m0 -> phi)``.
      - ``adj_orthogonal_var_frac``: Degrees-of-freedom-adjusted orthogonal variance fraction
        ``1 - R^2_adj(m0 -> phi)``, removing mechanical variance absorption ``rank(m0)/(n-1)``.
      - ``r2_m0_from_phi``: Linear predictability of ``m0`` from ``phi`` (ridge-regularized).
      - ``mean_pairwise_cosine`` / ``std_pairwise_cosine``: Anisotropy / prompt dominance
        on L2-normalized embeddings (high mean ``>= 0.90`` with tiny std ``< 0.05`` indicates
        prompt-dominated collapse such as mean-pooled decoder prompts).
      - ``layer_score``: Unsupervised a priori suitability score for U-RMA layer selection.

    Returns a dictionary including ``regime`` in ``{"uncollapsed", "collapsed",
    "prompt_dominated"}`` and an actionable ``recommendation``.
    """
    X = np.asarray(phi, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    M = np.asarray(m0, dtype=np.float64)
    if M.ndim == 1:
        M = M[:, None]
    n, d = X.shape
    if n < 3:
        raise ValueError(f"diagnose_representation requires at least 3 samples, got {n}")
    if M.shape[0] != n:
        raise ValueError(f"Mismatched sample counts: phi has {n}, m0 has {M.shape[0]}")

    X_eval = _normalize_rows(X).astype(np.float64) if metric == "cosine" else X
    Xc = X_eval - np.mean(X_eval, axis=0, keepdims=True)
    Mc = M - np.mean(M, axis=0, keepdims=True)

    # 1) Participation-ratio effective rank PR(phi) from singular values of centered phi
    s = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
    eig = s * s
    eig_sum = float(np.sum(eig))
    eig_sq_sum = float(np.sum(eig * eig))
    pr = float((eig_sum * eig_sum) / max(eig_sq_sum, 1e-18)) if eig_sum > 1e-15 else 0.0

    # 2) Project phi orthogonal to span(m0): phi_perp = Xc - X_hat(Mc)
    #    Solve min_B ||Mc B - Xc||_F^2 + reg * ||B||_F^2 via small (C x C) normal equations
    c_dim = Mc.shape[1]
    s_m = np.linalg.svd(Mc, full_matrices=False, compute_uv=False)
    m_tol = 1e-6 * float(s_m[0]) if len(s_m) > 0 and s_m[0] > 0.0 else 0.0
    m_rank = int(np.sum(s_m > m_tol)) if m_tol > 0.0 else 0
    m_rank_eff = min(m_rank, max(n - 2, 0))

    reg_m = 1e-6 * max(float(np.sum(Mc * Mc)) / max(c_dim, 1), 1e-12)
    gram_m = Mc.T @ Mc + reg_m * np.eye(c_dim, dtype=np.float64)
    B_m2x = np.linalg.solve(gram_m, Mc.T @ Xc)
    X_hat = Mc @ B_m2x
    X_perp = Xc - X_hat
    ss_tot_x = max(float(np.sum(Xc * Xc)), 1e-18)
    ss_res_x = float(np.sum(X_perp * X_perp))
    r2_phi_from_m0 = float(np.clip(1.0 - ss_res_x / ss_tot_x, 0.0, 1.0))
    orthogonal_var_frac = float(np.clip(ss_res_x / ss_tot_x, 0.0, 1.0))

    # Degrees-of-freedom-adjusted orthogonal variance fraction: removes mechanical C/(n-1) bias
    dof_denom = max(n - 1 - m_rank_eff, 1)
    adj_orthogonal_var_frac = float(
        np.clip((ss_res_x / dof_denom) / (ss_tot_x / max(n - 1, 1)), 0.0, 1.0)
    )
    adj_r2_phi_from_m0 = float(np.clip(1.0 - adj_orthogonal_var_frac, 0.0, 1.0))

    # Effective rank PR(phi_perp) of the orthogonal residual subspace
    s_perp = np.linalg.svd(X_perp, full_matrices=False, compute_uv=False)
    eig_perp = s_perp * s_perp
    eig_perp_sum = float(np.sum(eig_perp))
    eig_perp_sq = float(np.sum(eig_perp * eig_perp))
    orthogonal_pr = (
        float((eig_perp_sum * eig_perp_sum) / max(eig_perp_sq, 1e-18))
        if eig_perp_sum > 1e-15
        else 0.0
    )

    # 3) R^2(phi -> m0): ridge-regularized linear predictability of m0 from phi
    ss_tot_m = max(float(np.sum(Mc * Mc)), 1e-18)
    reg_x = 1e-3 * max(ss_tot_x / max(min(n, d), 1), 1e-12)
    if n >= d:
        gram_x = Xc.T @ Xc + reg_x * np.eye(d, dtype=np.float64)
        M_hat = Xc @ np.linalg.solve(gram_x, Xc.T @ Mc)
    else:
        gram_n = Xc @ Xc.T + reg_x * np.eye(n, dtype=np.float64)
        M_hat = (Xc @ Xc.T) @ np.linalg.solve(gram_n, Mc)
    ss_res_m = float(np.sum((Mc - M_hat) ** 2))
    r2_m0_from_phi = float(np.clip(1.0 - ss_res_m / ss_tot_m, 0.0, 1.0))

    # 4) Pairwise cosine spread (deterministic strided subsample for O(1) cost)
    mean_cos = float("nan")
    std_cos = float("nan")
    if metric == "cosine":
        if n > max_cosine_samples:
            step = max(n // max_cosine_samples, 1)
            Xu = X_eval[::step][:max_cosine_samples]
        else:
            Xu = X_eval
        G = Xu @ Xu.T
        iu = np.triu_indices(G.shape[0], k=1)
        off = G[iu]
        mean_cos = float(np.mean(off))
        std_cos = float(np.std(off))

    # 5) Unsupervised a priori suitability score for layer selection
    if metric == "cosine" and math.isfinite(mean_cos):
        cone_factor = float(np.clip((1.0 - max(mean_cos, 0.0)) / 0.10, 0.05, 1.0))
    else:
        cone_factor = 1.0
    layer_score = float(
        adj_orthogonal_var_frac
        * math.log1p(max(orthogonal_pr, 0.0))
        * (0.25 + 0.75 * r2_m0_from_phi)
        * cone_factor
    )

    # 6) Heuristic regime classification (exploratory; not a validated law)
    #    Controls for output dimension C: high-C uncollapsed representations retain large
    #    adj_orthogonal_var_frac & orthogonal_pr even when raw R^2(m0->phi) is elevated.
    is_collapsed = (
        adj_orthogonal_var_frac < 0.15
        or (adj_orthogonal_var_frac < 0.45 and pr < 5.0)
        or (orthogonal_pr < 3.0 and pr < 5.0)
    )
    if is_collapsed:
        regime = "collapsed"
        recommendation = (
            "Representation is collapsed onto the frozen decision axis m0 "
            "(low adjusted orthogonal variance or low orthogonal PR). Tap an upstream "
            "pre-pooler hidden layer or concatenate orthogonal raw/structured input features."
        )
    elif metric == "cosine" and mean_cos >= 0.90 and std_cos < 0.05:
        regime = "prompt_dominated"
        recommendation = (
            "Embeddings are tightly clustered in a narrow cosine cone (high mean cosine, "
            "tiny spread). Switch from mean-pooling to last-token / content-token pooling "
            "or apply causal source-mean centering."
        )
    else:
        regime = "uncollapsed"
        recommendation = (
            "Representation preserves high-rank orthogonal variance beyond m0; suitable for "
            "full 3-scale linear + localized Pseudo-Huber IRLS residual adaptation."
        )

    return {
        "n_samples": int(n),
        "dim": int(d),
        "n_outputs": int(c_dim),
        "m0_rank": int(m_rank),
        "metric": metric,
        "participation_ratio": pr,
        "orthogonal_pr": orthogonal_pr,
        "r2_phi_from_m0": r2_phi_from_m0,
        "adj_r2_phi_from_m0": adj_r2_phi_from_m0,
        "orthogonal_var_frac": orthogonal_var_frac,
        "adj_orthogonal_var_frac": adj_orthogonal_var_frac,
        "r2_m0_from_phi": r2_m0_from_phi,
        "mean_pairwise_cosine": mean_cos,
        "std_pairwise_cosine": std_cos,
        "layer_score": layer_score,
        "regime": regime,
        "recommendation": recommendation,
    }


def auto_select_layer(
    layer_phis: dict[str, np.ndarray],
    m0: np.ndarray,
    metric: str = "cosine",
    max_cosine_samples: int = 512,
) -> dict[str, Any]:
    """Automatically rank candidate representation layers for U-RMA without drift labels.

    Evaluates each candidate ``phi`` in ``layer_phis`` against the frozen base logits ``m0``
    using ``diagnose_representation``, prioritizes ``uncollapsed`` layers over
    ``prompt_dominated`` and ``collapsed`` layers, and ranks within each regime by
    ``layer_score = adj_orthogonal_var_frac * log(1 + orthogonal_pr) * (0.25 + 0.75 * r2_m0_from_phi) * cone_factor``.

    Parameters
    ----------
    layer_phis:
        Mapping from layer name (e.g. ``{"pooler": ..., "layer_-1": ..., "layer_-4": ...}``)
        to embedding matrix ``(n_samples, d_layer)``.
    m0:
        Frozen base model logits/margins ``(n_samples,)`` or ``(n_samples, C)``.
    metric:
        Geometry metric passed to ``diagnose_representation`` (``"cosine"`` or ``"euclidean"``).
    max_cosine_samples:
        Subsample cap for pairwise cosine spread estimation.

    Returns
    -------
    dict with keys:
        - ``best_layer``: Name of the top-ranked layer.
        - ``best_regime``: Regime of the top-ranked layer.
        - ``ranking``: List of ``(layer_name, layer_score, regime)`` sorted best-first.
        - ``diagnostics``: Per-layer output dictionary from ``diagnose_representation``.
    """
    if not layer_phis:
        raise ValueError("layer_phis must be a non-empty dict mapping layer names to arrays.")

    regime_priority = {"uncollapsed": 2, "prompt_dominated": 1, "collapsed": 0}
    diagnostics: dict[str, dict[str, Any]] = {}
    for name, phi in layer_phis.items():
        diagnostics[name] = diagnose_representation(
            phi, m0, metric=metric, max_cosine_samples=max_cosine_samples
        )

    ranked_names = sorted(
        diagnostics.keys(),
        key=lambda k: (
            regime_priority.get(diagnostics[k]["regime"], 0),
            diagnostics[k]["layer_score"],
        ),
        reverse=True,
    )
    best = ranked_names[0]
    return {
        "best_layer": best,
        "best_regime": diagnostics[best]["regime"],
        "ranking": [
            (k, round(float(diagnostics[k]["layer_score"]), 5), diagnostics[k]["regime"])
            for k in ranked_names
        ],
        "diagnostics": diagnostics,
    }



def _fit_linear_residual_binary(
    phi_ref: np.ndarray,
    phi_sq_ref: np.ndarray,
    m0_ref: np.ndarray,
    y_ref: np.ndarray,
    t_ref: np.ndarray,
    half_life: float = 500.0,
    lam_w: float = 2.5,
    lam_a: float = 2.0,
    lam_b: float = 0.5,
    init_state: tuple[np.ndarray, float, float] | None = None,
    n_newton: int = 1,
    n_cg: int = 5,
) -> tuple[np.ndarray, float, float]:
    """Recency-weighted Ridge-Logistic linear semantic residual anchored at frozen ``m0``.

    Minimizes the strictly convex objective over ``(w, a, b)``:
        sum_i wt_i * BCE(y_i, a * m0_i + b + w^T phi_i)
        + 0.5 * lam_w * ||w||^2 + 0.5 * lam_a * (a - 1)^2 + 0.5 * lam_b * b^2

    Uses Jacobi-preconditioned Newton-CG in pure NumPy. Warm-starting from the previous
    batch converges in 1 Newton step; passing ``init_state=None`` with ``n_newton=5``
    refits strictly from scratch for exact ``evict(sample_ids)`` unlearning.
    """
    n, d = phi_ref.shape
    if n < 20:
        return np.zeros(d, dtype=np.float32), 1.0, 0.0

    decay = math.log(2.0) / max(half_life, 1.0)
    t_now = float(np.max(t_ref))
    wt = np.exp(-decay * np.maximum(t_now - t_ref, 0.0)).astype(np.float64)
    if float(wt.sum()) < 1e-9:
        return np.zeros(d, dtype=np.float32), 1.0, 0.0

    X = np.asarray(phi_ref, dtype=np.float32)
    X2 = np.asarray(phi_sq_ref, dtype=np.float32)
    m0 = np.asarray(m0_ref, dtype=np.float64)
    y = np.asarray(y_ref, dtype=np.float64)

    if init_state is None:
        w = np.zeros(d, dtype=np.float64)
        a = 1.0
        b = 0.0
    else:
        w = np.asarray(init_state[0], dtype=np.float64).copy()
        a = float(init_state[1])
        b = float(init_state[2])

    for _ in range(n_newton):
        z = (X @ w.astype(np.float32)).astype(np.float64) + a * m0 + b
        p = sigmoid(z)
        diff = wt * (p - y)
        s = np.maximum(wt * p * (1.0 - p), 1e-8)

        gw = (X.T @ diff.astype(np.float32)).astype(np.float64) + lam_w * w
        ga = float(np.dot(diff, m0)) + lam_a * (a - 1.0)
        gb = float(np.sum(diff)) + lam_b * b
        if float(np.dot(gw, gw)) + ga * ga + gb * gb < 1e-10:
            break

        s32 = s.astype(np.float32)
        inv_dw = 1.0 / np.maximum((s32 @ X2).astype(np.float64) + lam_w, 1e-8)
        inv_da = 1.0 / max(float(np.dot(s, m0 * m0)) + lam_a, 1e-8)
        inv_db = 1.0 / max(float(np.sum(s)) + lam_b, 1e-8)

        dw = np.zeros(d, dtype=np.float64)
        da = 0.0
        db = 0.0
        rw, ra, rb = -gw, -ga, -gb
        zw, za, zb = rw * inv_dw, ra * inv_da, rb * inv_db
        pw, pa, pb = zw.copy(), za, zb
        rz_old = float(np.dot(rw, zw) + ra * za + rb * zb)

        for _ in range(n_cg):
            if rz_old < 1e-12:
                break
            u = (X @ pw.astype(np.float32)).astype(np.float64) + pa * m0 + pb
            su = s * u
            hpw = (X.T @ su.astype(np.float32)).astype(np.float64) + lam_w * pw
            hpa = float(np.dot(su, m0)) + lam_a * pa
            hpb = float(np.sum(su)) + lam_b * pb
            pHp = float(np.dot(pw, hpw) + pa * hpa + pb * hpb)
            if pHp <= 1e-12:
                break
            alpha = rz_old / pHp
            dw += alpha * pw
            da += alpha * pa
            db += alpha * pb
            rw -= alpha * hpw
            ra -= alpha * hpa
            rb -= alpha * hpb
            zw, za, zb = rw * inv_dw, ra * inv_da, rb * inv_db
            rz_new = float(np.dot(rw, zw) + ra * za + rb * zb)
            beta = rz_new / max(rz_old, 1e-15)
            pw = zw + beta * pw
            pa = za + beta * pa
            pb = zb + beta * pb
            rz_old = rz_new

        step_norm = math.sqrt(float(np.dot(dw, dw)) + da * da + db * db)
        scale = min(1.0, 3.0 / max(step_norm, 1e-12))
        w = w + scale * dw
        a = float(np.clip(a + scale * da, 0.1, 4.0))
        b = float(np.clip(b + scale * db, -6.0, 6.0))

    return w.astype(np.float32), a, b


def _fit_linear_residual_multiclass(
    phi_ref: np.ndarray,
    phi_sq_ref: np.ndarray,
    m0_ref: np.ndarray,
    y_ref: np.ndarray,
    t_ref: np.ndarray,
    n_classes: int,
    half_life: float = 500.0,
    lam_w: float = 2.5,
    lam_a: float = 2.0,
    lam_b: float = 0.5,
    init_state: tuple[np.ndarray, float, np.ndarray] | None = None,
    n_newton: int = 1,
    n_cg: int = 5,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Recency-weighted Ridge-Softmax linear semantic residual anchored at frozen ``m0``.

    Minimizes the strictly convex objective over ``(W in R^{d x C}, a in R, b in R^C)``:
        sum_i wt_i * CE(y_i, a * m0_i + b + phi_i^T W)
        + 0.5 * lam_w * ||W||_F^2 + 0.5 * lam_a * (a - 1)^2 + 0.5 * lam_b * ||b||_2^2

    Solved via pure-NumPy BLAS Jacobi-preconditioned Newton-CG with exact full softmax
    Fisher-Hessian-vector products ``(diag(p) - p p^T) u`` and active recency pruning.
    """
    n, d = phi_ref.shape
    C = int(n_classes)
    if n < 20:
        return np.zeros((d, C), dtype=np.float32), 1.0, np.zeros(C, dtype=np.float64)

    decay = math.log(2.0) / max(half_life, 1.0)
    t_now = float(np.max(t_ref))
    wt = np.exp(-decay * np.maximum(t_now - t_ref, 0.0)).astype(np.float64)
    w_max = float(np.max(wt))
    if w_max <= 1e-15 or float(wt.sum()) < 1e-9:
        return np.zeros((d, C), dtype=np.float32), 1.0, np.zeros(C, dtype=np.float64)

    active = wt >= (1e-6 * w_max)
    if int(np.sum(active)) >= 20:
        wt = wt[active]
        X = np.asarray(phi_ref[active], dtype=np.float32)
        X2 = np.asarray(phi_sq_ref[active], dtype=np.float32)
        m0 = np.asarray(m0_ref[active], dtype=np.float64)
        y_int = np.asarray(y_ref[active], dtype=np.int64)
    else:
        X = np.asarray(phi_ref, dtype=np.float32)
        X2 = np.asarray(phi_sq_ref, dtype=np.float32)
        m0 = np.asarray(m0_ref, dtype=np.float64)
        y_int = np.asarray(y_ref, dtype=np.int64)

    n_act = X.shape[0]
    row_ar = np.arange(n_act)

    if init_state is None:
        W = np.zeros((d, C), dtype=np.float64)
        a = 1.0
        b = np.zeros(C, dtype=np.float64)
    else:
        W = np.asarray(init_state[0], dtype=np.float64).copy()
        a = float(init_state[1])
        b = np.asarray(init_state[2], dtype=np.float64).copy()

    for _ in range(n_newton):
        Z = (X @ W.astype(np.float32)).astype(np.float64) + a * m0 + b[None, :]
        P = _softmax(Z)
        Diff = P.copy()
        Diff[row_ar, y_int] -= 1.0
        Diff *= wt[:, None]

        gW = (X.T @ Diff.astype(np.float32)).astype(np.float64) + lam_w * W
        ga = float(np.sum(Diff * m0)) + lam_a * (a - 1.0)
        gb = np.sum(Diff, axis=0) + lam_b * b
        if float(np.sum(gW * gW)) + ga * ga + float(np.dot(gb, gb)) < 1e-10:
            break

        # Exact diagonal Jacobi preconditioner
        Dp = wt[:, None] * np.maximum(P * (1.0 - P), 1e-8)
        inv_dW = 1.0 / np.maximum((X2.T @ Dp.astype(np.float32)).astype(np.float64) + lam_w, 1e-8)
        Em = np.sum(P * m0, axis=1)
        Em2 = np.sum(P * (m0 * m0), axis=1)
        var_m = np.maximum(Em2 - Em * Em, 1e-8)
        inv_da = 1.0 / max(float(np.sum(wt * var_m)) + lam_a, 1e-8)
        inv_db = 1.0 / np.maximum(np.sum(Dp, axis=0) + lam_b, 1e-8)

        dW = np.zeros((d, C), dtype=np.float64)
        da = 0.0
        db = np.zeros(C, dtype=np.float64)
        rW, ra, rb = -gW, -ga, -gb
        zW, za, zb = rW * inv_dW, ra * inv_da, rb * inv_db
        pW, pa, pb = zW.copy(), za, zb.copy()
        rz_old = float(np.sum(rW * zW) + ra * za + np.dot(rb, zb))

        for _ in range(n_cg):
            if rz_old < 1e-12:
                break
            U = (X @ pW.astype(np.float32)).astype(np.float64) + pa * m0 + pb[None, :]
            Pu = np.sum(P * U, axis=1, keepdims=True)
            SU = wt[:, None] * (P * (U - Pu))
            HpW = (X.T @ SU.astype(np.float32)).astype(np.float64) + lam_w * pW
            Hpa = float(np.sum(SU * m0)) + lam_a * pa
            Hpb = np.sum(SU, axis=0) + lam_b * pb
            pHp = float(np.sum(pW * HpW) + pa * Hpa + np.dot(pb, Hpb))
            if pHp <= 1e-12:
                break
            alpha = rz_old / pHp
            dW += alpha * pW
            da += alpha * pa
            db += alpha * pb
            rW -= alpha * HpW
            ra -= alpha * Hpa
            rb -= alpha * Hpb
            zW, za, zb = rW * inv_dW, ra * inv_da, rb * inv_db
            rz_new = float(np.sum(rW * zW) + ra * za + np.dot(rb, zb))
            beta = rz_new / max(rz_old, 1e-15)
            pW = zW + beta * pW
            pa = za + beta * pa
            pb = zb + beta * pb
            rz_old = rz_new

        step_norm = math.sqrt(float(np.sum(dW * dW)) + da * da + float(np.dot(db, db)))
        max_step = 3.0 * math.sqrt(float(C))
        scale = min(1.0, max_step / max(step_norm, 1e-12))
        W = W + scale * dW
        W -= np.mean(W, axis=1, keepdims=True)
        a = float(np.clip(a + scale * da, 0.1, 4.0))
        b = np.clip(b + scale * db, -6.0, 6.0)
        b -= float(np.mean(b))

    return W.astype(np.float32), a, b


def _fit_linear_residual_regression(
    phi_ref: np.ndarray,
    phi_sq_ref: np.ndarray,
    m0_ref: np.ndarray,
    y_ref: np.ndarray,
    t_ref: np.ndarray,
    half_life: float = 500.0,
    lam_w: float = 2.5,
    lam_a: float = 2.0,
    lam_b: float = 0.5,
    init_state: tuple[np.ndarray, float, float] | None = None,
    n_cg: int = 12,
) -> tuple[np.ndarray, float, float]:
    """Recency-weighted Ridge linear semantic residual for scalar regression anchored at ``m0``.

    Minimizes the strictly convex quadratic objective over ``(w, a, b)``:
        0.5 * sum_i wt_i * (a * m0_i + b + w^T phi_i - y_i)^2
        + 0.5 * lam_w * ||w||^2 + 0.5 * lam_a * (a - 1)^2 + 0.5 * lam_b * b^2
    """
    n, d = phi_ref.shape
    if n < 20:
        return np.zeros(d, dtype=np.float32), 1.0, 0.0

    decay = math.log(2.0) / max(half_life, 1.0)
    t_now = float(np.max(t_ref))
    wt = np.exp(-decay * np.maximum(t_now - t_ref, 0.0)).astype(np.float64)
    w_max = float(np.max(wt))
    if w_max <= 1e-15 or float(wt.sum()) < 1e-9:
        return np.zeros(d, dtype=np.float32), 1.0, 0.0

    X = np.asarray(phi_ref, dtype=np.float32)
    X2 = np.asarray(phi_sq_ref, dtype=np.float32)
    m0 = np.asarray(m0_ref, dtype=np.float64)
    y = np.asarray(y_ref, dtype=np.float64)

    if init_state is None:
        w = np.zeros(d, dtype=np.float64)
        a = 1.0
        b = 0.0
    else:
        w = np.asarray(init_state[0], dtype=np.float64).copy()
        a = float(init_state[1])
        b = float(init_state[2])

    pred = (X @ w.astype(np.float32)).astype(np.float64) + a * m0 + b
    diff = wt * (pred - y)
    gw = (X.T @ diff.astype(np.float32)).astype(np.float64) + lam_w * w
    ga = float(np.dot(diff, m0)) + lam_a * (a - 1.0)
    gb = float(np.sum(diff)) + lam_b * b
    if float(np.dot(gw, gw)) + ga * ga + gb * gb < 1e-12:
        return w.astype(np.float32), a, b

    wt32 = wt.astype(np.float32)
    inv_dw = 1.0 / np.maximum((wt32 @ X2).astype(np.float64) + lam_w, 1e-8)
    inv_da = 1.0 / max(float(np.dot(wt, m0 * m0)) + lam_a, 1e-8)
    inv_db = 1.0 / max(float(np.sum(wt)) + lam_b, 1e-8)

    dw = np.zeros(d, dtype=np.float64)
    da = 0.0
    db = 0.0
    rw, ra, rb = -gw, -ga, -gb
    zw, za, zb = rw * inv_dw, ra * inv_da, rb * inv_db
    pw, pa, pb = zw.copy(), za, zb
    rz_old = float(np.dot(rw, zw) + ra * za + rb * zb)

    for _ in range(n_cg):
        if rz_old < 1e-14:
            break
        u = (X @ pw.astype(np.float32)).astype(np.float64) + pa * m0 + pb
        su = wt * u
        hpw = (X.T @ su.astype(np.float32)).astype(np.float64) + lam_w * pw
        hpa = float(np.dot(su, m0)) + lam_a * pa
        hpb = float(np.sum(su)) + lam_b * pb
        pHp = float(np.dot(pw, hpw) + pa * hpa + pb * hpb)
        if pHp <= 1e-14:
            break
        alpha = rz_old / pHp
        dw += alpha * pw
        da += alpha * pa
        db += alpha * pb
        rw -= alpha * hpw
        ra -= alpha * hpa
        rb -= alpha * hpb
        zw, za, zb = rw * inv_dw, ra * inv_da, rb * inv_db
        rz_new = float(np.dot(rw, zw) + ra * za + rb * zb)
        beta = rz_new / max(rz_old, 1e-18)
        pw = zw + beta * pw
        pa = za + beta * pa
        pb = zb + beta * pb
        rz_old = rz_new

    w = w + dw
    a = float(np.clip(a + da, 0.1, 4.0))
    b = float(b + db)
    return w.astype(np.float32), a, b


def _exact_topk_cosine(
    Q: np.ndarray,
    Ref: np.ndarray,
    k: int = 64,
    bs: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched exact top-k cosine similarity retrieval for unit-normalized matrices."""
    nq, nref = Q.shape[0], Ref.shape[0]
    kk = min(k, nref)
    idx_out = np.empty((nq, kk), dtype=np.int32)
    sim_out = np.empty((nq, kk), dtype=np.float32)
    for s in range(0, nq, bs):
        e = min(s + bs, nq)
        m = e - s
        S = Q[s:e] @ Ref.T  # (m, nref)
        if kk >= nref:
            cands = np.broadcast_to(np.arange(nref, dtype=np.int32)[None, :], (m, nref))
        else:
            cands = np.argpartition(-S, kk - 1, axis=1)[:, :kk].astype(np.int32)
        rows = np.arange(m)[:, None]
        idx_out[s:e] = cands
        sim_out[s:e] = S[rows, cands].astype(np.float32)
    return idx_out, sim_out


def _exact_topk_euclidean(
    Q: np.ndarray,
    Ref: np.ndarray,
    k: int = 64,
    bs: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched exact top-k dimension-normalized squared Euclidean distance retrieval."""
    nq, nref = Q.shape[0], Ref.shape[0]
    kk = min(k, nref)
    dim = max(Q.shape[1], 1)
    sq_ref = np.sum(Ref * Ref, axis=1)
    idx_out = np.empty((nq, kk), dtype=np.int32)
    d2_out = np.empty((nq, kk), dtype=np.float32)
    for s in range(0, nq, bs):
        e = min(s + bs, nq)
        m = e - s
        Qb = Q[s:e]
        sq_q = np.sum(Qb * Qb, axis=1)
        D2 = np.maximum(sq_q[:, None] + sq_ref[None, :] - 2.0 * (Qb @ Ref.T), 0.0) / dim
        if kk >= nref:
            cands = np.broadcast_to(np.arange(nref, dtype=np.int32)[None, :], (m, nref))
        else:
            cands = np.argpartition(D2, kk - 1, axis=1)[:, :kk].astype(np.int32)
        rows = np.arange(m)[:, None]
        idx_out[s:e] = cands
        d2_out[s:e] = D2[rows, cands].astype(np.float32)
    return idx_out, d2_out


def exact_multiclass_irls_step(
    W: np.ndarray,
    y_nb: np.ndarray,
    m_nb: np.ndarray,
    n_classes: int,
    lam: float = 1.0,
    n_iter: int = 5,
    clip_r: float = 9.0,
    tau: float = 1.5,
    batch_size: int = 256,
) -> np.ndarray:
    """Vectorized damped exact multiclass local-likelihood IRLS with Pseudo-Huber prior.

    Solves for each query ``q`` over class-residual vector ``r in R^C``:
        min_r  sum_i W_{qi} * CE(y_{qi}, m_{qi} + r)
               + sum_c lam * tau^2 * (sqrt(1 + (r_c / tau)^2) - 1)
        subject to  mean(r) = 0  (gauge invariance of softmax).

    Uses BLAS matmul reductions and diagonal Fisher-Newton updates in mini-batches so
    memory stays bounded even when ``n_classes >= 100`` (e.g. CIFAR-100 / Office-Home).
    """
    nq = W.shape[0]
    C = int(n_classes)
    r_out = np.zeros((nq, C), dtype=np.float64)
    inv_t2 = 1.0 / max(tau * tau, 1e-6)

    for s in range(0, nq, batch_size):
        e = min(s + batch_size, nq)
        m = e - s
        Wb = W[s:e]  # (m, k)
        yb = y_nb[s:e]  # (m, k) int
        mb = m_nb[s:e]  # (m, k, C)

        # Weighted empirical class counts per query: Wy[q, c] = sum_{i: y_qi == c} W_qi
        Wy = np.zeros((m, C), dtype=np.float64)
        rows = np.broadcast_to(np.arange(m)[:, None], Wb.shape)
        np.add.at(Wy, (rows, yb), Wb)

        r = np.zeros((m, C), dtype=np.float64)
        Wb_3d = Wb[:, None, :]
        for _ in range(n_iter):
            z = mb + r[:, None, :]  # (m, k, C)
            z -= np.max(z, axis=-1, keepdims=True)
            exp_z = np.exp(np.clip(z, -60.0, 0.0))
            p = exp_z / np.sum(exp_z, axis=-1, keepdims=True)  # (m, k, C)

            # Weighted expected probabilities & diagonal Fisher info via BLAS matmul
            Wp = np.matmul(Wb_3d, p)[:, 0, :]
            Wh = np.matmul(Wb_3d, np.maximum(p * (1.0 - p), 1e-4))[:, 0, :]

            sv = np.sqrt(1.0 + (r * r) * inv_t2)
            g_prior = lam * r / sv
            h_prior = lam / (sv * sv * sv)

            g = (Wy - Wp) - g_prior
            h = Wh + h_prior + 1e-4
            step = np.clip(g / h, -3.0, 3.0)
            r = np.clip(r + step, -clip_r, clip_r)
            r -= np.mean(r, axis=-1, keepdims=True)
        r_out[s:e] = r
    return r_out


def _fit_global_recal_multiclass(
    m0: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    half_life: float,
    n_classes: int,
    init_a: float = 1.0,
    init_b: np.ndarray | None = None,
    l2_a: float = 1e-2,
    l2_b: float = 1e-2,
    fit_bias: bool = True,
    max_iter: int = 80,
) -> tuple[float, np.ndarray]:
    """Recency-weighted online temperature (+ optional class-bias) recalibration ``a * m0 + b``."""
    C = int(n_classes)
    if not fit_bias or init_b is None:
        b = np.zeros(C, dtype=np.float64)
    else:
        b = np.asarray(init_b, dtype=np.float64).copy()
    if len(y) < 20:
        return 1.0, np.zeros(C, dtype=np.float64)

    decay = math.log(2.0) / max(half_life, 1.0)
    t_now = float(np.max(t))
    w = np.exp(-decay * np.maximum(t_now - t, 0.0)).astype(np.float64)
    w_max = float(np.max(w))
    if w_max <= 1e-15:
        return 1.0, np.zeros(C, dtype=np.float64)

    # Restrict softmax passes to active recency support (saves 4x-10x work on long buffers)
    active = w >= (1e-6 * w_max)
    if int(np.sum(active)) >= 20:
        w = w[active]
        m0_a = m0[active]
        y_int = np.asarray(y[active], dtype=np.int64)
    else:
        m0_a = m0
        y_int = np.asarray(y, dtype=np.int64)

    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return 1.0, np.zeros(C, dtype=np.float64)
    w /= w_sum

    a = float(init_a)
    m0_true = m0_a[np.arange(len(y_int)), y_int]

    if not fit_bias:
        # Fast 1D temperature scaling only (avoids overfitting & O(W*C) cost when C > 20)
        for _ in range(min(max_iter, 25)):
            p = _softmax(a * m0_a)
            Em = np.sum(p * m0_a, axis=1)
            Em2 = np.sum(p * (m0_a * m0_a), axis=1)
            var_m = np.maximum(Em2 - Em * Em, 1e-6)
            ga = float(np.sum(w * (Em - m0_true))) + l2_a * (a - 1.0)
            ha = float(np.sum(w * var_m)) + l2_a + 1e-5
            da = float(np.clip(ga / ha, -0.5, 0.5))
            a_new = float(np.clip(a - da, 0.1, 4.0))
            if abs(a_new - a) < 1e-11:
                a = a_new
                break
            a = a_new
        return a, np.zeros(C, dtype=np.float64)

    # Precompute weighted empirical label frequencies
    wy = np.zeros(C, dtype=np.float64)
    np.add.at(wy, y_int, w)

    for _ in range(max_iter):
        z = a * m0_a + b[None, :]
        p = _softmax(z)

        # 1) Diagonal Newton step on class bias b
        wp = w @ p  # (C,)
        wh = w @ np.maximum(p * (1.0 - p), 1e-5)  # (C,)
        gb = (wp - wy) + l2_b * b
        hb = wh + l2_b + 1e-5
        db = np.clip(gb / hb, -1.5, 1.5)
        b_new = np.clip(b - db, -6.0, 6.0)
        b_new -= float(np.mean(b_new))
        diff_b = float(np.max(np.abs(b_new - b)))
        b = b_new

        # 2) Scalar Newton step on temperature scale a
        z = a * m0_a + b[None, :]
        p = _softmax(z)
        Em = np.sum(p * m0_a, axis=1)
        Em2 = np.sum(p * (m0_a * m0_a), axis=1)
        var_m = np.maximum(Em2 - Em * Em, 1e-6)
        ga = float(np.sum(w * (Em - m0_true))) + l2_a * (a - 1.0)
        ha = float(np.sum(w * var_m)) + l2_a + 1e-5
        da = float(np.clip(ga / ha, -0.5, 0.5))
        a_new = float(np.clip(a - da, 0.1, 4.0))
        diff_a = abs(a_new - a)
        a = a_new

        if diff_a + diff_b < 1e-11:
            break

    return a, b


class RepresentationAdapter:
    """Universal Residual Memory Adapter for ANY frozen pretrained model ``(phi(x), m0(x))``.

    Parameters
    ----------
    task : {"binary", "multiclass", "regression"}, default="multiclass"
        Prediction task.
    n_classes : int, optional
        Number of classes when ``task="multiclass"``. Inferred from ``m0.shape[1]`` on
        first call if omitted.
    metric : {"cosine", "euclidean"}, default="cosine"
        Similarity geometry in representation space ``phi``.
        Use ``"cosine"`` for neural/VLM/LLM embeddings (L2-normalized internally) and
        ``"euclidean"`` for tabular features or unnormalized spaces where norm matters.
    window_size : int, default=5000
        Maximum number of recent labeled observations kept in sliding memory.
    k_neighbors : int, default=64
        Number of top representation-space neighbors retrieved per query.
    n_irls : int, default=5
        Number of vectorized Pseudo-Huber IRLS iterations (binary & multiclass).
    meta_eta : float, optional
        Fixed tempering learning rate for Discounted Fixed-Share aggregation.
        Defaults to ``0.45`` when linear residual experts are enabled, else ``0.15``.
    meta_forgetting : float, optional
        Per-sample exponential discounting factor in meta-weight updates.
        Defaults to ``0.9985`` when linear residual experts are enabled, else ``0.996``.
    fixed_share_rate : float, optional
        Per-sample Fixed-Share switching hazard (batch-size invariant).
        Defaults to ``2e-4`` when linear residual experts are enabled, else ``1e-4``.
    min_mem_size : int, default=16
        Minimum stored rows before activating local/global adaptation (falls back to
        frozen base before reaching ``min_mem_size``).
    ood_cosine_floor : float, default=0.20
        For ``metric="cosine"``, queries whose maximum neighbor cosine similarity falls
        below this floor have local residuals smoothly damped toward zero.
    max_global_bias_classes : int, default=20
        For ``task="multiclass"``, global recalibration fits per-class bias terms only
        when ``n_classes <= max_global_bias_classes``; for larger ``C`` (e.g. 65/100) it
        uses fast 1D temperature scaling.
    enable_lag_tempering : bool, default=True
        Apply MacKay Bayesian predictive tempering when query timestamps lag behind the
        latest observed label timestamp under active drift (exact no-op at zero lag or
        zero drift).
    experts : tuple of UniversalExpertSpec, optional
        Custom multi-horizon expert bank; defaults to ``UNIVERSAL_3SCALE_EXPERTS`` when
        ``include_linear_residual=True`` else ``UNIVERSAL_DEFAULT_EXPERTS``.
    include_linear_residual : bool, default=False
        When ``True``, enables the 3-scale hierarchy
        (Frozen -> Global -> Frozen-Anchored Linear Semantic Residual -> Local IRLS)
        across ``"binary"``, ``"multiclass"``, and ``"regression"`` tasks using
        ``UNIVERSAL_3SCALE_EXPERTS``.
    """

    def __init__(
        self,
        task: str = "multiclass",
        n_classes: int | None = None,
        metric: str = "cosine",
        window_size: int = 5000,
        k_neighbors: int = 64,
        n_irls: int = 5,
        meta_eta: float | None = None,
        meta_forgetting: float | None = None,
        fixed_share_rate: float | None = None,
        min_mem_size: int = 16,
        ood_cosine_floor: float = 0.20,
        max_global_bias_classes: int = 20,
        enable_lag_tempering: bool = True,
        experts: tuple[UniversalExpertSpec, ...] | None = None,
        include_linear_residual: bool = False,
    ):
        if task not in ("binary", "multiclass", "regression"):
            raise ValueError(f"Unsupported task={task!r}; expected 'binary', 'multiclass', or 'regression'")
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"Unsupported metric={metric!r}; expected 'cosine' or 'euclidean'")
        if task == "multiclass" and n_classes is not None and n_classes < 2:
            raise ValueError(f"n_classes must be >= 2 for multiclass, got {n_classes}")

        self.task = task
        self.n_classes: int | None = int(n_classes) if n_classes is not None else None
        self.metric = metric
        self.window_size = int(window_size)
        self.k_neighbors = int(k_neighbors)
        self.n_irls = int(n_irls)
        self.include_linear_residual = bool(include_linear_residual)
        if experts is not None:
            self.experts = experts
        elif self.include_linear_residual:
            self.experts = UNIVERSAL_3SCALE_EXPERTS
        else:
            self.experts = UNIVERSAL_DEFAULT_EXPERTS

        has_lin = any(e.kind in ("linear", "local_on_linear") for e in self.experts)
        self.meta_eta = float(meta_eta if meta_eta is not None else (0.45 if has_lin else 0.15))
        self.meta_forgetting = float(
            meta_forgetting if meta_forgetting is not None else (0.9985 if has_lin else 0.996)
        )
        self.fixed_share_rate = float(
            fixed_share_rate if fixed_share_rate is not None else (2e-4 if has_lin else 1e-4)
        )
        self.min_mem_size = int(min_mem_size)
        self.ood_cosine_floor = float(ood_cosine_floor)
        self.max_global_bias_classes = int(max_global_bias_classes)
        self.enable_lag_tempering = bool(enable_lag_tempering)
        self.enabled = True

        # Lazily allocated once embedding dimension D (and n_classes) are known
        self._dim: int | None = None
        self._phi: np.ndarray | None = None
        self._phi_sq: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._m0: np.ndarray | None = None
        self._t: np.ndarray | None = None
        self._ids: np.ndarray | None = None
        self._batch_ids: np.ndarray | None = None
        self._alive: np.ndarray | None = None
        self._meta_scores: np.ndarray | None = None  # per-row prequential expert scores for exact unlearning
        self._meta_valid: np.ndarray | None = None
        self._count = 0
        self._next_t = 0.0
        self._next_id = 0
        self._next_batch_id = 0

        # Euclidean running standardization (fit lazily on first batch if metric == "euclidean")
        self._euclid_med: np.ndarray | None = None
        self._euclid_scale: np.ndarray | None = None

        # Global recalibration parameters per distinct global_hl
        self._global_hls = sorted({e.global_hl for e in self.experts if e.global_hl > 0.0})
        self.global_params_: dict[float, Any] = {}
        self._init_global_params()
        self._drift_var_ema = 0.0

        # Linear semantic residual parameters per distinct (linear_hl, linear_l2)
        self._linear_keys: list[tuple[float, float]] = sorted(
            {(e.linear_hl, e.linear_l2) for e in self.experts if e.kind in ("linear", "local_on_linear")}
        )
        self.linear_params_: dict[tuple[float, float], Any] = {}

        # Meta-weights initialized with slight prior preference for frozen base (expert 0)
        self.expert_weights_ = self._initial_expert_weights()
        self.n_updates_ = 0
        self._reg_var_ema = 1.0

    def _initial_expert_weights(self) -> np.ndarray:
        n_exp = len(self.experts)
        init_w = np.ones(n_exp, dtype=np.float64)
        init_w[0] = 2.0
        return init_w / init_w.sum()

    def _init_global_params(self) -> None:
        self.global_params_ = {}
        for hl in self._global_hls:
            if self.task == "multiclass":
                C = self.n_classes if self.n_classes is not None else 0
                self.global_params_[hl] = (1.0, np.zeros(C, dtype=np.float64))
            else:
                self.global_params_[hl] = np.array([1.0, 0.0], dtype=np.float64)

    def _ensure_initialized(self, phi: np.ndarray, m0: np.ndarray) -> None:
        if self.task == "multiclass":
            if m0.ndim != 2:
                raise ValueError(f"Expected 2D logits (N, C) for multiclass, got shape {m0.shape}")
            if self.n_classes is None:
                self.n_classes = int(m0.shape[1])
                self._init_global_params()
            elif m0.shape[1] != self.n_classes:
                raise ValueError(f"Expected {self.n_classes} classes, got m0.shape[1]={m0.shape[1]}")

        if self._phi is None:
            self._dim = int(phi.shape[1])
            cap = self.window_size
            n_exp = len(self.experts)
            self._phi = np.empty((cap, self._dim), dtype=np.float32)
            if self._linear_keys:
                self._phi_sq = np.empty((cap, self._dim), dtype=np.float32)
            self._y = np.empty(cap, dtype=np.int64 if self.task == "multiclass" else np.float64)
            if self.task == "multiclass":
                assert self.n_classes is not None
                self._m0 = np.empty((cap, self.n_classes), dtype=np.float64)
            else:
                self._m0 = np.empty(cap, dtype=np.float64)
            self._t = np.empty(cap, dtype=np.float64)
            self._ids = np.empty(cap, dtype=np.int64)
            self._batch_ids = np.empty(cap, dtype=np.int64)
            self._alive = np.zeros(cap, dtype=bool)
            self._meta_scores = np.zeros((cap, n_exp), dtype=np.float64)
            self._meta_valid = np.zeros(cap, dtype=bool)

            if self.metric == "euclidean":
                Xf = np.asarray(phi, dtype=np.float64)
                med = np.nanmedian(Xf, axis=0)
                med = np.where(np.isfinite(med), med, 0.0)
                mad = np.nanmedian(np.abs(Xf - med[None, :]), axis=0) * 1.4826
                std = np.nanstd(Xf, axis=0)
                sc = np.where(mad > 1e-6, mad, np.where(std > 1e-6, std, 1.0))
                self._euclid_med = med
                self._euclid_scale = sc
        elif phi.shape[1] != self._dim:
            raise ValueError(f"Expected phi dim={self._dim}, got {phi.shape[1]}")

    def _transform_phi(self, phi: np.ndarray) -> np.ndarray:
        X = np.asarray(phi, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        if self.metric == "cosine":
            return _normalize_rows(X)
        assert self._euclid_med is not None and self._euclid_scale is not None
        Xf = np.asarray(X, dtype=np.float64)
        Xi = np.where(np.isfinite(Xf), Xf, self._euclid_med[None, :])
        Z = 3.0 * np.arcsinh(((Xi - self._euclid_med[None, :]) / self._euclid_scale[None, :]) / 3.0)
        return Z.astype(np.float32)

    def _format_m0(self, m0: np.ndarray) -> np.ndarray:
        arr = np.asarray(m0, dtype=np.float64)
        if self.task == "multiclass":
            if arr.ndim == 1:
                arr = arr[None, :]
            return arr
        return arr.reshape(-1)

    def disable(self) -> "RepresentationAdapter":
        """Instant feature-flag rollback: bypasses memory and returns exact frozen base."""
        self.enabled = False
        return self

    def enable(self) -> "RepresentationAdapter":
        """Re-enable residual memory adaptation."""
        self.enabled = True
        return self

    @property
    def n_stored(self) -> int:
        if self._alive is None or self._count == 0:
            return 0
        return int(np.sum(self._alive[: self._count]))

    def _active_view(self):
        if self._phi is None or self._alive is None or self._count == 0:
            return None
        mask = self._alive[: self._count]
        if not np.any(mask):
            return None
        assert self._y is not None and self._m0 is not None and self._t is not None
        if np.all(mask):
            return (
                self._phi[: self._count],
                self._y[: self._count],
                self._m0[: self._count],
                self._t[: self._count],
            )
        return (
            self._phi[: self._count][mask],
            self._y[: self._count][mask],
            self._m0[: self._count][mask],
            self._t[: self._count][mask],
        )

    def _base_pred(self, m0: np.ndarray) -> np.ndarray:
        if self.task == "binary":
            return sigmoid(m0)
        if self.task == "multiclass":
            return _softmax(m0)
        return np.asarray(m0, dtype=np.float64)

    def _apply_global(self, m0: np.ndarray, hl: float) -> np.ndarray:
        if self.task == "multiclass":
            a, b = self.global_params_[hl]
            return a * m0 + b[None, :]
        a, b = self.global_params_[hl]
        return a * m0 + b

    def _refit_global_recals(self, reset_init: bool = False) -> None:
        view = self._active_view()
        if view is None:
            self._init_global_params()
            self._drift_var_ema = 0.0
            return
        _, y_ref, m0_ref, t_ref = view
        for hl in self._global_hls:
            if self.task == "binary":
                init_ab = np.array([1.0, 0.0], dtype=np.float64) if reset_init else self.global_params_[hl]
                self.global_params_[hl] = _fit_global_recal_binary(m0_ref, y_ref, t_ref, hl, init_ab)
            elif self.task == "multiclass":
                assert self.n_classes is not None
                fit_bias = self.n_classes <= self.max_global_bias_classes
                if reset_init:
                    ia, ib = 1.0, np.zeros(self.n_classes, dtype=np.float64)
                else:
                    ia, ib = self.global_params_[hl]
                self.global_params_[hl] = _fit_global_recal_multiclass(
                    m0_ref,
                    y_ref,
                    t_ref,
                    hl,
                    self.n_classes,
                    init_a=ia,
                    init_b=ib,
                    fit_bias=fit_bias,
                    max_iter=80,
                )
            else:
                self.global_params_[hl] = _fit_global_recal_regression(m0_ref, y_ref, t_ref, hl)

        # Causal drift-rate variance EMA between fastest & medium global recalibrators
        if len(self._global_hls) >= 2:
            if self.task == "binary":
                af, bf = self.global_params_[self._global_hls[0]]
                am, bm = self.global_params_[self._global_hls[1]]
                dv2 = float((bf - bm) ** 2 + 0.5 * (af - am) ** 2)
                self._drift_var_ema = 0.9 * self._drift_var_ema + 0.1 * dv2
            elif self.task == "multiclass":
                af, bf = self.global_params_[self._global_hls[0]]
                am, bm = self.global_params_[self._global_hls[1]]
                dv2 = float(np.mean((bf - bm) ** 2) + 0.5 * (af - am) ** 2)
                self._drift_var_ema = 0.9 * self._drift_var_ema + 0.1 * dv2

    def _compute_row_meta_scores(
        self,
        expert_preds: np.ndarray,
        y: np.ndarray,
        update_var_ema: bool = True,
    ) -> np.ndarray:
        """Compute per-row per-expert score matrix of shape (m, n_exp) for tempered Fixed-Share updates."""
        n_exp = len(self.experts)
        m = len(y)
        if m == 0:
            return np.zeros((0, n_exp), dtype=np.float64)
        if self.task == "binary":
            p = np.clip(expert_preds, 1e-6, 1.0 - 1e-6)  # (n_exp, m)
            ll = y[None, :] * np.log(p) + (1.0 - y[None, :]) * np.log(1.0 - p)
            return (self.meta_eta * ll).T  # (m, n_exp)
        if self.task == "multiclass":
            y_int = np.asarray(y, dtype=np.int64)
            # expert_preds has shape (n_exp, m, C)
            p_true = np.clip(expert_preds[:, np.arange(m), y_int], 1e-6, 1.0)
            return (self.meta_eta * np.log(p_true)).T  # (m, n_exp)
        # regression
        sq_err = (expert_preds - y[None, :]) ** 2  # (n_exp, m)
        if update_var_ema:
            batch_mse0 = float(np.mean(sq_err[0]))
            if self.n_updates_ == 0:
                self._reg_var_ema = max(batch_mse0, 1e-6)
            else:
                self._reg_var_ema = 0.9 * self._reg_var_ema + 0.1 * max(batch_mse0, 1e-6)
        eta = (0.5 * self.meta_eta) / max(self._reg_var_ema, 1e-6)
        return (-eta * sq_err).T  # (m, n_exp)

    def _apply_meta_scores(self, scores: np.ndarray) -> None:
        """Apply a batch of prequential expert scores (shape (m, n_exp)) to expert_weights_."""
        m, n_exp = scores.shape
        if m == 0:
            return
        w = self.expert_weights_.copy()
        rho = self.meta_forgetting
        eps = self.fixed_share_rate
        inv_n = eps / n_exp
        one_minus_eps = 1.0 - eps
        for i in range(m):
            lw = rho * np.log(np.maximum(w, 1e-15)) + scores[i]
            lw -= float(np.max(lw))
            ww = np.exp(lw)
            ww /= float(np.sum(ww))
            w = one_minus_eps * ww + inv_n
        self.expert_weights_ = w

    def _replay_meta_weights_exact(self) -> None:
        """Recompute expert_weights_ strictly from surviving alive rows (exact unlearning)."""
        self.expert_weights_ = self._initial_expert_weights()
        if self._alive is None or self._meta_scores is None or self._meta_valid is None or self._count == 0:
            return
        mask = self._alive[: self._count] & self._meta_valid[: self._count]
        if not np.any(mask):
            return
        scores = self._meta_scores[: self._count][mask]
        w = self.expert_weights_.copy()
        rho = self.meta_forgetting
        eps = self.fixed_share_rate
        n_exp = len(self.experts)
        inv_n = eps / n_exp
        one_minus_eps = 1.0 - eps
        for i in range(scores.shape[0]):
            lw = rho * np.log(np.maximum(w, 1e-15)) + scores[i]
            lw -= float(np.max(lw))
            ww = np.exp(lw)
            ww /= float(np.sum(ww))
            w = one_minus_eps * ww + inv_n
        self.expert_weights_ = w

    def _compact_and_append(
        self,
        phi_t: np.ndarray,
        y: np.ndarray,
        m0: np.ndarray,
        t: np.ndarray,
        sample_ids: np.ndarray,
        batch_id: int,
        meta_scores: np.ndarray | None,
    ) -> None:
        assert (
            self._phi is not None
            and self._y is not None
            and self._m0 is not None
            and self._t is not None
            and self._ids is not None
            and self._batch_ids is not None
            and self._alive is not None
            and self._meta_scores is not None
            and self._meta_valid is not None
        )
        m = len(y)
        if m == 0:
            return
        cap = self.window_size
        has_scores = meta_scores is not None

        if m >= cap:
            s = m - cap
            self._phi[:] = phi_t[s:]
            if self._phi_sq is not None:
                self._phi_sq[:] = phi_t[s:] * phi_t[s:]
            self._y[:] = y[s:]
            self._m0[:] = m0[s:]
            self._t[:] = t[s:]
            self._ids[:] = sample_ids[s:]
            self._batch_ids[:] = batch_id
            self._alive[:] = True
            if has_scores:
                assert meta_scores is not None
                self._meta_scores[:] = meta_scores[s:]
                self._meta_valid[:] = True
            else:
                self._meta_scores[:] = 0.0
                self._meta_valid[:] = False
            self._count = cap
            return

        if self._count + m > cap:
            alive_mask = self._alive[: self._count]
            n_alive = int(np.sum(alive_mask))
            keep_old = min(n_alive, cap - m)
            if keep_old > 0:
                idx_alive = np.flatnonzero(alive_mask)[-keep_old:]
                self._phi[:keep_old] = self._phi[idx_alive]
                if self._phi_sq is not None:
                    self._phi_sq[:keep_old] = self._phi_sq[idx_alive]
                self._y[:keep_old] = self._y[idx_alive]
                self._m0[:keep_old] = self._m0[idx_alive]
                self._t[:keep_old] = self._t[idx_alive]
                self._ids[:keep_old] = self._ids[idx_alive]
                self._batch_ids[:keep_old] = self._batch_ids[idx_alive]
                self._meta_scores[:keep_old] = self._meta_scores[idx_alive]
                self._meta_valid[:keep_old] = self._meta_valid[idx_alive]
                self._alive[:keep_old] = True
            self._alive[keep_old:] = False
            self._meta_valid[keep_old:] = False
            self._count = keep_old

        c = self._count
        self._phi[c : c + m] = phi_t
        if self._phi_sq is not None:
            self._phi_sq[c : c + m] = phi_t * phi_t
        self._y[c : c + m] = y
        self._m0[c : c + m] = m0
        self._t[c : c + m] = t
        self._ids[c : c + m] = sample_ids
        self._batch_ids[c : c + m] = batch_id
        self._alive[c : c + m] = True
        if has_scores:
            assert meta_scores is not None
            self._meta_scores[c : c + m] = meta_scores
            self._meta_valid[c : c + m] = True
        else:
            self._meta_scores[c : c + m] = 0.0
            self._meta_valid[c : c + m] = False
        self._count = c + m

    def _refit_linear_residuals(self, reset_init: bool = False) -> None:
        if not self._linear_keys:
            return
        view = self._active_view()
        if view is None or self._phi_sq is None or self._alive is None:
            self.linear_params_ = {}
            return
        phi_ref, y_ref, m0_ref, t_ref = view
        mask = self._alive[: self._count]
        phi_sq_ref = self._phi_sq[: self._count] if np.all(mask) else self._phi_sq[: self._count][mask]
        for key in self._linear_keys:
            hl, lam_w = key
            init_state = None if reset_init else self.linear_params_.get(key)
            if self.task == "binary":
                n_newton = 5 if init_state is None else 1
                self.linear_params_[key] = _fit_linear_residual_binary(
                    phi_ref,
                    phi_sq_ref,
                    m0_ref,
                    y_ref,
                    t_ref,
                    half_life=hl,
                    lam_w=lam_w,
                    init_state=init_state,
                    n_newton=n_newton,
                    n_cg=5,
                )
            elif self.task == "multiclass":
                assert self.n_classes is not None
                n_newton = 5 if init_state is None else 1
                self.linear_params_[key] = _fit_linear_residual_multiclass(
                    phi_ref,
                    phi_sq_ref,
                    m0_ref,
                    y_ref,
                    t_ref,
                    n_classes=self.n_classes,
                    half_life=hl,
                    lam_w=lam_w,
                    init_state=init_state,
                    n_newton=n_newton,
                    n_cg=5,
                )
            else:
                n_cg = 25 if init_state is None else 10
                self.linear_params_[key] = _fit_linear_residual_regression(
                    phi_ref,
                    phi_sq_ref,
                    m0_ref,
                    y_ref,
                    t_ref,
                    half_life=hl,
                    lam_w=lam_w,
                    init_state=init_state,
                    n_cg=n_cg,
                )

    def _apply_linear(self, phi_t: np.ndarray, m0: np.ndarray, key: tuple[float, float]) -> np.ndarray:
        st = self.linear_params_.get(key)
        if st is None:
            return m0.copy()
        if self.task == "multiclass":
            W, a, b = st
            return (phi_t @ W).astype(np.float64) + a * m0 + b[None, :]
        w, a, b = st
        return (phi_t @ w).astype(np.float64) + a * m0 + b

    def evict(
        self,
        sample_ids: np.ndarray | list[int],
        replay_meta: bool = True,
        exact_interleaved: bool = True,
    ) -> int:
        """Selective unlearning of specific sample IDs from the adapter memory.

        Removes all target rows from memory, refits global recalibrators and Scale 2
        linear semantic residuals from scratch on surviving rows, and (when
        ``replay_meta=True``) replays tempered Fixed-Share meta-weights strictly over
        surviving rows. When ``exact_interleaved=True``, any surviving batches scored
        *after* an evicted batch have their causal prefix states recomputed cleanly at
        ``O(B_post * W)`` worst-case replay cost. Bit-exact equivalence with a never-seen
        reference holds only while the sliding window has not wrapped (evicted rows have
        not displaced older surviving rows; see ``review/reviewer-reply.md`` §1).
        """
        if (
            self._alive is None
            or self._ids is None
            or self._batch_ids is None
            or self._phi is None
            or self._y is None
            or self._m0 is None
            or self._t is None
            or self._meta_scores is None
            or self._meta_valid is None
            or self._count == 0
        ):
            return 0
        c = self._count
        id_set = np.asarray(sample_ids, dtype=np.int64)
        hit = self._alive[:c] & np.isin(self._ids[:c], id_set)
        n_removed = int(np.sum(hit))
        if n_removed == 0:
            return 0

        min_evict_batch = int(np.min(self._batch_ids[:c][hit]))
        self._alive[:c][hit] = False

        # Recompute post-eviction causal prefix state & meta-scores for interleaved surviving batches
        if replay_meta and exact_interleaved:
            full_alive = self._alive[:c].copy()
            all_surv_batches = np.unique(self._batch_ids[:c][full_alive])
            surv_after = full_alive & self._meta_valid[:c] & (self._batch_ids[:c] > min_evict_batch)
            need_replay = bool(np.any(surv_after)) or bool(self._linear_keys and len(all_surv_batches) > 0)
            if need_replay:
                post_batches = set(np.unique(self._batch_ids[:c][surv_after]).tolist())
                self._init_global_params()
                self.linear_params_ = {}
                self._drift_var_ema = 0.0
                if self.task == "regression":
                    self._reg_var_ema = 1.0
                first_reg_b = True

                for b_id in all_surv_batches:
                    b_mask = full_alive & (self._batch_ids[:c] == b_id)
                    b_meta_idx = np.flatnonzero(b_mask & self._meta_valid[:c])

                    # 1) Pre-ingestion evaluation strictly on surviving prefix < b_id
                    if len(b_meta_idx) > 0:
                        if self.task == "regression":
                            mse0 = float(np.mean((self._m0[b_meta_idx] - self._y[b_meta_idx]) ** 2))
                            if first_reg_b:
                                self._reg_var_ema = max(mse0, 1e-6)
                                first_reg_b = False
                            else:
                                self._reg_var_ema = 0.9 * self._reg_var_ema + 0.1 * max(mse0, 1e-6)
                        if b_id in post_batches:
                            self._alive[:c] = full_alive & (self._batch_ids[:c] < b_id)
                            exp_p, _ = self._evaluate_experts(
                                self._phi[b_meta_idx], self._m0[b_meta_idx], self._t[b_meta_idx]
                            )
                            self._meta_scores[b_meta_idx] = self._compute_row_meta_scores(
                                exp_p, self._y[b_meta_idx], update_var_ema=False
                            )

                    # 2) Post-ingestion refit strictly on surviving prefix <= b_id
                    #    (matches clean oracle warm-start trajectory bit-exactly!)
                    self._alive[:c] = full_alive & (self._batch_ids[:c] <= b_id)
                    self._refit_global_recals(reset_init=False)
                    self._refit_linear_residuals(reset_init=False)

                self._alive[:c] = full_alive
                self._replay_meta_weights_exact()
                return n_removed

        self._drift_var_ema = 0.0
        self._refit_global_recals(reset_init=True)
        self._refit_linear_residuals(reset_init=True)
        if replay_meta:
            self._replay_meta_weights_exact()
        return n_removed

    def _evaluate_experts(
        self,
        phi_t: np.ndarray,
        m0_q: np.ndarray,
        t_query: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        nq = phi_t.shape[0]
        n_exp = len(self.experts)
        if self.task == "multiclass":
            assert self.n_classes is not None
            expert_preds = np.empty((n_exp, nq, self.n_classes), dtype=np.float64)
        else:
            expert_preds = np.empty((n_exp, nq), dtype=np.float64)

        view = self._active_view()
        has_mem = view is not None and len(view[1]) >= self.min_mem_size

        idx = sim_or_d2 = dt = y_nb = m0_nb = ood_env = None
        phi_ref = m0_ref = None
        n_eff_out = np.zeros(nq, dtype=np.float64)
        dt_stale = 0.0

        if has_mem:
            phi_ref, y_ref, m0_ref, t_ref = view
            dt_stale = max(float(np.mean(t_query)) - float(np.max(t_ref)) - float(nq), 0.0)
            if self.metric == "cosine":
                idx, sim_or_d2 = _exact_topk_cosine(phi_t, phi_ref, k=self.k_neighbors)
                s_max = np.max(sim_or_d2, axis=1).astype(np.float64)
                ood_env = np.exp(-np.maximum(self.ood_cosine_floor - s_max, 0.0) * 6.0)
            else:
                idx, sim_or_d2 = _exact_topk_euclidean(phi_t, phi_ref, k=self.k_neighbors)
                d2_min = np.min(sim_or_d2, axis=1).astype(np.float64)
                ood_env = np.exp(-np.maximum(d2_min - 4.0, 0.0))
            dt = np.maximum(t_query[:, None] - t_ref[idx], 0.0).astype(np.float32)
            y_nb = y_ref[idx]
            m0_nb = m0_ref[idx]

        # Precompute globally recalibrated margins per unique global_hl
        cal_q: dict[float, np.ndarray] = {}
        cal_nb: dict[float, np.ndarray] = {}
        for hl in self._global_hls:
            cal_q[hl] = self._apply_global(m0_q, hl)
            if has_mem and m0_nb is not None:
                cal_nb[hl] = self._apply_global(m0_nb, hl)

        # Precompute linear semantic residual margins per unique (linear_hl, linear_l2)
        lin_q: dict[tuple[float, float], np.ndarray] = {}
        lin_nb: dict[tuple[float, float], np.ndarray] = {}
        if has_mem and self._linear_keys and phi_ref is not None and m0_ref is not None and idx is not None:
            for key in self._linear_keys:
                lin_q[key] = self._apply_linear(phi_t, m0_q, key)
                lin_all = self._apply_linear(phi_ref, m0_ref, key)
                lin_nb[key] = lin_all[idx]

        base_pred = self._base_pred(m0_q)
        dom_idx = int(np.argmax(self.expert_weights_))

        for ei, spec in enumerate(self.experts):
            if spec.kind == "frozen" or not has_mem:
                expert_preds[ei] = base_pred
                continue
            if spec.kind == "global":
                expert_preds[ei] = self._base_pred(cal_q[spec.global_hl])
                continue
            if spec.kind == "linear":
                expert_preds[ei] = self._base_pred(lin_q[(spec.linear_hl, spec.linear_l2)])
                continue

            assert sim_or_d2 is not None and dt is not None and y_nb is not None and m0_nb is not None and ood_env is not None
            decay = np.float32(math.log(2.0) / max(spec.local_hl, 1.0))
            if self.metric == "cosine":
                S = np.float32(spec.kappa) * sim_or_d2 - decay * dt
            else:
                S = -np.float32(spec.kappa) * sim_or_d2 - decay * dt
            W = np.exp(np.clip(S - np.max(S, axis=1, keepdims=True), -30.0, 0.0)).astype(np.float64)

            if spec.kind == "escape":
                w_sum = np.sum(W, axis=1)
                if self.task == "binary":
                    pred_loc = (np.sum(W * y_nb, axis=1) + spec.lam * 0.5) / (w_sum + spec.lam)
                    expert_preds[ei] = ood_env * pred_loc + (1.0 - ood_env) * base_pred
                elif self.task == "multiclass":
                    assert self.n_classes is not None
                    C = self.n_classes
                    Wy = np.zeros((nq, C), dtype=np.float64)
                    rows = np.broadcast_to(np.arange(nq)[:, None], W.shape)
                    np.add.at(Wy, (rows, y_nb), W)
                    pred_loc = (Wy + spec.lam / C) / (w_sum[:, None] + spec.lam)
                    expert_preds[ei] = ood_env[:, None] * pred_loc + (1.0 - ood_env[:, None]) * base_pred
                else:
                    prior_reg = cal_q[self._global_hls[-1]] if self._global_hls else m0_q
                    pred_loc = (np.sum(W * y_nb, axis=1) + spec.lam * prior_reg) / (w_sum + spec.lam)
                    expert_preds[ei] = ood_env * pred_loc + (1.0 - ood_env) * prior_reg
            elif spec.kind == "local_on_linear":
                key = (spec.linear_hl, spec.linear_l2)
                m_base_q = lin_q[key]
                m_base_nb = lin_nb[key]
                if self.task == "binary":
                    r = exact_local_irls_step(W, y_nb, m_base_nb, lam=spec.lam, n_iter=self.n_irls)
                    expert_preds[ei] = sigmoid(m_base_q + r * ood_env)
                elif self.task == "multiclass":
                    assert self.n_classes is not None
                    r = exact_multiclass_irls_step(
                        W, y_nb, m_base_nb, n_classes=self.n_classes, lam=spec.lam, n_iter=self.n_irls
                    )
                    expert_preds[ei] = _softmax(m_base_q + r * ood_env[:, None])
                else:
                    r = np.sum(W * (y_nb - m_base_nb), axis=1) / (np.sum(W, axis=1) + spec.lam)
                    expert_preds[ei] = m_base_q + r * ood_env
            else:
                m_base_q = cal_q[spec.global_hl] if spec.global_hl > 0.0 else m0_q
                m_base_nb = cal_nb[spec.global_hl] if spec.global_hl > 0.0 else m0_nb

                if self.task == "binary":
                    r = exact_local_irls_step(W, y_nb, m_base_nb, lam=spec.lam, n_iter=self.n_irls)
                    expert_preds[ei] = sigmoid(m_base_q + r * ood_env)
                elif self.task == "multiclass":
                    assert self.n_classes is not None
                    r = exact_multiclass_irls_step(
                        W, y_nb, m_base_nb, n_classes=self.n_classes, lam=spec.lam, n_iter=self.n_irls
                    )
                    expert_preds[ei] = _softmax(m_base_q + r * ood_env[:, None])
                else:
                    r = np.sum(W * (y_nb - m_base_nb), axis=1) / (np.sum(W, axis=1) + spec.lam)
                    expert_preds[ei] = m_base_q + r * ood_env

            if ei == dom_idx or (dom_idx < 3 and ei == len(self.experts) - 1):
                w_sum = np.sum(W, axis=1)
                w_sq = np.sum(W * W, axis=1)
                n_eff_out = (w_sum * w_sum) / np.maximum(w_sq, 1e-12)

        return expert_preds, {
            "n_eff": n_eff_out,
            "dt_stale": dt_stale,
            "top_idx": idx,
            "top_sim_or_d2": sim_or_d2,
        }

    def _combine_experts(self, expert_preds: np.ndarray) -> np.ndarray:
        if self.task == "multiclass":
            return np.tensordot(self.expert_weights_, expert_preds, axes=([0], [0]))
        return np.asarray(self.expert_weights_ @ expert_preds, dtype=np.float64)

    def _lag_temper_scale(self, dt_stale: float) -> float:
        """MacKay Bayesian probit-logistic predictive tempering under delayed feedback.

        Exact no-op (``1.0``) when feedback is instant (``dt_stale <= 0``) or stationary.
        """
        if (
            not self.enable_lag_tempering
            or self.task == "regression"
            or dt_stale <= 0.0
            or self._drift_var_ema <= 1e-8
            or len(self._global_hls) < 2
        ):
            return 1.0
        hl_gap = max(0.5 * (self._global_hls[1] - self._global_hls[0]), 1.0)
        sig2_blind = self._drift_var_ema * (dt_stale / hl_gap)
        return float(1.0 / math.sqrt(1.0 + (math.pi / 8.0) * sig2_blind))

    def predict_with_diagnostics(
        self,
        phi: np.ndarray,
        m0: np.ndarray,
        t: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Predict adapted probabilities/values and return full causal diagnostics."""
        m0_q = self._format_m0(m0)
        nq = m0_q.shape[0]
        if not self.enabled or self._phi is None:
            return self._base_pred(m0_q), {
                "enabled": self.enabled,
                "n_stored": self.n_stored,
                "expert_weights": self.report_weights(),
                "dominant_expert": self.experts[int(np.argmax(self.expert_weights_))].name,
                "n_eff": np.zeros(nq, dtype=np.float64),
                "dt_stale": 0.0,
                "lag_temper_scale": 1.0,
            }

        phi_t = self._transform_phi(phi)
        if t is None:
            t_query = self._next_t + np.arange(nq, dtype=np.float64)
        elif np.ndim(t) == 0:
            t_query = np.full(nq, float(t), dtype=np.float64)
        else:
            t_query = np.asarray(t, dtype=np.float64).reshape(-1)

        expert_preds, diag = self._evaluate_experts(phi_t, m0_q, t_query)
        pred = self._combine_experts(expert_preds)
        lag_scale = self._lag_temper_scale(diag["dt_stale"])
        if lag_scale < 0.999999:
            if self.task == "binary":
                p_c = np.clip(pred, 1e-6, 1.0 - 1e-6)
                pred = sigmoid(np.log(p_c / (1.0 - p_c)) * lag_scale)
            elif self.task == "multiclass":
                p_c = np.clip(pred, 1e-6, 1.0)
                pred = _softmax(np.log(p_c) * lag_scale)

        return pred, {
            "enabled": True,
            "n_stored": self.n_stored,
            "expert_preds": expert_preds,
            "expert_weights": self.report_weights(),
            "dominant_expert": self.experts[int(np.argmax(self.expert_weights_))].name,
            "n_eff": diag["n_eff"],
            "dt_stale": diag["dt_stale"],
            "lag_temper_scale": lag_scale,
            "top_neighbor_idx": diag["top_idx"],
            "top_neighbor_sim_or_d2": diag["top_sim_or_d2"],
            "t_query": t_query,
        }

    def predict_proba(
        self,
        phi: np.ndarray,
        m0: np.ndarray,
        t: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Return class probability predictions (``(N, 2)`` for binary, ``(N, C)`` for multiclass)."""
        if self.task == "regression":
            raise ValueError("predict_proba is not defined for task='regression'; use predict()")
        pred, _ = self.predict_with_diagnostics(phi, m0, t=t)
        if self.task == "binary":
            return np.column_stack([1.0 - pred, pred])
        return pred

    def predict(
        self,
        phi: np.ndarray,
        m0: np.ndarray,
        t: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Return argmax class indices (classification) or continuous values (regression)."""
        pred, _ = self.predict_with_diagnostics(phi, m0, t=t)
        if self.task == "binary":
            return (pred >= 0.5).astype(np.int64)
        if self.task == "multiclass":
            return np.argmax(pred, axis=-1).astype(np.int64)
        return pred

    def update(
        self,
        phi: np.ndarray,
        m0: np.ndarray,
        y: np.ndarray,
        t: np.ndarray | float | None = None,
        sample_ids: np.ndarray | list[int] | None = None,
        expert_preds: np.ndarray | None = None,
        update_meta: bool = True,
    ) -> np.ndarray:
        """Ingest newly observed labeled rows into memory and update tempered Fixed-Share weights.

        Returns the assigned ``sample_ids`` array (which can later be passed to ``evict``).
        """
        m0_obs = self._format_m0(m0)
        y_obs = np.asarray(y, dtype=np.int64 if self.task == "multiclass" else np.float64).reshape(-1)
        phi_arr = np.asarray(phi, dtype=np.float32)
        if phi_arr.ndim == 1:
            phi_arr = phi_arr[None, :]
        m = len(y_obs)
        if m == 0:
            return np.empty(0, dtype=np.int64)

        self._ensure_initialized(phi_arr, m0_obs)
        phi_t = self._transform_phi(phi_arr)

        if t is None:
            t_obs = self._next_t + np.arange(m, dtype=np.float64)
            self._next_t += float(m)
        elif np.ndim(t) == 0:
            t_obs = np.full(m, float(t), dtype=np.float64)
            self._next_t = max(self._next_t, float(t) + 1.0)
        else:
            t_obs = np.asarray(t, dtype=np.float64).reshape(-1)
            self._next_t = max(self._next_t, float(np.max(t_obs)) + 1.0)

        if sample_ids is None:
            ids = np.arange(self._next_id, self._next_id + m, dtype=np.int64)
            self._next_id += m
        else:
            ids = np.asarray(sample_ids, dtype=np.int64).reshape(-1)
            self._next_id = max(self._next_id, int(np.max(ids)) + 1)

        meta_scores: np.ndarray | None = None
        if update_meta:
            if expert_preds is None:
                exp_p, _ = self._evaluate_experts(phi_t, m0_obs, t_obs)
            else:
                exp_p = expert_preds
            meta_scores = self._compute_row_meta_scores(exp_p, y_obs)
            self._apply_meta_scores(meta_scores)

        batch_id = self._next_batch_id
        self._next_batch_id += 1
        self._compact_and_append(phi_t, y_obs, m0_obs, t_obs, ids, batch_id, meta_scores)
        self._refit_global_recals(reset_init=False)
        self._refit_linear_residuals(reset_init=False)
        self.n_updates_ += m
        return ids

    def report_weights(self) -> dict[str, float]:
        """Return a mapping of expert name -> current tempered Fixed-Share probability weight."""
        return {spec.name: float(w) for spec, w in zip(self.experts, self.expert_weights_)}
