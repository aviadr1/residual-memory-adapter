"""Scrutiny Gauntlet 3: Threat 1 Missing-Baseline Kill-Test (PR #29 Audit Standard).

Tests whether 11-expert Decoupled U-RMA survives against the simple, fairly-calibrated
black-box baselines identified in `review/reviewer-reply.md` and `docs/standards-and-gaps.md`:

  1. LabelOnly_RunningPrior   — Feature-free running class frequency (hl=400 & cumulative)
  2. Frozen_Base              — Raw model output logits m0(x)
  3. Global_Recal_Only        — 2-param (binary) / temp+bias (multiclass) online recalibration
  4. CalLin_Recal_m0_plus_Phi — Exact convex L2-regularized logistic/softmax:
                                  z = a * m0 + W @ phi + b  (LEARNABLE slope a, unpenalized a,b!)
                                Tested across l2 in {0.5, 2.0, 10.0} x hl in {inf, 400}
                                + strictly CAUSAL prequential selector (zero peeking)
  5. CalLin_PhiOnly           — W @ phi + b (no m0 at all — measures base model contribution)
  6. Plain_kNN_Phi            — Cosine kNN (k=32, hl=400 & hl=inf) on phi alone
  7. Blend_Recal_Plus_kNN     — Causal convex blend of Global_Recal(m0) and Plain_kNN(phi)
  8. RAG_ICL_Raw & RAG_ICL_Recal (Qwen2.5-3B) — RAG-ICL with the SAME online recalibration layer
  9. U_RMA_Default            — Untouched fixed default RepresentationAdapter

Evaluated on 3 streams with identical splits to Gauntlet 1A & Gauntlet 2 + paired block-bootstrap
95% confidence intervals (B=1000, block size=32):
  A. Black-Box Qwen2.5-3B-Instruct on CivilComments Same-Style Switch (Clean + 15% Label Noise)
  B. Black-Box Qwen2.5-3B-Instruct on FinTwit (n=800) + Auditor Retention (n=400)
  C. ProsusAI/finbert on FinTwit (n=4,000) + Auditor Retention (n=969) on BOTH:
       - Decoupled BGE-33M (zero target access)
       - Decoupled MiniLM-22M (zero target access)
       - Internal pre-pooler `cls` (768d) — fixing the collapsed-pooler baseline bug

NOTE ON SCOPE: These streams are development / stationary-or-constructed streams (per PR #29).
This script isolates Threat 1 ("does a 15-line calibrated linear head or calibrated kNN match
U-RMA on identical features?") before committing compute to untouched timestamped drift benchmarks.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from scipy.optimize import minimize
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from residual_memory_adapter.universal import RepresentationAdapter

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_JSON = Path(__file__).resolve().parent / "results" / "scrutiny_3_threat1_killtest.json"


# ---------------------------------------------------------------------------
# Helpers & Metrics + Paired Block-Bootstrap 95% CIs
# ---------------------------------------------------------------------------
def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 0.0))
    return e / e.sum(axis=1, keepdims=True)


def row_nll_bin(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    y = np.asarray(y, dtype=np.float64)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def row_nll_mc(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return -np.log(p)


def ece_binary(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (m.sum() / len(p)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


def ece_multiclass(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    corr = (probs.argmax(axis=1) == y).astype(np.float64)
    return ece_binary(conf, corr, n_bins=n_bins)


def metrics_bin(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    pred = (p >= 0.5).astype(int)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5
    return {
        "nll": round(float(row_nll_bin(p, y).mean()), 4),
        "auroc": round(auc, 4),
        "acc": round(float(np.mean(pred == y)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "ece": round(ece_binary(p, y), 4),
    }


def metrics_mc(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    probs = np.asarray(probs, dtype=np.float64)
    pred = probs.argmax(axis=1)
    return {
        "nll": round(float(row_nll_mc(probs, y).mean()), 4),
        "acc": round(float(np.mean(pred == y)), 4),
        "f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "ece": round(ece_multiclass(probs, y), 4),
    }


def block_bootstrap_diff_bin(
    p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray, block_size: int = 32, n_boot: int = 1000, seed: int = 123
) -> dict[str, Any]:
    """Paired block-bootstrap CI for (A - B) on NLL (negative = A better) and AUROC (positive = A better)."""
    n = len(y)
    n_blocks = max(1, (n + block_size - 1) // block_size)
    blocks = [np.arange(i * block_size, min((i + 1) * block_size, n)) for i in range(n_blocks)]
    nll_diff_rows = row_nll_bin(p_a, y) - row_nll_bin(p_b, y)

    rng = np.random.default_rng(seed)
    boot_nll = []
    boot_auc = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[c] for c in chosen])[:n]
        boot_nll.append(float(nll_diff_rows[idx].mean()))
        if len(np.unique(y[idx])) > 1:
            boot_auc.append(float(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx])))

    nll_pt = float(nll_diff_rows.mean())
    nll_lo, nll_hi = float(np.percentile(boot_nll, 2.5)), float(np.percentile(boot_nll, 97.5))
    auc_pt = float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)) if len(np.unique(y)) > 1 else 0.0
    auc_lo, auc_hi = (float(np.percentile(boot_auc, 2.5)), float(np.percentile(boot_auc, 97.5))) if boot_auc else (0.0, 0.0)
    return {
        "nll_diff": round(nll_pt, 4),
        "nll_ci95": [round(nll_lo, 4), round(nll_hi, 4)],
        "nll_sig_a_better": bool(nll_hi < 0.0),
        "nll_sig_b_better": bool(nll_lo > 0.0),
        "auroc_diff": round(auc_pt, 4),
        "auroc_ci95": [round(auc_lo, 4), round(auc_hi, 4)],
        "auroc_sig_a_better": bool(auc_lo > 0.0),
        "auroc_sig_b_better": bool(auc_hi < 0.0),
    }


def block_bootstrap_diff_mc(
    p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray, block_size: int = 32, n_boot: int = 1000, seed: int = 123
) -> dict[str, Any]:
    """Paired block-bootstrap CI for (A - B) on NLL (negative = A better) and Acc (positive = A better)."""
    n = len(y)
    n_blocks = max(1, (n + block_size - 1) // block_size)
    blocks = [np.arange(i * block_size, min((i + 1) * block_size, n)) for i in range(n_blocks)]
    nll_diff_rows = row_nll_mc(p_a, y) - row_nll_mc(p_b, y)
    acc_diff_rows = (p_a.argmax(axis=1) == y).astype(np.float64) - (p_b.argmax(axis=1) == y).astype(np.float64)

    rng = np.random.default_rng(seed)
    boot_nll = []
    boot_acc = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[c] for c in chosen])[:n]
        boot_nll.append(float(nll_diff_rows[idx].mean()))
        boot_acc.append(float(acc_diff_rows[idx].mean()))

    nll_lo, nll_hi = float(np.percentile(boot_nll, 2.5)), float(np.percentile(boot_nll, 97.5))
    acc_lo, acc_hi = float(np.percentile(boot_acc, 2.5)), float(np.percentile(boot_acc, 97.5))
    return {
        "nll_diff": round(float(nll_diff_rows.mean()), 4),
        "nll_ci95": [round(nll_lo, 4), round(nll_hi, 4)],
        "nll_sig_a_better": bool(nll_hi < 0.0),
        "nll_sig_b_better": bool(nll_lo > 0.0),
        "acc_diff": round(float(acc_diff_rows.mean()), 4),
        "acc_ci95": [round(acc_lo, 4), round(acc_hi, 4)],
        "acc_sig_a_better": bool(acc_lo > 0.0),
        "acc_sig_b_better": bool(acc_hi < 0.0),
    }


# ---------------------------------------------------------------------------
# Simple, Fairly-Calibrated Baselines (Threat 1)
# ---------------------------------------------------------------------------
class LabelOnlyRunningPrior:
    """Feature-free exponentially-decayed (or cumulative) running class frequency."""

    def __init__(self, n_classes: int, half_life: float | None = 400.0):
        self.n_classes = n_classes
        self.half_life = half_life
        self.counts = np.ones(n_classes, dtype=np.float64)  # Laplace smoothing

    def predict_proba(self, n: int) -> np.ndarray:
        p = self.counts / self.counts.sum()
        if self.n_classes == 2:
            return np.full(n, p[1], dtype=np.float64)
        return np.tile(p[None, :], (n, 1))

    def update(self, y: np.ndarray) -> None:
        n = len(y)
        if self.half_life is not None:
            decay = math.exp(-math.log(2.0) * n / self.half_life)
            self.counts = 1.0 + (self.counts - 1.0) * decay
        for c in range(self.n_classes):
            self.counts[c] += float(np.sum(y == c))


class OnlineGlobalRecal:
    """Recency-weighted online Platt scaling (binary: a*m0 + b) or Temp+Bias (multiclass: a*m0 + b_c)."""

    def __init__(self, task: str, n_classes: int = 2, half_life: float | None = 400.0, window_size: int = 5000):
        self.task = task
        self.n_classes = n_classes
        self.half_life = half_life
        self.window_size = window_size
        self.m0_buf: list[np.ndarray] = []
        self.y_buf: list[np.ndarray] = []
        self.t_buf: list[np.ndarray] = []
        self.t_cur = 0.0
        self.a = 1.0
        self.b = 0.0 if task == "binary" else np.zeros(n_classes, dtype=np.float64)

    def predict_proba(self, m0: np.ndarray) -> np.ndarray:
        m0 = np.asarray(m0, dtype=np.float64)
        if self.task == "binary":
            return _sigmoid(self.a * m0 + float(self.b))
        return _softmax(self.a * m0 + self.b[None, :])

    def update(self, m0: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        self.m0_buf.append(np.asarray(m0, dtype=np.float64))
        self.y_buf.append(np.asarray(y, dtype=np.int64))
        self.t_buf.append(self.t_cur + np.arange(n, dtype=np.float64))
        self.t_cur += n
        M0 = np.concatenate(self.m0_buf, axis=0)[-self.window_size :]
        Y = np.concatenate(self.y_buf, axis=0)[-self.window_size :]
        T = np.concatenate(self.t_buf, axis=0)[-self.window_size :]
        self.m0_buf, self.y_buf, self.t_buf = [M0], [Y], [T]

        if self.half_life is None:
            w = np.ones(len(Y), dtype=np.float64)
        else:
            w = np.exp(-math.log(2.0) * np.maximum(T[-1] - T, 0.0) / self.half_life)
        w = w / max(w.sum(), 1e-12) * len(Y)

        if self.task == "binary":
            yf = Y.astype(np.float64)
            x0 = np.array([self.a, float(self.b)], dtype=np.float64)

            def fg(th):
                a, b = th[0], th[1]
                z = a * M0 + b
                p = _sigmoid(z)
                loss = float(np.dot(w, np.logaddexp(0.0, z) - yf * z)) + 0.05 * (a - 1.0) ** 2 + 0.01 * b * b
                diff = w * (p - yf)
                ga = float(np.dot(diff, M0)) + 0.1 * (a - 1.0)
                gb = float(diff.sum()) + 0.02 * b
                return loss, np.array([ga, gb], dtype=np.float64)

            res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=[(0.0, 5.0), (-15.0, 15.0)])
            self.a, self.b = float(res.x[0]), float(res.x[1])
        else:
            C = self.n_classes
            x0 = np.concatenate([[self.a], self.b])
            Y_oh = np.eye(C, dtype=np.float64)[Y]

            def fg(th):
                a = th[0]
                b = th[1:]
                z = a * M0 + b[None, :]
                z_s = z - z.max(axis=1, keepdims=True)
                lse = np.log(np.exp(z_s).sum(axis=1)) + z.max(axis=1)
                p = _softmax(z)
                loss = float(np.dot(w, lse - z[np.arange(len(Y)), Y])) + 0.05 * (a - 1.0) ** 2 + 0.01 * float(np.dot(b, b))
                diff = w[:, None] * (p - Y_oh)
                ga = float(np.sum(diff * M0)) + 0.1 * (a - 1.0)
                gb = diff.sum(axis=0) + 0.02 * b
                return loss, np.concatenate([[ga], gb])

            bounds = [(0.0, 5.0)] + [(-15.0, 15.0)] * C
            res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bounds)
            self.a = float(res.x[0])
            self.b = res.x[1:].copy()


class CalibratedLinearHead:
    """THE THREAT 1 KILLER — Properly calibrated convex online logistic/softmax head.

    Model:
      - If use_m0=True:  z = a * m0 + phi @ W + b   (learnable scalar temperature `a`, UNPENALIZED a & b!)
      - If use_m0=False: z = phi @ W + b            (pure embedding probe, ignores base model m0!)
    Penalty: 0.5 * l2_reg * ||W||_F^2 + tiny 1e-3 stabilization on (a-1, b).
    """

    def __init__(
        self,
        task: str,
        n_classes: int = 2,
        l2_reg: float = 2.0,
        half_life: float | None = None,
        use_m0: bool = True,
        window_size: int = 5000,
    ):
        self.task = task
        self.n_classes = n_classes
        self.l2_reg = float(l2_reg)
        self.half_life = half_life
        self.use_m0 = use_m0
        self.window_size = window_size
        self.phi_buf: list[np.ndarray] = []
        self.m0_buf: list[np.ndarray] = []
        self.y_buf: list[np.ndarray] = []
        self.t_buf: list[np.ndarray] = []
        self.t_cur = 0.0
        self.W: np.ndarray | None = None
        self.a: float = 1.0 if use_m0 else 0.0
        self.b: Any = 0.0 if task == "binary" else np.zeros(n_classes, dtype=np.float64)

    def predict_proba(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        m0 = np.asarray(m0, dtype=np.float64)
        if self.W is None:
            if not self.use_m0:
                if self.task == "binary":
                    return np.full(len(m0), 0.5, dtype=np.float64)
                return np.full((len(m0), self.n_classes), 1.0 / self.n_classes, dtype=np.float64)
            return _sigmoid(m0) if self.task == "binary" else _softmax(m0)
        X = np.asarray(phi, dtype=np.float64)
        if self.task == "binary":
            z = (self.a * m0 if self.use_m0 else 0.0) + X @ self.W + float(self.b)
            return _sigmoid(z)
        z = (self.a * m0 if self.use_m0 else 0.0) + X @ self.W + self.b[None, :]
        return _softmax(z)

    def update(self, phi: np.ndarray, m0: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        self.phi_buf.append(np.asarray(phi, dtype=np.float32))
        self.m0_buf.append(np.asarray(m0, dtype=np.float64))
        self.y_buf.append(np.asarray(y, dtype=np.int64))
        self.t_buf.append(self.t_cur + np.arange(n, dtype=np.float64))
        self.t_cur += n

        X = np.concatenate(self.phi_buf, axis=0)[-self.window_size :]
        M0 = np.concatenate(self.m0_buf, axis=0)[-self.window_size :]
        Y = np.concatenate(self.y_buf, axis=0)[-self.window_size :]
        T = np.concatenate(self.t_buf, axis=0)[-self.window_size :]
        self.phi_buf, self.m0_buf, self.y_buf, self.t_buf = [X], [M0], [Y], [T]

        if self.half_life is None:
            w = np.ones(len(Y), dtype=np.float64)
        else:
            w = np.exp(-math.log(2.0) * np.maximum(T[-1] - T, 0.0) / self.half_life)
        # Keep effective sum of weights natural so l2_reg scales consistently with N_eff
        Xf = X.astype(np.float64)
        d = Xf.shape[1]
        lam = self.l2_reg

        if self.task == "binary":
            yf = Y.astype(np.float64)
            if self.W is None:
                self.W = np.zeros(d, dtype=np.float64)
            if self.use_m0:
                x0 = np.concatenate([self.W, [self.a, float(self.b)]])

                def fg(th):
                    W, a, b = th[:d], th[d], th[d + 1]
                    z = a * M0 + Xf @ W + b
                    p = _sigmoid(z)
                    loss = (
                        float(np.dot(w, np.logaddexp(0.0, z) - yf * z))
                        + 0.5 * lam * float(np.dot(W, W))
                        + 0.02 * (a - 1.0) ** 2
                        + 0.01 * b * b
                    )
                    diff = w * (p - yf)
                    gW = Xf.T @ diff + lam * W
                    ga = float(np.dot(diff, M0)) + 0.04 * (a - 1.0)
                    gb = float(diff.sum()) + 0.02 * b
                    return loss, np.concatenate([gW, [ga, gb]])

                bounds = [(None, None)] * d + [(0.0, 5.0), (-15.0, 15.0)]
                res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60, "ftol": 1e-10})
                self.W = res.x[:d].copy()
                self.a = float(res.x[d])
                self.b = float(res.x[d + 1])
            else:
                x0 = np.concatenate([self.W, [float(self.b)]])

                def fg(th):
                    W, b = th[:d], th[d]
                    z = Xf @ W + b
                    p = _sigmoid(z)
                    loss = float(np.dot(w, np.logaddexp(0.0, z) - yf * z)) + 0.5 * lam * float(np.dot(W, W)) + 0.01 * b * b
                    diff = w * (p - yf)
                    gW = Xf.T @ diff + lam * W
                    gb = float(diff.sum()) + 0.02 * b
                    return loss, np.concatenate([gW, [gb]])

                res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 60, "ftol": 1e-10})
                self.W = res.x[:d].copy()
                self.b = float(res.x[d])
        else:
            C = self.n_classes
            Y_oh = np.eye(C, dtype=np.float64)[Y]
            if self.W is None:
                self.W = np.zeros((d, C), dtype=np.float64)
            if self.use_m0:
                x0 = np.concatenate([self.W.ravel(), [self.a], self.b])

                def fg(th):
                    W = th[: d * C].reshape(d, C)
                    a = th[d * C]
                    b = th[d * C + 1 :]
                    z = a * M0 + Xf @ W + b[None, :]
                    z_max = z.max(axis=1, keepdims=True)
                    lse = np.log(np.exp(z - z_max).sum(axis=1)) + z_max[:, 0]
                    p = _softmax(z)
                    loss = (
                        float(np.dot(w, lse - z[np.arange(len(Y)), Y]))
                        + 0.5 * lam * float(np.sum(W * W))
                        + 0.02 * (a - 1.0) ** 2
                        + 0.01 * float(np.dot(b, b))
                    )
                    diff = w[:, None] * (p - Y_oh)
                    gW = Xf.T @ diff + lam * W
                    ga = float(np.sum(diff * M0)) + 0.04 * (a - 1.0)
                    gb = diff.sum(axis=0) + 0.02 * b
                    return loss, np.concatenate([gW.ravel(), [ga], gb])

                bounds = [(None, None)] * (d * C) + [(0.0, 5.0)] + [(-15.0, 15.0)] * C
                res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60, "ftol": 1e-10})
                self.W = res.x[: d * C].reshape(d, C).copy()
                self.a = float(res.x[d * C])
                self.b = res.x[d * C + 1 :].copy()
            else:
                x0 = np.concatenate([self.W.ravel(), self.b])

                def fg(th):
                    W = th[: d * C].reshape(d, C)
                    b = th[d * C :]
                    z = Xf @ W + b[None, :]
                    z_max = z.max(axis=1, keepdims=True)
                    lse = np.log(np.exp(z - z_max).sum(axis=1)) + z_max[:, 0]
                    p = _softmax(z)
                    loss = (
                        float(np.dot(w, lse - z[np.arange(len(Y)), Y]))
                        + 0.5 * lam * float(np.sum(W * W))
                        + 0.01 * float(np.dot(b, b))
                    )
                    diff = w[:, None] * (p - Y_oh)
                    gW = Xf.T @ diff + lam * W
                    gb = diff.sum(axis=0) + 0.02 * b
                    return loss, np.concatenate([gW.ravel(), gb])

                res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 60, "ftol": 1e-10})
                self.W = res.x[: d * C].reshape(d, C).copy()
                self.b = res.x[d * C :].copy()


class PlainCosineKNN:
    """Simple recency-weighted (or unweighted) cosine kNN with Laplace prior smoothing."""

    def __init__(self, task: str, n_classes: int = 2, k: int = 32, kappa: float = 15.0, half_life: float | None = 400.0, window_size: int = 5000):
        self.task = task
        self.n_classes = n_classes
        self.k = k
        self.kappa = kappa
        self.half_life = half_life
        self.window_size = window_size
        self.phi_buf: list[np.ndarray] = []
        self.y_buf: list[np.ndarray] = []
        self.t_buf: list[np.ndarray] = []
        self.t_cur = 0.0

    def predict_proba(self, phi: np.ndarray) -> np.ndarray:
        n = len(phi)
        if not self.phi_buf:
            if self.task == "binary":
                return np.full(n, 0.5, dtype=np.float64)
            return np.full((n, self.n_classes), 1.0 / self.n_classes, dtype=np.float64)
        mem_phi = self.phi_buf[0]
        mem_y = self.y_buf[0]
        mem_t = self.t_buf[0]
        sims = np.asarray(phi, dtype=np.float32) @ mem_phi.T  # [B, N]
        kk = min(self.k, len(mem_y))
        if self.half_life is not None:
            decay = np.exp(-math.log(2.0) * np.maximum(self.t_cur - mem_t, 0.0) / self.half_life)
        else:
            decay = np.ones(len(mem_y), dtype=np.float64)
        # Running class prior for smoothing
        prior = np.bincount(mem_y, minlength=self.n_classes).astype(np.float64) + 1.0
        prior /= prior.sum()

        out = np.zeros((n, self.n_classes), dtype=np.float64)
        for i in range(n):
            idx = np.argpartition(sims[i], -kk)[-kk:]
            s_top = sims[i, idx].astype(np.float64)
            wt = np.exp(self.kappa * (s_top - s_top.max())) * decay[idx]
            cls_wt = np.zeros(self.n_classes, dtype=np.float64)
            for c in range(self.n_classes):
                cls_wt[c] = wt[mem_y[idx] == c].sum()
            # Mild Laplace pull toward recent prior (strength=1.0)
            tot = cls_wt.sum() + 1.0
            out[i] = (cls_wt + 1.0 * prior) / tot
        return out[:, 1] if self.task == "binary" else out

    def update(self, phi: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        self.phi_buf.append(np.asarray(phi, dtype=np.float32))
        self.y_buf.append(np.asarray(y, dtype=np.int64))
        self.t_buf.append(self.t_cur + np.arange(n, dtype=np.float64))
        self.t_cur += n
        X = np.concatenate(self.phi_buf, axis=0)[-self.window_size :]
        Y = np.concatenate(self.y_buf, axis=0)[-self.window_size :]
        T = np.concatenate(self.t_buf, axis=0)[-self.window_size :]
        self.phi_buf, self.y_buf, self.t_buf = [X], [Y], [T]


# ---------------------------------------------------------------------------
# Feature & Black-Box Model Loaders
# ---------------------------------------------------------------------------
@torch.no_grad()
def embed_encoder(model_id: str, texts: list[str], pooling: str = "cls", batch_size: int = 32) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModel.from_pretrained(model_id).to(DEVICE).eval()
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
        h = mdl(**enc).last_hidden_state
        if pooling == "cls":
            v = h[:, 0]
        else:
            mask = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        outs.append(v.cpu().numpy().astype(np.float32))
    del mdl
    torch.cuda.empty_cache()
    return _l2(np.concatenate(outs, axis=0))


class BlackBoxLLM:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.mdl = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto", use_kernels=False
        ).eval()

    def single_token_id(self, word: str) -> int:
        return int(self.tok.encode(word, add_special_tokens=False)[0])

    @torch.no_grad()
    def score_prompts(self, prompts: list[str], verbalizer_ids: list[int], batch_size: int = 16, max_len: int = 384) -> np.ndarray:
        all_logits = []
        bs = min(batch_size, 16)
        v_idx = torch.tensor(verbalizer_ids, device=self.mdl.device, dtype=torch.long)
        v_weight = self.mdl.lm_head.weight[v_idx]  # [V_sub, H]
        v_bias = self.mdl.lm_head.bias[v_idx] if getattr(self.mdl.lm_head, "bias", None) is not None else None
        for i in range(0, len(prompts), bs):
            enc = self.tok(prompts[i : i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(self.mdl.device)
            h_last = self.mdl.model(**enc, use_cache=False).last_hidden_state[:, -1, :]
            sub_logits = torch.nn.functional.linear(h_last, v_weight, v_bias)
            all_logits.append(sub_logits.float().cpu().numpy())
            del enc, h_last, sub_logits
        torch.cuda.empty_cache()
        return np.vstack(all_logits)


def trunc_text(s: str, max_chars: int = 240) -> str:
    s = " ".join(s.split())
    return s[:max_chars] + ("..." if len(s) > max_chars else "")


def build_civil_prompt(query: str, shots: list[tuple[str, int]]) -> str:
    sys_msg = (
        "You are a content moderation classifier. Decide whether the user comment violates "
        "the current moderation policy. Respond with exactly one word: Yes or No."
    )
    parts = [f"<|im_start|>system\n{sys_msg}<|im_end|>\n"]
    for txt, lbl in shots:
        ans = "Yes" if lbl == 1 else "No"
        parts.append(f"<|im_start|>user\nComment: {trunc_text(txt)}\nViolates policy?<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n{ans}<|im_end|>\n")
    parts.append(f"<|im_start|>user\nComment: {trunc_text(query)}\nViolates policy?<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def build_fintwit_prompt(query: str, shots: list[tuple[str, int]]) -> str:
    lbl_map = {0: "Positive", 1: "Negative", 2: "Neutral"}
    sys_msg = (
        "You are a financial sentiment classifier. Classify the financial text sentiment "
        "as exactly one word: Positive, Negative, or Neutral."
    )
    parts = [f"<|im_start|>system\n{sys_msg}<|im_end|>\n"]
    for txt, lbl in shots:
        parts.append(f"<|im_start|>user\nText: {trunc_text(txt)}\nSentiment:<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n{lbl_map[int(lbl)]}<|im_end|>\n")
    parts.append(f"<|im_start|>user\nText: {trunc_text(query)}\nSentiment:<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def retrieve_shots_causal(
    q_phi: np.ndarray, mem_phi: np.ndarray, mem_texts: list[str], mem_y: np.ndarray, mem_t: np.ndarray, cur_t: float, k: int = 5, half_life: float | None = None
) -> list[list[tuple[str, int]]]:
    if len(mem_texts) == 0:
        return [[] for _ in range(len(q_phi))]
    sims = q_phi @ mem_phi.T
    if half_life is not None:
        decay = np.exp(-math.log(2.0) * np.maximum(cur_t - mem_t, 0.0) / half_life)
        scores = np.exp(15.0 * (sims - 1.0)) * decay[None, :]
    else:
        scores = sims
    kk = min(k, len(mem_texts))
    out = []
    for row in scores:
        idx = np.argpartition(row, -kk)[-kk:]
        idx = idx[np.argsort(row[idx])]
        out.append([(mem_texts[int(j)], int(mem_y[int(j)])) for j in idx])
    return out


# ---------------------------------------------------------------------------
# Generic Threat-1 Evaluator on Any (phi, m0, y_obs, y_clean) Stream + Holdout
# ---------------------------------------------------------------------------
def evaluate_all_methods_on_stream(
    task: str,
    n_classes: int,
    st_phi: np.ndarray,
    st_m0: np.ndarray,
    st_y_obs: np.ndarray,
    st_y_clean: np.ndarray,
    ho_list: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    eval_slice: slice,
    bs: int = 32,
    extra_rag_m0: tuple[np.ndarray, list[np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Run U-RMA + every Threat-1 simple baseline causally on identical (phi, m0, y_obs)."""
    n_st = len(st_y_obs)
    preds_st: dict[str, list[np.ndarray]] = {}
    preds_ho: dict[str, dict[str, np.ndarray]] = {}
    cpu_ms: dict[str, float] = {}

    def run_stream_model(name: str, step_fn, ho_fn):
        t0 = time.perf_counter()
        ps = []
        for s in range(0, n_st, bs):
            e = min(s + bs, n_st)
            ps.append(step_fn(s, e))
        cpu_ms[name] = round((time.perf_counter() - t0) * 1000.0 / n_st, 3)
        preds_st[name] = np.concatenate(ps, axis=0)
        preds_ho[name] = {h_name: ho_fn(h_phi, h_m0) for h_name, h_phi, h_m0, _ in ho_list}

    # 0. Frozen Base
    preds_st["Frozen_Base"] = _sigmoid(st_m0) if task == "binary" else _softmax(st_m0)
    preds_ho["Frozen_Base"] = {
        h_name: (_sigmoid(h_m0) if task == "binary" else _softmax(h_m0)) for h_name, _, h_m0, _ in ho_list
    }
    cpu_ms["Frozen_Base"] = 0.0

    # 1. Label-Only Running Prior (hl=400 & cumulative)
    for hl_tag, hl_val in [("hl400", 400.0), ("cum", None)]:
        m = LabelOnlyRunningPrior(n_classes, half_life=hl_val)
        run_stream_model(
            f"LabelOnly_{hl_tag}",
            lambda s, e, m=m: (p := m.predict_proba(e - s), m.update(st_y_obs[s:e]))[0],
            lambda hp, hm, m=m: m.predict_proba(len(hm)),
        )

    # 2. Online Global Recalibration Only (hl=400 & hl=inf)
    recal_models = {}
    for hl_tag, hl_val in [("hl400", 400.0), ("nodecay", None)]:
        m = OnlineGlobalRecal(task, n_classes, half_life=hl_val)
        recal_models[hl_tag] = m
        run_stream_model(
            f"GlobalRecal_{hl_tag}",
            lambda s, e, m=m: (p := m.predict_proba(st_m0[s:e]), m.update(st_m0[s:e], st_y_obs[s:e]))[0],
            lambda hp, hm, m=m: m.predict_proba(hm),
        )

    # 3. Calibrated Linear Heads: z = a * m0 + W @ phi + b (Grid + Strictly Causal Selector!)
    grid_names = []
    for hl_tag, hl_val in [("nodecay", None), ("hl400", 400.0)]:
        for l2 in [0.5, 2.0, 10.0]:
            nm = f"CalLin_m0phi_{hl_tag}_l2_{l2:g}"
            grid_names.append(nm)
            m = CalibratedLinearHead(task, n_classes, l2_reg=l2, half_life=hl_val, use_m0=True)
            run_stream_model(
                nm,
                lambda s, e, m=m: (p := m.predict_proba(st_phi[s:e], st_m0[s:e]), m.update(st_phi[s:e], st_m0[s:e], st_y_obs[s:e]))[0],
                lambda hp, hm, m=m: m.predict_proba(hp, hm),
            )

    # Strictly causal prequential selector across the 6 CalLin configs (picks lowest cumulative NLL on past observed labels)
    cum_loss = np.zeros(len(grid_names), dtype=np.float64)
    causal_st = []
    for s in range(0, n_st, bs):
        e = min(s + bs, n_st)
        best_idx = int(np.argmin(cum_loss))
        causal_st.append(preds_st[grid_names[best_idx]][s:e])
        for gi, gname in enumerate(grid_names):
            pb = preds_st[gname][s:e]
            cum_loss[gi] += float((row_nll_bin(pb, st_y_obs[s:e]) if task == "binary" else row_nll_mc(pb, st_y_obs[s:e])).sum())
    best_final = int(np.argmin(cum_loss))
    preds_st["CalLin_m0phi_CausalSel"] = np.concatenate(causal_st, axis=0)
    preds_ho["CalLin_m0phi_CausalSel"] = {h_name: preds_ho[grid_names[best_final]][h_name] for h_name, _, _, _ in ho_list}
    cpu_ms["CalLin_m0phi_CausalSel"] = round(float(np.mean([cpu_ms[g] for g in grid_names])), 3)

    # 4. Pure Embedding Linear Probe (no m0 at all!)
    for hl_tag, hl_val in [("nodecay", None), ("hl400", 400.0)]:
        nm = f"CalLin_PhiOnly_{hl_tag}_l2_2"
        m = CalibratedLinearHead(task, n_classes, l2_reg=2.0, half_life=hl_val, use_m0=False)
        run_stream_model(
            nm,
            lambda s, e, m=m: (p := m.predict_proba(st_phi[s:e], st_m0[s:e]), m.update(st_phi[s:e], st_m0[s:e], st_y_obs[s:e]))[0],
            lambda hp, hm, m=m: m.predict_proba(hp, hm),
        )

    # 5. Plain Cosine kNN on phi (hl=400 & hl=inf) + Causal Blend(GlobalRecal, kNN)
    for hl_tag, hl_val in [("hl400", 400.0), ("nodecay", None)]:
        nm = f"PlainKNN_k32_{hl_tag}"
        m = PlainCosineKNN(task, n_classes, k=32, kappa=15.0, half_life=hl_val)
        run_stream_model(
            nm,
            lambda s, e, m=m: (p := m.predict_proba(st_phi[s:e]), m.update(st_phi[s:e], st_y_obs[s:e]))[0],
            lambda hp, hm, m=m: m.predict_proba(hp),
        )

    # Causal probability blend of GlobalRecal_hl400 and PlainKNN_k32_hl400 over alpha in {0.0, 0.25, 0.5, 0.75, 1.0}
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    a_loss = np.zeros(len(alphas), dtype=np.float64)
    blend_st = []
    p_rec = preds_st["GlobalRecal_hl400"]
    p_knn = preds_st["PlainKNN_k32_hl400"]
    for s in range(0, n_st, bs):
        e = min(s + bs, n_st)
        ai = int(np.argmin(a_loss))
        a = alphas[ai]
        blend_st.append((1.0 - a) * p_rec[s:e] + a * p_knn[s:e])
        for j, aj in enumerate(alphas):
            pb = (1.0 - aj) * p_rec[s:e] + aj * p_knn[s:e]
            a_loss[j] += float((row_nll_bin(pb, st_y_obs[s:e]) if task == "binary" else row_nll_mc(pb, st_y_obs[s:e])).sum())
    a_fin = alphas[int(np.argmin(a_loss))]
    preds_st["Blend_Recal_Plus_KNN"] = np.concatenate(blend_st, axis=0)
    preds_ho["Blend_Recal_Plus_KNN"] = {
        h_name: (1.0 - a_fin) * preds_ho["GlobalRecal_hl400"][h_name] + a_fin * preds_ho["PlainKNN_k32_hl400"][h_name]
        for h_name, _, _, _ in ho_list
    }
    cpu_ms["Blend_Recal_Plus_KNN"] = round(cpu_ms["GlobalRecal_hl400"] + cpu_ms["PlainKNN_k32_hl400"], 3)

    # 6. Optional: Recalibrated RAG-ICL (giving RAG-ICL the exact same GlobalRecal layer!)
    if extra_rag_m0 is not None:
        rag_st_m0, rag_ho_m0_list = extra_rag_m0
        preds_st["RAG_ICL_Raw"] = _sigmoid(rag_st_m0) if task == "binary" else _softmax(rag_st_m0)
        preds_ho["RAG_ICL_Raw"] = {
            h_name: (_sigmoid(rm0) if task == "binary" else _softmax(rm0))
            for (h_name, _, _, _), rm0 in zip(ho_list, rag_ho_m0_list)
        }
        cpu_ms["RAG_ICL_Raw"] = 0.0

        m_rr = OnlineGlobalRecal(task, n_classes, half_life=400.0)
        t0 = time.perf_counter()
        ps = []
        for s in range(0, n_st, bs):
            e = min(s + bs, n_st)
            ps.append(m_rr.predict_proba(rag_st_m0[s:e]))
            m_rr.update(rag_st_m0[s:e], st_y_obs[s:e])
        cpu_ms["RAG_ICL_Recal"] = round((time.perf_counter() - t0) * 1000.0 / n_st, 3)
        preds_st["RAG_ICL_Recal"] = np.concatenate(ps, axis=0)
        preds_ho["RAG_ICL_Recal"] = {
            h_name: m_rr.predict_proba(rm0) for (h_name, _, _, _), rm0 in zip(ho_list, rag_ho_m0_list)
        }

    # 7. Fixed Default U-RMA
    ad = RepresentationAdapter(task=task, n_classes=n_classes, metric="cosine", window_size=5000, k_neighbors=64)

    def _urma_pred(hp, hm):
        pr = ad.predict_proba(hp, hm)
        return pr[:, 1] if (task == "binary" and pr.ndim == 2) else pr

    run_stream_model(
        "U_RMA_Default",
        lambda s, e: (p := _urma_pred(st_phi[s:e], st_m0[s:e]), ad.update(st_phi[s:e], st_m0[s:e], st_y_obs[s:e]))[0],
        lambda hp, hm: _urma_pred(hp, hm),
    )

    # Summarize all methods + Paired Block-Bootstrap 95% CIs of U-RMA vs key simple baselines
    m_fn = metrics_bin if task == "binary" else metrics_mc
    boot_fn = block_bootstrap_diff_bin if task == "binary" else block_bootstrap_diff_mc
    y_ev = st_y_clean[eval_slice]

    summary: dict[str, Any] = {}
    for name in preds_st:
        rec = {
            "stream_eval": m_fn(preds_st[name][eval_slice], y_ev),
            "holdouts": {h_name: m_fn(preds_ho[name][h_name], h_y) for h_name, _, _, h_y in ho_list},
            "cpu_ms_per_q": cpu_ms[name],
        }
        summary[name] = rec

    # Identify best CalLin on stream_eval NLL (oracle) AND causal selector AND Blend_Recal_Plus_KNN
    best_lin_name = min(grid_names, key=lambda g: summary[g]["stream_eval"]["nll"])
    comparisons = {}
    compare_targets = ["GlobalRecal_hl400", "CalLin_m0phi_CausalSel", best_lin_name, "Blend_Recal_Plus_KNN", "PlainKNN_k32_hl400"]
    if extra_rag_m0 is not None:
        compare_targets.append("RAG_ICL_Recal")
    seen = set()
    for tgt in compare_targets:
        if tgt in seen:
            continue
        seen.add(tgt)
        comparisons[f"URMA_minus_{tgt}"] = {
            "stream_eval": boot_fn(preds_st["U_RMA_Default"][eval_slice], preds_st[tgt][eval_slice], y_ev),
            "holdouts": {
                h_name: boot_fn(preds_ho["U_RMA_Default"][h_name], preds_ho[tgt][h_name], h_y)
                for h_name, _, _, h_y in ho_list
            },
        }

    return {"methods": summary, "best_lin_oracle_cfg": best_lin_name, "paired_bootstrap_ci95": comparisons}


# ---------------------------------------------------------------------------
# Stream Runners
# ---------------------------------------------------------------------------
def run_qwen_streams() -> dict[str, Any]:
    print("\n" + "=" * 90)
    print("LOADING Qwen/Qwen2.5-3B-Instruct (BF16, pure black-box verbalizer logprobs)...")
    print("=" * 90)
    llm = BlackBoxLLM("Qwen/Qwen2.5-3B-Instruct")
    out: dict[str, Any] = {}

    # --- A. CivilComments Same-Style Switch (Clean + 15% Label Noise) ---
    ds = load_dataset("google/civil_comments", split="train[:15000]")
    rng = np.random.default_rng(777)
    texts_all = [r["text"] for r in ds]
    y_std_all = np.array([1 if r["toxicity"] >= 0.5 else 0 for r in ds], dtype=int)
    y_tgt_all = np.array([1 if (r["identity_attack"] >= 0.15 or r["threat"] >= 0.15) else 0 for r in ds], dtype=int)
    perm = rng.permutation(len(ds))
    n_p1, n_p2, n_ho = 256, 768, 320
    p1_idx, p2_idx, ho_idx = perm[:n_p1], perm[n_p1 : n_p1 + n_p2], perm[n_p1 + n_p2 : n_p1 + n_p2 + n_ho]
    stream_idx = np.concatenate([p1_idx, p2_idx])
    stream_texts = [texts_all[int(i)] for i in stream_idx]
    stream_y_clean = np.concatenate([y_std_all[p1_idx], y_tgt_all[p2_idx]])
    ho_texts = [texts_all[int(i)] for i in ho_idx]
    ho_y_tgt, ho_y_std = y_tgt_all[ho_idx], y_std_all[ho_idx]

    st_bge = embed_encoder("BAAI/bge-small-en-v1.5", stream_texts, pooling="cls")
    ho_bge = embed_encoder("BAAI/bge-small-en-v1.5", ho_texts, pooling="cls")
    v_ids = [llm.single_token_id("No"), llm.single_token_id("Yes")]
    st_z = llm.score_prompts([build_civil_prompt(t, []) for t in stream_texts], v_ids, batch_size=32, max_len=384)
    ho_z = llm.score_prompts([build_civil_prompt(t, []) for t in ho_texts], v_ids, batch_size=32, max_len=384)
    st_m0 = (st_z[:, 1] - st_z[:, 0]).astype(np.float64)
    ho_m0 = (ho_z[:, 1] - ho_z[:, 0]).astype(np.float64)

    for tag, noise_rate in [("qwen3b_civil_clean", 0.0), ("qwen3b_civil_noise15", 0.15)]:
        y_obs = stream_y_clean.copy()
        if noise_rate > 0.0:
            flips = np.random.default_rng(999).random(n_p2) < noise_rate
            y_obs[n_p1:] = np.where(flips, 1 - y_obs[n_p1:], y_obs[n_p1:])

        # Score RAG-ICL Recency k=5 causally so we can test RAG_ICL_Recal fairly!
        rag_m0_l = []
        mem_phi_l, mem_txt_l, mem_y_l, mem_t_l = [], [], [], []
        for s in range(0, len(stream_texts), 32):
            e = min(s + 32, len(stream_texts))
            mphi = np.vstack(mem_phi_l) if mem_phi_l else np.empty((0, st_bge.shape[1]), dtype=np.float32)
            my = np.concatenate(mem_y_l) if mem_y_l else np.empty((0,), dtype=int)
            mt = np.concatenate(mem_t_l) if mem_t_l else np.empty((0,), dtype=np.float64)
            shots = retrieve_shots_causal(st_bge[s:e], mphi, mem_txt_l, my, mt, float(s), k=5, half_life=400.0)
            lgs = llm.score_prompts([build_civil_prompt(stream_texts[s + j], shots[j]) for j in range(e - s)], v_ids, batch_size=16, max_len=1024)
            rag_m0_l.append((lgs[:, 1] - lgs[:, 0]).astype(np.float64))
            mem_phi_l.append(st_bge[s:e])
            mem_txt_l.extend(stream_texts[s:e])
            mem_y_l.append(y_obs[s:e])
            mem_t_l.append(np.arange(s, e, dtype=np.float64))
        ho_shots = retrieve_shots_causal(ho_bge, np.vstack(mem_phi_l), mem_txt_l, np.concatenate(mem_y_l), np.concatenate(mem_t_l), float(len(stream_texts)), k=5, half_life=400.0)
        ho_rag_lgs = llm.score_prompts([build_civil_prompt(ho_texts[j], ho_shots[j]) for j in range(len(ho_texts))], v_ids, batch_size=16, max_len=1024)
        rag_st_m0 = np.concatenate(rag_m0_l)
        rag_ho_m0 = (ho_rag_lgs[:, 1] - ho_rag_lgs[:, 0]).astype(np.float64)

        print(f"\n--- {tag} ---")
        res = evaluate_all_methods_on_stream(
            task="binary",
            n_classes=2,
            st_phi=st_bge,
            st_m0=st_m0,
            st_y_obs=y_obs,
            st_y_clean=stream_y_clean,
            ho_list=[("ho_tgt", ho_bge, ho_m0, ho_y_tgt), ("ho_std", ho_bge, ho_m0, ho_y_std)],
            eval_slice=slice(n_p1, n_p1 + n_p2),
            bs=32,
            extra_rag_m0=(rag_st_m0, [rag_ho_m0, rag_ho_m0]),
        )
        out[tag] = res
        print_binary_table(tag, res)

    # --- B. Qwen2.5-3B FinTwit (n=800) + Auditor (n=400) ---
    ds_ft = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    idx = np.random.default_rng(42).permutation(len(ds_ft))[:800]
    ft_texts = [ds_ft[int(i)]["text"] for i in idx]
    map_ft = {0: 1, 1: 0, 2: 2}
    ft_y = np.array([map_ft[int(ds_ft[int(i)]["label"])] for i in idx], dtype=int)

    ds_au = load_dataset("FinanceInc/auditor_sentiment", split="test")
    au_idx = np.random.default_rng(42).permutation(len(ds_au))[:400]
    au_texts = [ds_au[int(i)]["sentence"] for i in au_idx]
    map_au = {0: 1, 1: 2, 2: 0}
    au_y = np.array([map_au[int(ds_au[int(i)]["label"])] for i in au_idx], dtype=int)

    ft_bge = embed_encoder("BAAI/bge-small-en-v1.5", ft_texts, pooling="cls")
    au_bge = embed_encoder("BAAI/bge-small-en-v1.5", au_texts, pooling="cls")
    v3 = [llm.single_token_id("Positive"), llm.single_token_id("Negative"), llm.single_token_id("Neutral")]
    ft_m0 = llm.score_prompts([build_fintwit_prompt(t, []) for t in ft_texts], v3, batch_size=32, max_len=256).astype(np.float64)
    au_m0 = llm.score_prompts([build_fintwit_prompt(t, []) for t in au_texts], v3, batch_size=32, max_len=256).astype(np.float64)

    # RAG-ICL Cos k=5 on FinTwit for fair RAG_ICL_Recal comparison
    rag_l, mphi_l, mtxt_l, my_l, mt_l = [], [], [], [], []
    for s in range(0, len(ft_texts), 32):
        e = min(s + 32, len(ft_texts))
        mphi = np.vstack(mphi_l) if mphi_l else np.empty((0, ft_bge.shape[1]), dtype=np.float32)
        my = np.concatenate(my_l) if my_l else np.empty((0,), dtype=int)
        mt = np.concatenate(mt_l) if mt_l else np.empty((0,), dtype=np.float64)
        shots = retrieve_shots_causal(ft_bge[s:e], mphi, mtxt_l, my, mt, float(s), k=5, half_life=None)
        rag_l.append(llm.score_prompts([build_fintwit_prompt(ft_texts[s + j], shots[j]) for j in range(e - s)], v3, batch_size=16, max_len=768).astype(np.float64))
        mphi_l.append(ft_bge[s:e])
        mtxt_l.extend(ft_texts[s:e])
        my_l.append(ft_y[s:e])
        mt_l.append(np.arange(s, e, dtype=np.float64))
    au_shots = retrieve_shots_causal(au_bge, np.vstack(mphi_l), mtxt_l, np.concatenate(my_l), np.concatenate(mt_l), float(len(ft_texts)), k=5, half_life=None)
    rag_au_m0 = llm.score_prompts([build_fintwit_prompt(au_texts[j], au_shots[j]) for j in range(len(au_texts))], v3, batch_size=16, max_len=768).astype(np.float64)
    rag_ft_m0 = np.vstack(rag_l)

    print("\n--- qwen3b_fintwit_auditor ---")
    res_ft = evaluate_all_methods_on_stream(
        task="multiclass",
        n_classes=3,
        st_phi=ft_bge,
        st_m0=ft_m0,
        st_y_obs=ft_y,
        st_y_clean=ft_y,
        ho_list=[("auditor_ret", au_bge, au_m0, au_y)],
        eval_slice=slice(0, len(ft_y)),
        bs=32,
        extra_rag_m0=(rag_ft_m0, [rag_au_m0]),
    )
    out["qwen3b_fintwit_auditor"] = res_ft
    print_mc_table("qwen3b_fintwit_auditor", res_ft)

    del llm
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def run_finbert_streams(subset: str = "all") -> dict[str, Any]:
    print("\n" + "=" * 90)
    print(f"LOADING ProsusAI/finbert (FinTwit n=4,000 + Auditor n=969) — Matched Features Test ({subset})...")
    print("=" * 90)
    ds_ft = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    idx = np.random.default_rng(42).permutation(len(ds_ft))[:4000]
    ft_texts = [ds_ft[int(i)]["text"] for i in idx]
    map_ft = {0: 1, 1: 0, 2: 2}
    ft_y = np.array([map_ft[int(ds_ft[int(i)]["label"])] for i in idx], dtype=int)

    ds_au = load_dataset("FinanceInc/auditor_sentiment", split="test")
    au_texts = [r["sentence"] for r in ds_au]
    map_au = {0: 1, 1: 2, 2: 0}
    au_y = np.array([map_au[int(r["label"])] for r in ds_au], dtype=int)

    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    mdl = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").to(DEVICE).eval()

    def extract(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        lgs, cls_l = [], []
        for i in range(0, len(texts), 32):
            enc = tok(texts[i : i + 32], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
            o = mdl(**enc, output_hidden_states=True)
            lgs.append(o.logits.cpu().numpy().astype(np.float64))
            cls_l.append(o.hidden_states[-1][:, 0].cpu().numpy().astype(np.float32))
            del enc, o
        return np.vstack(lgs), _l2(np.vstack(cls_l))

    ft_m0, ft_cls = extract(ft_texts)
    au_m0, au_cls = extract(au_texts)
    del mdl
    torch.cuda.empty_cache()

    reps: list[tuple[str, np.ndarray, np.ndarray]] = []
    if subset in ("all", "ext"):
        ft_bge = embed_encoder("BAAI/bge-small-en-v1.5", ft_texts, pooling="cls")
        au_bge = embed_encoder("BAAI/bge-small-en-v1.5", au_texts, pooling="cls")
        ft_mini = embed_encoder("sentence-transformers/all-MiniLM-L6-v2", ft_texts, pooling="mean")
        au_mini = embed_encoder("sentence-transformers/all-MiniLM-L6-v2", au_texts, pooling="mean")
        reps.extend([
            ("finbert_decoupled_BGE33M", ft_bge, au_bge),
            ("finbert_decoupled_MiniLM22M", ft_mini, au_mini),
        ])
    if subset in ("all", "cls"):
        reps.append(("finbert_internal_cls768", ft_cls, au_cls))

    out: dict[str, Any] = {}
    for rep_name, st_phi, ho_phi in reps:
        print(f"\n--- {rep_name} ---")
        res = evaluate_all_methods_on_stream(
            task="multiclass",
            n_classes=3,
            st_phi=st_phi,
            st_m0=ft_m0,
            st_y_obs=ft_y,
            st_y_clean=ft_y,
            ho_list=[("auditor_ret", ho_phi, au_m0, au_y)],
            eval_slice=slice(0, len(ft_y)),
            bs=32,
        )
        out[rep_name] = res
        print_mc_table(rep_name, res)
    return out


def print_binary_table(title: str, res: dict[str, Any]) -> None:
    print(f"  {'Method':28s} | {'P2 NLL':>7s} {'P2 AUC':>7s} {'P2 ECE':>7s} | {'HO_tgt':>7s} {'HO_std':>7s} | {'ms/q':>6s}")
    print("  " + "-" * 82)
    for k, v in res["methods"].items():
        s = v["stream_eval"]
        ht = v["holdouts"]["ho_tgt"]
        hs = v["holdouts"]["ho_std"]
        print(f"  {k:28s} | {s['nll']:7.4f} {s['auroc']:7.4f} {s['ece']:7.4f} | {ht['auroc']:7.4f} {hs['auroc']:7.4f} | {v['cpu_ms_per_q']:6.3f}")
    print("  Paired Block-Bootstrap 95% CIs (U-RMA minus Baseline):")
    for ck, cv in res["paired_bootstrap_ci95"].items():
        se = cv["stream_eval"]
        ht = cv["holdouts"]["ho_tgt"]
        print(
            f"    {ck:36s} | P2 NLL {se['nll_diff']:+.4f} {se['nll_ci95']} | "
            f"P2 AUC {se['auroc_diff']:+.4f} {se['auroc_ci95']} | HO_tgt AUC {ht['auroc_diff']:+.4f} {ht['auroc_ci95']}"
        )


def print_mc_table(title: str, res: dict[str, Any]) -> None:
    print(f"  {'Method':28s} | {'FT NLL':>7s} {'FT Acc':>7s} {'FT F1':>7s} | {'AU NLL':>7s} {'AU Acc':>7s} | {'ms/q':>6s}")
    print("  " + "-" * 84)
    for k, v in res["methods"].items():
        s = v["stream_eval"]
        au = v["holdouts"]["auditor_ret"]
        print(f"  {k:28s} | {s['nll']:7.4f} {s['acc']*100:6.2f}% {s['f1']:7.4f} | {au['nll']:7.4f} {au['acc']*100:6.2f}% | {v['cpu_ms_per_q']:6.3f}")
    print("  Paired Block-Bootstrap 95% CIs (U-RMA minus Baseline):")
    for ck, cv in res["paired_bootstrap_ci95"].items():
        se = cv["stream_eval"]
        au = cv["holdouts"]["auditor_ret"]
        print(
            f"    {ck:36s} | FT NLL {se['nll_diff']:+.4f} {se['nll_ci95']} | "
            f"FT Acc {se['acc_diff']*100:+.2f}pp | AU Acc {au['acc_diff']*100:+.2f}pp {[round(x*100,2) for x in au['acc_ci95']]}"
        )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "qwen", "finbert", "finbert_ext", "finbert_cls"], default="all")
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if OUT_JSON.exists() and args.part != "all"
        else {}
    )
    results["protocol"] = "Threat-1 Missing-Baseline Kill-Test (PR #29 Audit Standard, block-bootstrap B=1000 block=32)"
    if args.part in ("all", "qwen"):
        results["qwen25_3b"] = run_qwen_streams()
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.part in ("all", "finbert"):
        results["finbert"] = run_finbert_streams("all")
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.part == "finbert_ext":
        results.setdefault("finbert", {}).update(run_finbert_streams("ext"))
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.part == "finbert_cls":
        results.setdefault("finbert", {}).update(run_finbert_streams("cls"))
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    results[f"wall_s_{args.part}"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL DONE ({args.part}) in {results[f'wall_s_{args.part}']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
