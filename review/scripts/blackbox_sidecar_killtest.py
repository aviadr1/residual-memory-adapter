"""Reviewer Threat-1 Kill-Test for Decoupled Black-Box Sidecars (PR #24 Gauntlet 2 + FinBERT).

Protocol (fixed before running):
  Re-runs PR #24's flagship black-box LLM benchmark (`Qwen/Qwen2.5-3B-Instruct` accessed
  purely via verbalizer logits `m0` + `BAAI/bge-small-en-v1.5` 33M external embeddings)
  and `ProsusAI/finbert -> FinTwit + Auditor` (both matched pre-pooler `cls` and decoupled
  `BGE-33M`), adding the missing simple baselines on the EXACT same `(m0, phi)` inputs:
    1. Constant_BaseRate: causal running class frequency (label-only sanity check)
    2. Frozen_Base: raw 0-shot / frozen model logits `m0`
    3. Global_Recal: 2-parameter causal online Platt / temperature scaling (`a * m0 + b`)
    4. Linear_PhiOnly_Causal: `phi @ W + b` alone (no `m0`, isolates external embedder)
    5. Calibrated_LinSidecar_Fixed: `a * m0 + phi @ W + b` (single fixed `hl=400, l2=2.0`)
    6. Calibrated_LinSidecar_Causal: `a * m0 + phi @ W + b` with causal Hedge over
       `(hl, l2) in {(400, 0.5), (400, 2.0), (400, 10.0), (inf, 0.5), (inf, 2.0), (inf, 10.0)}`
    7. Calibrated_kNN_Sidecar: causal cosine kNN (k=64) causally blended with `m0`
    8. Decoupled_URMA: `RepresentationAdapter` default configuration (unchanged from PR #24)
    9. RAG_ICL (raw) and RAG_ICL_Recal (causally recalibrated RAG-ICL logits) on Qwen2.5-3B

  Uncertainty:
    Paired block-bootstrap 95% CIs (B=2000, block size = batch size 32) on NLL and
    AUROC / Accuracy deltas for all head-to-head comparisons.

Usage:
    python review/scripts/blackbox_sidecar_killtest.py [out_json]
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from scipy.optimize import minimize
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from residual_memory_adapter.universal import RepresentationAdapter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_OUT = REPO / "review" / "results" / "blackbox_sidecar_killtest_results.json"


def _l2_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 0.0))
    return e / e.sum(axis=1, keepdims=True)


def row_nll_binary(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def row_nll_mc(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    pc = np.clip(probs, 1e-7, 1.0)
    pc = pc / pc.sum(axis=1, keepdims=True)
    return -np.log(pc[np.arange(len(y)), y])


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


def eval_binary(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    pred = (pc >= 0.5).astype(int)
    return {
        "n": int(len(y)),
        "acc": round(float(np.mean(pred == y)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "auroc": round(float(roc_auc_score(y, pc)) if len(np.unique(y)) > 1 else 0.5, 4),
        "nll": round(float(log_loss(y, pc, labels=[0, 1])), 4),
        "ece": round(ece_binary(pc, y), 4),
    }


def eval_mc(y: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pc = np.clip(probs, 1e-7, 1.0)
    pc = pc / pc.sum(axis=1, keepdims=True)
    pred = np.argmax(pc, axis=1)
    conf = pc.max(axis=1)
    corr = (pred == y).astype(np.float64)
    return {
        "n": int(len(y)),
        "acc": round(float(np.mean(pred == y)), 4),
        "f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "nll": round(float(np.mean(row_nll_mc(y, pc))), 4),
        "ece": round(ece_binary(conf, corr), 4),
    }


def paired_block_bootstrap_binary(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, block_size: int = 32, n_boot: int = 2000, seed: int = 12345
) -> dict[str, dict[str, float]]:
    n = len(y)
    n_blocks = max(1, (n + block_size - 1) // block_size)
    blocks = [np.arange(i * block_size, min((i + 1) * block_size, n)) for i in range(n_blocks)]
    la, lb = row_nll_binary(y, p_a), row_nll_binary(y, p_b)
    rng = np.random.default_rng(seed)
    d_nll = np.empty(n_boot, dtype=np.float64)
    d_auc = []
    for b in range(n_boot):
        idx = np.concatenate([blocks[k] for k in rng.integers(0, n_blocks, size=n_blocks)])
        d_nll[b] = float(np.mean(la[idx] - lb[idx]))
        yb = y[idx]
        if len(np.unique(yb)) > 1:
            d_auc.append(float(roc_auc_score(yb, p_a[idx]) - roc_auc_score(yb, p_b[idx])))
    d_auc_arr = np.asarray(d_auc, dtype=np.float64)
    return {
        "nll_delta": {
            "point": round(float(np.mean(la - lb)), 4),
            "ci95_lo": round(float(np.percentile(d_nll, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(d_nll, 97.5)), 4),
        },
        "auroc_delta": {
            "point": round(float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)), 4),
            "ci95_lo": round(float(np.percentile(d_auc_arr, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(d_auc_arr, 97.5)), 4),
        },
    }


def paired_block_bootstrap_mc(
    y: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray, block_size: int = 32, n_boot: int = 2000, seed: int = 12345
) -> dict[str, dict[str, float]]:
    n = len(y)
    n_blocks = max(1, (n + block_size - 1) // block_size)
    blocks = [np.arange(i * block_size, min((i + 1) * block_size, n)) for i in range(n_blocks)]
    la, lb = row_nll_mc(y, probs_a), row_nll_mc(y, probs_b)
    aa = (np.argmax(probs_a, axis=1) == y).astype(np.float64)
    ab = (np.argmax(probs_b, axis=1) == y).astype(np.float64)
    rng = np.random.default_rng(seed)
    d_nll = np.empty(n_boot, dtype=np.float64)
    d_acc = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([blocks[k] for k in rng.integers(0, n_blocks, size=n_blocks)])
        d_nll[b] = float(np.mean(la[idx] - lb[idx]))
        d_acc[b] = float(np.mean(aa[idx] - ab[idx]))
    return {
        "nll_delta": {
            "point": round(float(np.mean(la - lb)), 4),
            "ci95_lo": round(float(np.percentile(d_nll, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(d_nll, 97.5)), 4),
        },
        "acc_delta": {
            "point": round(float(np.mean(aa - ab)), 4),
            "ci95_lo": round(float(np.percentile(d_acc, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(d_acc, 97.5)), 4),
        },
    }


class CausalBaseRate:
    def __init__(self, task: str, n_classes: int, half_life: float = 400.0):
        self.task = task
        self.n_classes = n_classes
        self.half_life = half_life
        self._y: list[np.ndarray] = []
        self._t: list[np.ndarray] = []
        self._cursor = 0.0

    def predict_proba(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        n = len(phi)
        if not self._y:
            return np.full(n, 0.5) if self.task == "binary" else np.full((n, self.n_classes), 1.0 / self.n_classes)
        y = np.concatenate(self._y)
        t = np.concatenate(self._t)
        w = np.exp(-math.log(2.0) * np.maximum(t[-1] - t, 0.0) / self.half_life) if math.isfinite(self.half_life) else np.ones_like(t)
        if self.task == "binary":
            p = (float(np.dot(w, y)) + 1.0) / (float(w.sum()) + 2.0)
            return np.full(n, p, dtype=np.float64)
        counts = np.bincount(y.astype(int), weights=w, minlength=self.n_classes) + 1.0
        return np.tile((counts / counts.sum())[None, :], (n, 1))

    def update(self, phi: np.ndarray, m0: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        self._y.append(np.asarray(y))
        self._t.append(self._cursor + np.arange(n, dtype=np.float64))
        self._cursor += n


class CalibratedLinearSidecar:
    """Convex windowed linear sidecar: z = a * m0 + phi @ W + b (supports global_only or phi_only)."""

    def __init__(
        self,
        task: str,
        n_classes: int,
        half_life: float = 400.0,
        l2_reg: float = 2.0,
        window_size: int = 5000,
        global_only: bool = False,
        phi_only: bool = False,
    ):
        self.task = task
        self.n_classes = n_classes
        self.half_life = float(half_life)
        self.l2_reg = float(l2_reg)
        self.window_size = int(window_size)
        self.global_only = bool(global_only)
        self.phi_only = bool(phi_only)
        self._phi: list[np.ndarray] = []
        self._m0: list[np.ndarray] = []
        self._y: list[np.ndarray] = []
        self._t: list[np.ndarray] = []
        self._cursor = 0.0
        self._a: float = 0.0 if phi_only else 1.0
        self._W: np.ndarray | None = None
        self._b: np.ndarray | float | None = None

    def predict_proba(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        m0 = np.asarray(m0, dtype=np.float64)
        if self._b is None:
            if self.phi_only:
                n = len(phi)
                return np.full(n, 0.5) if self.task == "binary" else np.full((n, self.n_classes), 1.0 / self.n_classes)
            return sigmoid_np(m0) if self.task == "binary" else softmax_np(m0)
        if self.global_only:
            return sigmoid_np(self._a * m0 + float(self._b)) if self.task == "binary" else softmax_np(self._a * m0 + self._b[None, :])
        X = _l2_norm(phi).astype(np.float64)
        base = 0.0 if self.phi_only else self._a * m0
        return sigmoid_np(base + X @ self._W + float(self._b)) if self.task == "binary" else softmax_np(base + X @ self._W + self._b[None, :])

    def update(self, phi: np.ndarray, m0: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        self._phi.append(_l2_norm(phi))
        self._m0.append(np.asarray(m0, dtype=np.float32))
        self._y.append(np.asarray(y))
        self._t.append(self._cursor + np.arange(n, dtype=np.float64))
        self._cursor += n
        Phi = np.concatenate(self._phi, axis=0)[-self.window_size :]
        M0 = np.concatenate(self._m0, axis=0)[-self.window_size :]
        Y = np.concatenate(self._y, axis=0)[-self.window_size :]
        T = np.concatenate(self._t, axis=0)[-self.window_size :]
        self._phi, self._m0, self._y, self._t = [Phi], [M0], [Y], [T]

        if math.isfinite(self.half_life):
            w = np.exp(-math.log(2.0) * np.maximum(T[-1] - T, 0.0) / self.half_life).astype(np.float64)
            active = w >= 1e-4 * float(w.max())
            Phi, M0, Y, w = Phi[active], M0[active], Y[active], w[active]
        else:
            w = np.ones(len(Y), dtype=np.float64)

        if self.task == "binary":
            self._fit_binary(Phi.astype(np.float64), M0.astype(np.float64), Y.astype(np.float64), w)
        else:
            self._fit_mc_lbfgs(Phi.astype(np.float64), M0.astype(np.float64), Y.astype(np.int64), w)

    def _fit_binary(self, X: np.ndarray, m0: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
        if self.global_only:
            x0 = np.array([self._a, 0.0 if self._b is None else float(self._b)], dtype=np.float64)

            def fg_g(th):
                a, b = th[0], th[1]
                z = a * m0 + b
                loss = float(np.dot(w, np.logaddexp(0.0, z) - y * z)) + 0.005 * (a - 1.0) ** 2 + 0.005 * b * b
                d = w * (sigmoid_np(z) - y)
                return loss, np.array([float(np.dot(d, m0)) + 0.01 * (a - 1.0), float(d.sum()) + 0.01 * b])

            res = minimize(fg_g, x0, jac=True, method="L-BFGS-B", options={"maxiter": 40, "ftol": 1e-11})
            self._a, self._b = float(res.x[0]), float(res.x[1])
            return

        d = X.shape[1]
        lam = self.l2_reg
        if self.phi_only:
            x0 = np.zeros(d + 1, dtype=np.float64)
            if self._W is not None:
                x0[:d], x0[d] = self._W, float(self._b)

            def fg_p(th):
                W, b = th[:d], th[d]
                z = X @ W + b
                loss = float(np.dot(w, np.logaddexp(0.0, z) - y * z)) + 0.5 * lam * float(np.dot(W, W)) + 0.005 * b * b
                diff = w * (sigmoid_np(z) - y)
                return loss, np.append(X.T @ diff + lam * W, float(diff.sum()) + 0.01 * b)

            res = minimize(fg_p, x0, jac=True, method="L-BFGS-B", options={"maxiter": 50, "ftol": 1e-11})
            self._a = 0.0
            self._W, self._b = res.x[:d].copy(), float(res.x[d])
            return

        x0 = np.zeros(d + 2, dtype=np.float64)
        x0[d] = self._a
        if self._W is not None:
            x0[:d], x0[d + 1] = self._W, float(self._b)

        def fg(th):
            W, a, b = th[:d], th[d], th[d + 1]
            z = a * m0 + X @ W + b
            loss = (
                float(np.dot(w, np.logaddexp(0.0, z) - y * z))
                + 0.5 * lam * float(np.dot(W, W))
                + 0.005 * (a - 1.0) ** 2
                + 0.005 * b * b
            )
            diff = w * (sigmoid_np(z) - y)
            return loss, np.concatenate([X.T @ diff + lam * W, [float(np.dot(diff, m0)) + 0.01 * (a - 1.0), float(diff.sum()) + 0.01 * b]])

        res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 50, "ftol": 1e-11})
        self._W, self._a, self._b = res.x[:d].copy(), float(res.x[d]), float(res.x[d + 1])

    def _fit_mc_lbfgs(self, X: np.ndarray, m0: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
        """Exact float64 L-BFGS-B for small-C multiclass (C=3)."""
        C = self.n_classes
        Y_oh = np.zeros((len(y), C), dtype=np.float64)
        Y_oh[np.arange(len(y)), y] = 1.0

        if self.global_only:
            x0 = np.zeros(1 + C, dtype=np.float64)
            x0[0] = self._a
            if self._b is not None:
                x0[1:] = self._b

            def fg_g(th):
                a, b = th[0], th[1:]
                logits = a * m0 + b[None, :]
                lse = np.logaddexp.reduce(logits, axis=1)
                probs = softmax_np(logits)
                loss = float(np.dot(w, lse - np.sum(Y_oh * logits, axis=1))) + 0.005 * (a - 1.0) ** 2 + 0.005 * float(np.dot(b, b))
                diff = (probs - Y_oh) * w[:, None]
                ga = float(np.sum(diff * m0)) + 0.01 * (a - 1.0)
                gb = diff.sum(axis=0) + 0.01 * b
                return loss, np.concatenate([[ga], gb])

            res = minimize(fg_g, x0, jac=True, method="L-BFGS-B", options={"maxiter": 50, "ftol": 1e-11})
            self._a = float(res.x[0])
            b = res.x[1:].copy()
            self._b = b - b.mean()
            return

        d = X.shape[1]
        lam = self.l2_reg
        n_w = d * C
        if self.phi_only:
            x0 = np.zeros(n_w + C, dtype=np.float64)
            if self._W is not None:
                x0[:n_w] = self._W.ravel()
                x0[n_w:] = self._b

            def fg_p(th):
                W = th[:n_w].reshape(d, C)
                b = th[n_w:]
                logits = X @ W + b[None, :]
                lse = np.logaddexp.reduce(logits, axis=1)
                probs = softmax_np(logits)
                loss = float(np.dot(w, lse - np.sum(Y_oh * logits, axis=1))) + 0.5 * lam * float(np.sum(W * W)) + 0.005 * float(np.dot(b, b))
                diff = (probs - Y_oh) * w[:, None]
                gW = (X.T @ diff + lam * W).ravel()
                gb = diff.sum(axis=0) + 0.01 * b
                return loss, np.concatenate([gW, gb])

            res = minimize(fg_p, x0, jac=True, method="L-BFGS-B", options={"maxiter": 50, "ftol": 1e-11})
            W = res.x[:n_w].reshape(d, C)
            b = res.x[n_w:].copy()
            self._a = 0.0
            self._W = W - W.mean(axis=1, keepdims=True)
            self._b = b - b.mean()
            return

        x0 = np.zeros(n_w + 1 + C, dtype=np.float64)
        x0[n_w] = self._a
        if self._W is not None:
            x0[:n_w] = self._W.ravel()
            x0[n_w + 1 :] = self._b

        def fg(th):
            W = th[:n_w].reshape(d, C)
            a = th[n_w]
            b = th[n_w + 1 :]
            logits = a * m0 + X @ W + b[None, :]
            lse = np.logaddexp.reduce(logits, axis=1)
            probs = softmax_np(logits)
            loss = (
                float(np.dot(w, lse - np.sum(Y_oh * logits, axis=1)))
                + 0.5 * lam * float(np.sum(W * W))
                + 0.005 * (a - 1.0) ** 2
                + 0.005 * float(np.dot(b, b))
            )
            diff = (probs - Y_oh) * w[:, None]
            gW = (X.T @ diff + lam * W).ravel()
            ga = float(np.sum(diff * m0)) + 0.01 * (a - 1.0)
            gb = diff.sum(axis=0) + 0.01 * b
            return loss, np.concatenate([gW, [ga], gb])

        res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 50, "ftol": 1e-11})
        W = res.x[:n_w].reshape(d, C)
        self._a = float(res.x[n_w])
        b = res.x[n_w + 1 :].copy()
        self._W = W - W.mean(axis=1, keepdims=True)
        self._b = b - b.mean()


class CausalHedgeEnsemble:
    def __init__(self, experts: list, task: str, eta: float = 0.15, rho: float = 0.996, alpha: float = 5e-4):
        self.experts = experts
        self.task = task
        self.eta = eta
        self.rho = rho
        self.alpha = alpha
        self.log_w = np.zeros(len(experts), dtype=np.float64)

    def _w(self) -> np.ndarray:
        lw = self.log_w - self.log_w.max()
        w = np.exp(lw)
        return w / w.sum()

    def predict_proba(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        w = self._w()
        return sum(wi * ex.predict_proba(phi, m0) for wi, ex in zip(w, self.experts))

    def update(self, phi: np.ndarray, m0: np.ndarray, y: np.ndarray) -> None:
        preds = [ex.predict_proba(phi, m0) for ex in self.experts]
        n = len(y)
        losses = np.array(
            [float(np.sum(row_nll_binary(y, pk) if self.task == "binary" else row_nll_mc(y, pk))) for pk in preds],
            dtype=np.float64,
        )
        lw = (self.rho ** n) * self.log_w - self.eta * losses
        lw -= lw.max()
        w = np.exp(lw)
        w /= w.sum()
        eps = 1.0 - (1.0 - self.alpha) ** n
        w = (1.0 - eps) * w + eps / len(self.experts)
        self.log_w = np.log(np.clip(w, 1e-15, 1.0))
        for ex in self.experts:
            ex.update(phi, m0, y)


class CalibratedKNNSidecar:
    """Plain cosine kNN on phi blended causally with m0 via 3-param online recalibration."""

    def __init__(self, task: str, n_classes: int, k: int = 64, half_life: float = 800.0, temp: float = 15.0, window_size: int = 5000):
        self.task = task
        self.n_classes = n_classes
        self.k = k
        self.half_life = half_life
        self.temp = temp
        self.window_size = window_size
        self._phi: list[np.ndarray] = []
        self._y: list[np.ndarray] = []
        self._t: list[np.ndarray] = []
        self._cursor = 0.0
        self._hm0: list[np.ndarray] = []
        self._hmk: list[np.ndarray] = []
        self._hy: list[np.ndarray] = []
        self._ht: list[np.ndarray] = []
        self._a = 1.0
        self._c = 0.0
        self._b: np.ndarray | float = 0.0 if task == "binary" else np.zeros(n_classes, dtype=np.float64)

    def _knn_logits(self, phi: np.ndarray) -> np.ndarray:
        X = _l2_norm(phi)
        n = len(X)
        if not self._phi:
            return np.zeros(n) if self.task == "binary" else np.zeros((n, self.n_classes))
        Phi, Y, T = self._phi[0], self._y[0], self._t[0]
        sims = X @ Phi.T
        kk = min(self.k, len(Y))
        idx = np.argpartition(sims, -kk, axis=1)[:, -kk:]
        top_s = np.take_along_axis(sims, idx, axis=1)
        decay = np.exp(-math.log(2.0) * np.maximum(self._cursor - T[idx], 0.0) / self.half_life)
        w = np.exp(self.temp * (top_s - top_s.max(axis=1, keepdims=True))) * decay
        top_y = Y[idx]
        if self.task == "binary":
            prior = (float(Y.mean()) + 0.05) / 1.1
            p = np.clip(((w * top_y).sum(axis=1) + 2.0 * prior) / (w.sum(axis=1) + 2.0), 1e-4, 1.0 - 1e-4)
            return np.log(p / (1.0 - p))
        probs = np.full((n, self.n_classes), 0.1 / self.n_classes, dtype=np.float64)
        for j in range(kk):
            np.add.at(probs, (np.arange(n), top_y[:, j].astype(int)), w[:, j])
        probs /= probs.sum(axis=1, keepdims=True)
        return np.log(np.clip(probs, 1e-5, 1.0))

    def predict_proba(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        m0 = np.asarray(m0, dtype=np.float64)
        mk = self._knn_logits(phi)
        if self.task == "binary":
            return sigmoid_np(self._a * m0 + self._c * mk + float(self._b))
        return softmax_np(self._a * m0 + self._c * mk + self._b[None, :])

    def update(self, phi: np.ndarray, m0: np.ndarray, y: np.ndarray) -> None:
        mk = self._knn_logits(phi)
        n = len(y)
        t_arr = self._cursor + np.arange(n, dtype=np.float64)
        self._hm0.append(np.asarray(m0, dtype=np.float64))
        self._hmk.append(mk)
        self._hy.append(np.asarray(y))
        self._ht.append(t_arr)

        self._phi.append(_l2_norm(phi))
        self._y.append(np.asarray(y))
        self._t.append(t_arr)
        self._cursor += n
        Phi = np.concatenate(self._phi, axis=0)[-self.window_size :]
        Y = np.concatenate(self._y, axis=0)[-self.window_size :]
        T = np.concatenate(self._t, axis=0)[-self.window_size :]
        self._phi, self._y, self._t = [Phi], [Y], [T]

        if len(self._hy) >= 2:
            hm0 = np.concatenate(self._hm0[1:], axis=0)[-self.window_size :]
            hmk = np.concatenate(self._hmk[1:], axis=0)[-self.window_size :]
            hy = np.concatenate(self._hy[1:], axis=0)[-self.window_size :]
            ht = np.concatenate(self._ht[1:], axis=0)[-self.window_size :]
            w = np.exp(-math.log(2.0) * np.maximum(ht[-1] - ht, 0.0) / 800.0)
            if self.task == "binary":
                x0 = np.array([self._a, self._c, float(self._b)], dtype=np.float64)

                def fg(th):
                    a, c, b = th
                    z = a * hm0 + c * hmk + b
                    loss = float(np.dot(w, np.logaddexp(0.0, z) - hy * z)) + 0.01 * ((a - 1.0) ** 2 + c * c + b * b)
                    d = w * (sigmoid_np(z) - hy)
                    return loss, np.array(
                        [
                            float(np.dot(d, hm0)) + 0.02 * (a - 1.0),
                            float(np.dot(d, hmk)) + 0.02 * c,
                            float(d.sum()) + 0.02 * b,
                        ]
                    )

                res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 40})
                self._a, self._c, self._b = float(res.x[0]), float(res.x[1]), float(res.x[2])
            else:
                C = self.n_classes
                Y_oh = np.zeros((len(hy), C), dtype=np.float64)
                Y_oh[np.arange(len(hy)), hy.astype(int)] = 1.0
                x0 = np.concatenate([[self._a, self._c], self._b])

                def fg_m(th):
                    a, c, b = th[0], th[1], th[2:]
                    logits = a * hm0 + c * hmk + b[None, :]
                    lse = np.logaddexp.reduce(logits, axis=1)
                    probs = softmax_np(logits)
                    loss = (
                        float(np.dot(w, lse - np.sum(Y_oh * logits, axis=1)))
                        + 0.01 * ((a - 1.0) ** 2 + c * c + float(np.dot(b, b)))
                    )
                    d = (probs - Y_oh) * w[:, None]
                    return loss, np.concatenate(
                        [
                            [float(np.sum(d * hm0)) + 0.02 * (a - 1.0), float(np.sum(d * hmk)) + 0.02 * c],
                            d.sum(axis=0) + 0.02 * b,
                        ]
                    )

                res = minimize(fg_m, x0, jac=True, method="L-BFGS-B", options={"maxiter": 40})
                self._a, self._c = float(res.x[0]), float(res.x[1])
                b = res.x[2:].copy()
                self._b = b - b.mean()


def make_sidecar_suite(task: str, n_classes: int) -> list[tuple[str, object]]:
    recal_grid = [CalibratedLinearSidecar(task, n_classes, half_life=hl, global_only=True) for hl in (400.0, float("inf"))]
    lin_grid = [
        CalibratedLinearSidecar(task, n_classes, half_life=hl, l2_reg=l2)
        for hl in (400.0, float("inf"))
        for l2 in (0.5, 2.0, 10.0)
    ]
    phi_grid = [
        CalibratedLinearSidecar(task, n_classes, half_life=hl, l2_reg=l2, phi_only=True)
        for hl in (400.0, float("inf"))
        for l2 in (0.5, 2.0, 10.0)
    ]
    return [
        ("Constant_BaseRate", CausalBaseRate(task, n_classes, half_life=400.0)),
        ("Global_Recal", CausalHedgeEnsemble(recal_grid, task)),
        ("Linear_PhiOnly_Causal", CausalHedgeEnsemble(phi_grid, task)),
        ("Calibrated_LinSidecar_Fixed", CalibratedLinearSidecar(task, n_classes, half_life=400.0, l2_reg=2.0)),
        ("Calibrated_LinSidecar_Causal", CausalHedgeEnsemble(lin_grid, task)),
        ("Calibrated_kNN_Sidecar", CalibratedKNNSidecar(task, n_classes, k=64, half_life=800.0)),
        ("Decoupled_URMA", RepresentationAdapter(task=task, n_classes=n_classes if task == "multiclass" else None, metric="cosine", window_size=5000, k_neighbors=64)),
    ]


@torch.no_grad()
def embed_bge(texts: list[str], batch_size: int = 128) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    mdl = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").to(DEVICE).eval()
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
        outs.append(mdl(**enc).last_hidden_state[:, 0].cpu().numpy().astype(np.float32))
    del mdl
    torch.cuda.empty_cache()
    return _l2_norm(np.concatenate(outs, axis=0))


class BlackBoxLLM:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-3B-Instruct"):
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
    def score_prompts(self, prompts: list[str], v_ids: list[int], batch_size: int = 16, max_len: int = 1024) -> np.ndarray:
        outs = []
        for i in range(0, len(prompts), batch_size):
            enc = self.tok(prompts[i : i + batch_size], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(self.mdl.device)
            logits = self.mdl(**enc).logits[:, -1, v_ids].float().cpu().numpy()
            outs.append(logits)
        return np.vstack(outs)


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
        parts.append(f"<|im_start|>user\nComment: {trunc_text(txt)}\nViolates policy?<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n{'Yes' if lbl == 1 else 'No'}<|im_end|>\n")
    parts.append(f"<|im_start|>user\nComment: {trunc_text(query)}\nViolates policy?<|im_end|>\n<|im_start|>assistant\n")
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
    parts.append(f"<|im_start|>user\nText: {trunc_text(query)}\nSentiment:<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)


def retrieve_shots_causal(q_phi, mem_phi, mem_texts, mem_y, mem_t, cur_t: float, k: int = 5, half_life: float | None = None):
    if not mem_texts:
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


def run_qwen_civil(llm: BlackBoxLLM, bs: int = 32, noise_rate: float = 0.0, run_rag: bool = True) -> dict:
    tag = "clean" if noise_rate == 0.0 else f"noise{int(noise_rate * 100)}"
    print(f"\n{'=' * 78}\nQWEN2.5-3B CIVILCOMMENTS ({tag})\n{'=' * 78}")
    ds = load_dataset("google/civil_comments", split="train[:15000]")
    rng = np.random.default_rng(777)
    texts_all = [r["text"] for r in ds]
    y_std_all = np.array([1 if r["toxicity"] >= 0.5 else 0 for r in ds], dtype=int)
    y_tgt_all = np.array([1 if (r["identity_attack"] >= 0.15 or r["threat"] >= 0.15) else 0 for r in ds], dtype=int)
    perm = rng.permutation(len(ds))

    n_p1, n_p2, n_ho = 256, 768, 320
    p1_idx = perm[:n_p1]
    p2_idx = perm[n_p1 : n_p1 + n_p2]
    ho_idx = perm[n_p1 + n_p2 : n_p1 + n_p2 + n_ho]
    stream_idx = np.concatenate([p1_idx, p2_idx])
    stream_texts = [texts_all[int(i)] for i in stream_idx]
    stream_y_clean = np.concatenate([y_std_all[p1_idx], y_tgt_all[p2_idx]])
    stream_y_obs = stream_y_clean.copy()
    if noise_rate > 0.0:
        flips = np.random.default_rng(999).random(n_p2) < noise_rate
        stream_y_obs[n_p1:] = np.where(flips, 1 - stream_y_obs[n_p1:], stream_y_obs[n_p1:])
    ho_texts = [texts_all[int(i)] for i in ho_idx]
    ho_y_tgt = y_tgt_all[ho_idx]
    ho_y_std = y_std_all[ho_idx]

    st_bge = embed_bge(stream_texts)
    ho_bge = embed_bge(ho_texts)
    v_ids = [llm.single_token_id("No"), llm.single_token_id("Yes")]

    st_zl = llm.score_prompts([build_civil_prompt(t, []) for t in stream_texts], v_ids, batch_size=32, max_len=384)
    ho_zl = llm.score_prompts([build_civil_prompt(t, []) for t in ho_texts], v_ids, batch_size=32, max_len=384)
    st_m0 = (st_zl[:, 1] - st_zl[:, 0]).astype(np.float64)
    ho_m0 = (ho_zl[:, 1] - ho_zl[:, 0]).astype(np.float64)

    metrics = {}
    p2_store, ho_store = {}, {}
    p0_st, p0_ho = sigmoid_np(st_m0), sigmoid_np(ho_m0)
    p2_store["Frozen_0Shot"], ho_store["Frozen_0Shot"] = p0_st[n_p1:], p0_ho
    metrics["Frozen_0Shot"] = {
        "p2": eval_binary(stream_y_clean[n_p1:], p0_st[n_p1:]),
        "ho_tgt": eval_binary(ho_y_tgt, p0_ho),
        "ho_std": eval_binary(ho_y_std, p0_ho),
    }

    for name, mdl in make_sidecar_suite("binary", 2):
        t0 = time.perf_counter()
        preds = np.zeros(len(stream_texts), dtype=np.float64)
        for s in range(0, len(stream_texts), bs):
            e = min(s + bs, len(stream_texts))
            pr = mdl.predict_proba(st_bge[s:e], st_m0[s:e])
            preds[s:e] = pr[:, 1] if pr.ndim == 2 else pr
            mdl.update(st_bge[s:e], st_m0[s:e], stream_y_obs[s:e])
        cpu_ms = (time.perf_counter() - t0) * 1000.0 / len(stream_texts)
        pr_ho = mdl.predict_proba(ho_bge, ho_m0)
        p_ho = pr_ho[:, 1] if pr_ho.ndim == 2 else pr_ho
        p2_store[name], ho_store[name] = preds[n_p1:], p_ho
        metrics[name] = {
            "p2": eval_binary(stream_y_clean[n_p1:], preds[n_p1:]),
            "ho_tgt": eval_binary(ho_y_tgt, p_ho),
            "ho_std": eval_binary(ho_y_std, p_ho),
            "cpu_ms_per_q": round(cpu_ms, 3),
        }
        r = metrics[name]
        print(
            f"  {name:29s} | P2 NLL={r['p2']['nll']:.4f} AUC={r['p2']['auroc']:.4f} "
            f"| HO_tgt NLL={r['ho_tgt']['nll']:.4f} AUC={r['ho_tgt']['auroc']:.4f} | {cpu_ms:.3f}ms/q"
        )

    if run_rag:
        rag_m_list = []
        mem_phi_l, mem_txt_l, mem_y_l, mem_t_l = [], [], [], []
        recal_rag = CausalHedgeEnsemble(
            [CalibratedLinearSidecar("binary", 2, half_life=hl, global_only=True) for hl in (400.0, float("inf"))], "binary"
        )
        rag_recal_preds = np.zeros(len(stream_texts), dtype=np.float64)
        for s in range(0, len(stream_texts), bs):
            e = min(s + bs, len(stream_texts))
            mem_phi = np.vstack(mem_phi_l) if mem_phi_l else np.empty((0, st_bge.shape[1]), dtype=np.float32)
            mem_y = np.concatenate(mem_y_l) if mem_y_l else np.empty((0,), dtype=int)
            mem_t = np.concatenate(mem_t_l) if mem_t_l else np.empty((0,), dtype=np.float64)
            shots = retrieve_shots_causal(st_bge[s:e], mem_phi, mem_txt_l, mem_y, mem_t, float(s), k=5, half_life=400.0)
            lgs = llm.score_prompts([build_civil_prompt(stream_texts[s + j], shots[j]) for j in range(e - s)], v_ids, batch_size=16, max_len=1024)
            m_rag = (lgs[:, 1] - lgs[:, 0]).astype(np.float64)
            rag_m_list.append(m_rag)
            rag_recal_preds[s:e] = recal_rag.predict_proba(st_bge[s:e], m_rag)
            recal_rag.update(st_bge[s:e], m_rag, stream_y_obs[s:e])
            mem_phi_l.append(st_bge[s:e])
            mem_txt_l.extend(stream_texts[s:e])
            mem_y_l.append(stream_y_obs[s:e])
            mem_t_l.append(np.arange(s, e, dtype=np.float64))

        ho_shots = retrieve_shots_causal(ho_bge, np.vstack(mem_phi_l), mem_txt_l, np.concatenate(mem_y_l), np.concatenate(mem_t_l), float(len(stream_texts)), k=5, half_life=400.0)
        ho_lgs = llm.score_prompts([build_civil_prompt(ho_texts[j], ho_shots[j]) for j in range(len(ho_texts))], v_ids, batch_size=16, max_len=1024)
        ho_m_rag = (ho_lgs[:, 1] - ho_lgs[:, 0]).astype(np.float64)
        rag_raw_st, rag_raw_ho = sigmoid_np(np.concatenate(rag_m_list)), sigmoid_np(ho_m_rag)
        rag_rec_ho = recal_rag.predict_proba(ho_bge, ho_m_rag)
        for rname, pst, pho in [("RAG_ICL_Recency_Raw", rag_raw_st, rag_raw_ho), ("RAG_ICL_Recency_Recal", rag_recal_preds, rag_rec_ho)]:
            p2_store[rname], ho_store[rname] = pst[n_p1:], pho
            metrics[rname] = {
                "p2": eval_binary(stream_y_clean[n_p1:], pst[n_p1:]),
                "ho_tgt": eval_binary(ho_y_tgt, pho),
                "ho_std": eval_binary(ho_y_std, pho),
            }
            r = metrics[rname]
            print(f"  {rname:29s} | P2 NLL={r['p2']['nll']:.4f} AUC={r['p2']['auroc']:.4f} | HO_tgt NLL={r['ho_tgt']['nll']:.4f} AUC={r['ho_tgt']['auroc']:.4f}")

    ci_p2, ci_ho = {}, {}
    cmps = ["Global_Recal", "Linear_PhiOnly_Causal", "Calibrated_LinSidecar_Fixed", "Calibrated_LinSidecar_Causal", "Calibrated_kNN_Sidecar"]
    if run_rag:
        cmps.append("RAG_ICL_Recency_Recal")
    for c in cmps:
        ci_p2[f"URMA_minus_{c}"] = paired_block_bootstrap_binary(stream_y_clean[n_p1:], p2_store["Decoupled_URMA"], p2_store[c], block_size=bs)
        ci_ho[f"URMA_minus_{c}"] = paired_block_bootstrap_binary(ho_y_tgt, ho_store["Decoupled_URMA"], ho_store[c], block_size=bs)
    ci_p2["CalLinCausal_minus_GlobalRecal"] = paired_block_bootstrap_binary(stream_y_clean[n_p1:], p2_store["Calibrated_LinSidecar_Causal"], p2_store["Global_Recal"], block_size=bs)
    ci_ho["CalLinCausal_minus_GlobalRecal"] = paired_block_bootstrap_binary(ho_y_tgt, ho_store["Calibrated_LinSidecar_Causal"], ho_store["Global_Recal"], block_size=bs)
    if run_rag:
        ci_p2["CalLinCausal_minus_RAGRecal"] = paired_block_bootstrap_binary(stream_y_clean[n_p1:], p2_store["Calibrated_LinSidecar_Causal"], p2_store["RAG_ICL_Recency_Recal"], block_size=bs)
        ci_ho["CalLinCausal_minus_RAGRecal"] = paired_block_bootstrap_binary(ho_y_tgt, ho_store["Calibrated_LinSidecar_Causal"], ho_store["RAG_ICL_Recency_Recal"], block_size=bs)
    return {"metrics": metrics, "p2_block_bootstrap_95ci": ci_p2, "ho_tgt_block_bootstrap_95ci": ci_ho}


def run_qwen_fintwit(llm: BlackBoxLLM, bs: int = 32) -> dict:
    print(f"\n{'=' * 78}\nQWEN2.5-3B FINTWIT (n=800) + AUDITOR RETENTION (n=400)\n{'=' * 78}")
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

    ft_bge, au_bge = embed_bge(ft_texts), embed_bge(au_texts)
    v_ids = [llm.single_token_id("Positive"), llm.single_token_id("Negative"), llm.single_token_id("Neutral")]
    ft_m0 = llm.score_prompts([build_fintwit_prompt(t, []) for t in ft_texts], v_ids, batch_size=32, max_len=256).astype(np.float64)
    au_m0 = llm.score_prompts([build_fintwit_prompt(t, []) for t in au_texts], v_ids, batch_size=32, max_len=256).astype(np.float64)

    metrics = {}
    ft_store, au_store = {}, {}
    ft_store["Frozen_0Shot"], au_store["Frozen_0Shot"] = softmax_np(ft_m0), softmax_np(au_m0)
    metrics["Frozen_0Shot"] = {"fintwit": eval_mc(ft_y, ft_store["Frozen_0Shot"]), "auditor_ret": eval_mc(au_y, au_store["Frozen_0Shot"])}

    for name, mdl in make_sidecar_suite("multiclass", 3):
        t0 = time.perf_counter()
        preds = np.zeros((len(ft_texts), 3), dtype=np.float64)
        for s in range(0, len(ft_texts), bs):
            e = min(s + bs, len(ft_texts))
            preds[s:e] = mdl.predict_proba(ft_bge[s:e], ft_m0[s:e])
            mdl.update(ft_bge[s:e], ft_m0[s:e], ft_y[s:e])
        cpu_ms = (time.perf_counter() - t0) * 1000.0 / len(ft_texts)
        p_au = mdl.predict_proba(au_bge, au_m0)
        ft_store[name], au_store[name] = preds, p_au
        metrics[name] = {"fintwit": eval_mc(ft_y, preds), "auditor_ret": eval_mc(au_y, p_au), "cpu_ms_per_q": round(cpu_ms, 3)}
        r = metrics[name]
        print(f"  {name:29s} | FT Acc={r['fintwit']['acc']:.4f} NLL={r['fintwit']['nll']:.4f} | AU Acc={r['auditor_ret']['acc']:.4f} NLL={r['auditor_ret']['nll']:.4f} | {cpu_ms:.3f}ms/q")

    # RAG-ICL Cosine k=5 + Recalibrated RAG-ICL
    rag_l, mem_phi_l, mem_txt_l, mem_y_l, mem_t_l = [], [], [], [], []
    recal_rag = CausalHedgeEnsemble([CalibratedLinearSidecar("multiclass", 3, half_life=hl, global_only=True) for hl in (400.0, float("inf"))], "multiclass")
    rag_rec_p = np.zeros((len(ft_texts), 3), dtype=np.float64)
    for s in range(0, len(ft_texts), bs):
        e = min(s + bs, len(ft_texts))
        mem_phi = np.vstack(mem_phi_l) if mem_phi_l else np.empty((0, ft_bge.shape[1]), dtype=np.float32)
        mem_y = np.concatenate(mem_y_l) if mem_y_l else np.empty((0,), dtype=int)
        mem_t = np.concatenate(mem_t_l) if mem_t_l else np.empty((0,), dtype=np.float64)
        shots = retrieve_shots_causal(ft_bge[s:e], mem_phi, mem_txt_l, mem_y, mem_t, float(s), k=5, half_life=None)
        lgs = llm.score_prompts([build_fintwit_prompt(ft_texts[s + j], shots[j]) for j in range(e - s)], v_ids, batch_size=16, max_len=768).astype(np.float64)
        rag_l.append(lgs)
        rag_rec_p[s:e] = recal_rag.predict_proba(ft_bge[s:e], lgs)
        recal_rag.update(ft_bge[s:e], lgs, ft_y[s:e])
        mem_phi_l.append(ft_bge[s:e])
        mem_txt_l.extend(ft_texts[s:e])
        mem_y_l.append(ft_y[s:e])
        mem_t_l.append(np.arange(s, e, dtype=np.float64))

    au_shots = retrieve_shots_causal(au_bge, np.vstack(mem_phi_l), mem_txt_l, np.concatenate(mem_y_l), np.concatenate(mem_t_l), float(len(ft_texts)), k=5, half_life=None)
    au_lgs = llm.score_prompts([build_fintwit_prompt(au_texts[j], au_shots[j]) for j in range(len(au_texts))], v_ids, batch_size=16, max_len=768).astype(np.float64)
    for rname, pft, pau in [("RAG_ICL_Cos_Raw", softmax_np(np.vstack(rag_l)), softmax_np(au_lgs)), ("RAG_ICL_Cos_Recal", rag_rec_p, recal_rag.predict_proba(au_bge, au_lgs))]:
        ft_store[rname], au_store[rname] = pft, pau
        metrics[rname] = {"fintwit": eval_mc(ft_y, pft), "auditor_ret": eval_mc(au_y, pau)}
        r = metrics[rname]
        print(f"  {rname:29s} | FT Acc={r['fintwit']['acc']:.4f} NLL={r['fintwit']['nll']:.4f} | AU Acc={r['auditor_ret']['acc']:.4f} NLL={r['auditor_ret']['nll']:.4f}")

    ci_ft, ci_au = {}, {}
    for c in ["Global_Recal", "Linear_PhiOnly_Causal", "Calibrated_LinSidecar_Fixed", "Calibrated_LinSidecar_Causal", "Calibrated_kNN_Sidecar", "RAG_ICL_Cos_Recal"]:
        ci_ft[f"URMA_minus_{c}"] = paired_block_bootstrap_mc(ft_y, ft_store["Decoupled_URMA"], ft_store[c], block_size=bs)
        ci_au[f"URMA_minus_{c}"] = paired_block_bootstrap_mc(au_y, au_store["Decoupled_URMA"], au_store[c], block_size=bs)
    ci_ft["CalLinCausal_minus_GlobalRecal"] = paired_block_bootstrap_mc(ft_y, ft_store["Calibrated_LinSidecar_Causal"], ft_store["Global_Recal"], block_size=bs)
    ci_ft["CalLinCausal_minus_RAGRecal"] = paired_block_bootstrap_mc(ft_y, ft_store["Calibrated_LinSidecar_Causal"], ft_store["RAG_ICL_Cos_Recal"], block_size=bs)
    return {"metrics": metrics, "fintwit_block_bootstrap_95ci": ci_ft, "auditor_block_bootstrap_95ci": ci_au}


@torch.no_grad()
def run_finbert_fair(bs: int = 32) -> dict:
    print(f"\n{'=' * 78}\nFINBERT -> FINTWIT (n=4000) + AUDITOR (n=969) (Matched Pre-Pooler CLS & Decoupled BGE)\n{'=' * 78}")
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

    def extract(texts: list[str]):
        cls_l, lg_l = [], []
        for i in range(0, len(texts), 64):
            enc = tok(texts[i : i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
            out = mdl(**enc, output_hidden_states=True)
            cls_l.append(out.hidden_states[-1][:, 0, :].cpu().numpy().astype(np.float32))
            lg_l.append(out.logits.cpu().numpy().astype(np.float64))
        return _l2_norm(np.concatenate(cls_l, axis=0)), np.concatenate(lg_l, axis=0)

    ft_cls, ft_m0 = extract(ft_texts)
    au_cls, au_m0 = extract(au_texts)
    del mdl
    torch.cuda.empty_cache()

    ft_bge, au_bge = embed_bge(ft_texts), embed_bge(au_texts)

    out = {}
    for rep_name, ft_phi, au_phi in [("internal_finbert_cls", ft_cls, au_cls), ("decoupled_BGE_33M", ft_bge, au_bge)]:
        metrics = {}
        ft_store, au_store = {}, {}
        ft_store["Frozen_Base"], au_store["Frozen_Base"] = softmax_np(ft_m0), softmax_np(au_m0)
        metrics["Frozen_Base"] = {"fintwit": eval_mc(ft_y, ft_store["Frozen_Base"]), "auditor_ret": eval_mc(au_y, au_store["Frozen_Base"])}
        for name, m in make_sidecar_suite("multiclass", 3):
            t0 = time.perf_counter()
            preds = np.zeros((len(ft_texts), 3), dtype=np.float64)
            for s in range(0, len(ft_texts), bs):
                e = min(s + bs, len(ft_texts))
                preds[s:e] = m.predict_proba(ft_phi[s:e], ft_m0[s:e])
                m.update(ft_phi[s:e], ft_m0[s:e], ft_y[s:e])
            cpu_ms = (time.perf_counter() - t0) * 1000.0 / len(ft_texts)
            p_au = m.predict_proba(au_phi, au_m0)
            ft_store[name], au_store[name] = preds, p_au
            metrics[name] = {"fintwit": eval_mc(ft_y, preds), "auditor_ret": eval_mc(au_y, p_au), "cpu_ms_per_q": round(cpu_ms, 3)}
            r = metrics[name]
            print(f"  {rep_name:20s} {name:28s} | FT Acc={r['fintwit']['acc']:.4f} NLL={r['fintwit']['nll']:.4f} | AU Acc={r['auditor_ret']['acc']:.4f} NLL={r['auditor_ret']['nll']:.4f}")
        ci_ft, ci_au = {}, {}
        for c in ["Global_Recal", "Linear_PhiOnly_Causal", "Calibrated_LinSidecar_Fixed", "Calibrated_LinSidecar_Causal", "Calibrated_kNN_Sidecar"]:
            ci_ft[f"URMA_minus_{c}"] = paired_block_bootstrap_mc(ft_y, ft_store["Decoupled_URMA"], ft_store[c], block_size=bs)
            ci_au[f"URMA_minus_{c}"] = paired_block_bootstrap_mc(au_y, au_store["Decoupled_URMA"], au_store[c], block_size=bs)
        ci_ft["CalLinCausal_minus_GlobalRecal"] = paired_block_bootstrap_mc(ft_y, ft_store["Calibrated_LinSidecar_Causal"], ft_store["Global_Recal"], block_size=bs)
        ci_au["CalLinCausal_minus_GlobalRecal"] = paired_block_bootstrap_mc(au_y, au_store["Calibrated_LinSidecar_Causal"], au_store["Global_Recal"], block_size=bs)
        out[rep_name] = {"metrics": metrics, "fintwit_block_bootstrap_95ci": ci_ft, "auditor_block_bootstrap_95ci": ci_au}
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Reviewer Threat-1 Black-Box Sidecar Kill-Test")
    ap.add_argument("out_pos", nargs="?", default=None, help="Optional output JSON path")
    ap.add_argument("--out", default=None, help="Output JSON path")
    ap.add_argument("--suite", choices=["all", "qwen", "finbert"], default="all", help="Which suite(s) to run")
    args = ap.parse_args()

    out_path = Path(args.out or args.out_pos) if (args.out or args.out_pos) else DEFAULT_OUT
    out_path.parent.mkdir(parents=True, exist_ok=True)

    res = {}
    if out_path.exists() and args.suite != "all":
        try:
            res = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            res = {}

    t0 = time.perf_counter()
    res["protocol"] = "Reviewer Threat-1 Black-Box Sidecar Kill-Test (Qwen2.5-3B + FinBERT, paired block-bootstrap B=2000)"
    res["device"] = str(DEVICE)

    if args.suite in ("all", "qwen"):
        llm = BlackBoxLLM("Qwen/Qwen2.5-3B-Instruct")
        res["qwen25_3b_civil_clean"] = run_qwen_civil(llm, bs=32, noise_rate=0.0, run_rag=True)
        res["qwen25_3b_civil_noise15"] = run_qwen_civil(llm, bs=32, noise_rate=0.15, run_rag=False)
        res["qwen25_3b_fintwit"] = run_qwen_fintwit(llm, bs=32)
        del llm.mdl
        del llm
        torch.cuda.empty_cache()
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    if args.suite in ("all", "finbert"):
        res["finbert_fintwit_auditor"] = run_finbert_fair(bs=32)

    res["wall_s"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nALL DONE ({args.suite}) in {res['wall_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
