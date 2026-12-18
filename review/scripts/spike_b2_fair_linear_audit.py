"""Reviewer audit of Spike B2 ("Ridge-Anchor Trap KILLED 5/5") from PR #24.

Protocol (fixed before running):
  Re-evaluates the exact streams from `benchmarks/foundation/scrutiny/spike_b2_clean.py`
  (CLIP ViT-B-32 on Office-Home, CIFAR-100 S20, CIFAR-100-C; ToxicBERT on CivilComments
  with both internal 768d mean-pooled hidden states and decoupled BGE-small-en-v1.5 33M
  embeddings) after removing the two handicaps in PR #24's `FastExactWindowedLinearResidual`:
    1. Frozen unit slope (`1.0 * m0` instead of learnable scalar temperature `a * m0`).
    2. Coupled heavy regularization + short recency decay on stationary streams.

  Methods compared strictly causally on identical `(phi, m0)` inputs:
    - Frozen_Base: raw base logits `m0`
    - Constant_BaseRate: causal running class frequency (label-only sanity check)
    - Global_Recal: 2-parameter online Platt / temperature scaling `a * m0 + b`
      (causal hedge over hl in {400, inf})
    - SpikeB2_UnitSlope_hl400_l5: PR #24's exact handicapped baseline (`1.0 * m0 + phi@W + b`)
    - Calibrated_LinRes_hl400_l5: fixed single setting WITH learnable `a * m0`
    - Calibrated_LinRes_hlInf_l1: stationary window WITH learnable `a * m0`
    - Calibrated_LinRes_Causal: causal online Hedge over fixed grid
      `(hl, l2) in {(400, 0.5), (400, 2.0), (400, 10.0), (inf, 0.5), (inf, 2.0), (inf, 10.0)}`
    - Calibrated_kNN_Sidecar: causal cosine kNN (k=64) blended causally with `m0`
    - URMA_Default: `RepresentationAdapter` default configuration (unchanged)

  Uncertainty:
    Paired block-bootstrap 95% CIs (B=2000, block size = batch size) on NLL and Acc/AUROC
    deltas between `URMA_Default` and each fair baseline.

Usage:
    python review/scripts/spike_b2_fair_linear_audit.py [out_json]
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import log_loss, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from residual_memory_adapter.universal import RepresentationAdapter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_OUT = REPO / "review" / "results" / "spike_b2_fair_linear_results.json"


def _find_asset(rel_candidates: list[str]) -> Path:
    bases = [REPO, REPO.parent / "MNMK"]
    for b in bases:
        for rel in rel_candidates:
            p = b / rel
            if p.exists():
                return p
    raise FileNotFoundError(f"Could not locate any of {rel_candidates} under {bases}")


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


def eval_binary(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    return {
        "n": int(len(y)),
        "acc": round(float(np.mean((pc >= 0.5) == y)), 4),
        "nll": round(float(log_loss(y, pc, labels=[0, 1])), 4),
        "auroc": round(float(roc_auc_score(y, pc)) if len(np.unique(y)) > 1 else 0.5, 4),
    }


def eval_mc(y: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pc = np.clip(probs, 1e-7, 1.0)
    pc = pc / pc.sum(axis=1, keepdims=True)
    return {
        "n": int(len(y)),
        "acc": round(float(np.mean(np.argmax(pc, axis=1) == y)), 4),
        "nll": round(float(np.mean(row_nll_mc(y, pc))), 4),
    }


def paired_block_bootstrap_binary(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    block_size: int = 32,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, dict[str, float]]:
    """Bootstrap delta = metric(A) - metric(B). Negative NLL / positive AUROC favors A."""
    n = len(y)
    n_blocks = max(1, (n + block_size - 1) // block_size)
    blocks = [np.arange(i * block_size, min((i + 1) * block_size, n)) for i in range(n_blocks)]
    loss_a = row_nll_binary(y, p_a)
    loss_b = row_nll_binary(y, p_b)
    rng = np.random.default_rng(seed)

    d_nll = np.empty(n_boot, dtype=np.float64)
    d_auc = []
    for b in range(n_boot):
        pick = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[k] for k in pick])
        d_nll[b] = float(np.mean(loss_a[idx] - loss_b[idx]))
        yb = y[idx]
        if len(np.unique(yb)) > 1:
            d_auc.append(float(roc_auc_score(yb, p_a[idx]) - roc_auc_score(yb, p_b[idx])))

    d_auc_arr = np.asarray(d_auc, dtype=np.float64)
    obs_nll = float(np.mean(loss_a - loss_b))
    obs_auc = float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)) if len(np.unique(y)) > 1 else 0.0
    return {
        "nll_delta": {
            "point": round(obs_nll, 4),
            "ci95_lo": round(float(np.percentile(d_nll, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(d_nll, 97.5)), 4),
        },
        "auroc_delta": {
            "point": round(obs_auc, 4),
            "ci95_lo": round(float(np.percentile(d_auc_arr, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(d_auc_arr, 97.5)), 4),
        },
    }


def paired_block_bootstrap_mc(
    y: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    block_size: int = 64,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, dict[str, float]]:
    """Bootstrap delta = metric(A) - metric(B). Negative NLL / positive Acc favors A."""
    n = len(y)
    n_blocks = max(1, (n + block_size - 1) // block_size)
    blocks = [np.arange(i * block_size, min((i + 1) * block_size, n)) for i in range(n_blocks)]
    loss_a = row_nll_mc(y, probs_a)
    loss_b = row_nll_mc(y, probs_b)
    acc_a = (np.argmax(probs_a, axis=1) == y).astype(np.float64)
    acc_b = (np.argmax(probs_b, axis=1) == y).astype(np.float64)
    rng = np.random.default_rng(seed)

    d_nll = np.empty(n_boot, dtype=np.float64)
    d_acc = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[k] for k in pick])
        d_nll[b] = float(np.mean(loss_a[idx] - loss_b[idx]))
        d_acc[b] = float(np.mean(acc_a[idx] - acc_b[idx]))

    return {
        "nll_delta": {
            "point": round(float(np.mean(loss_a - loss_b)), 4),
            "ci95_lo": round(float(np.percentile(d_nll, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(d_nll, 97.5)), 4),
        },
        "acc_delta": {
            "point": round(float(np.mean(acc_a - acc_b)), 4),
            "ci95_lo": round(float(np.percentile(d_acc, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(d_acc, 97.5)), 4),
        },
    }


class CausalBaseRate:
    """Label-only predictor (empirical recency-weighted class frequency)."""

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
            if self.task == "binary":
                return np.full(n, 0.5, dtype=np.float64)
            return np.full((n, self.n_classes), 1.0 / self.n_classes, dtype=np.float64)
        y = np.concatenate(self._y)
        t = np.concatenate(self._t)
        if math.isfinite(self.half_life):
            w = np.exp(-math.log(2.0) * np.maximum(t[-1] - t, 0.0) / self.half_life)
        else:
            w = np.ones_like(t)
        if self.task == "binary":
            p = (float(np.dot(w, y)) + 1.0) / (float(w.sum()) + 2.0)
            return np.full(n, p, dtype=np.float64)
        counts = np.bincount(y.astype(int), weights=w, minlength=self.n_classes) + 1.0
        probs = counts / counts.sum()
        return np.tile(probs[None, :], (n, 1))

    def update(self, phi: np.ndarray, m0: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        self._y.append(np.asarray(y))
        self._t.append(self._cursor + np.arange(n, dtype=np.float64))
        self._cursor += n


class CalibratedLinearResidual:
    """Convex windowed linear residual: z = a * m0 + phi @ W + b (or fixed a=1 if fix_slope)."""

    def __init__(
        self,
        task: str,
        n_classes: int,
        half_life: float = 400.0,
        l2_reg: float = 5.0,
        window_size: int = 5000,
        fix_slope: bool = False,
        global_only: bool = False,
    ):
        self.task = task
        self.n_classes = n_classes
        self.half_life = float(half_life)
        self.l2_reg = float(l2_reg)
        self.window_size = int(window_size)
        self.fix_slope = bool(fix_slope)
        self.global_only = bool(global_only)
        self._phi: list[np.ndarray] = []
        self._m0: list[np.ndarray] = []
        self._y: list[np.ndarray] = []
        self._t: list[np.ndarray] = []
        self._cursor = 0.0
        self._a: float = 1.0
        self._W: np.ndarray | None = None
        self._b: np.ndarray | float | None = None

    def predict_proba(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        m0 = np.asarray(m0, dtype=np.float64)
        if self._b is None:
            return sigmoid_np(m0) if self.task == "binary" else softmax_np(m0)
        if self.global_only:
            if self.task == "binary":
                return sigmoid_np(self._a * m0 + float(self._b))
            return softmax_np(self._a * m0 + self._b[None, :])
        X = _l2_norm(phi).astype(np.float64)
        if self.task == "binary":
            return sigmoid_np(self._a * m0 + X @ self._W + float(self._b))
        return softmax_np(self._a * m0 + X @ self._W + self._b[None, :])

    def update(self, phi: np.ndarray, m0: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        X = _l2_norm(phi)
        self._phi.append(X)
        self._m0.append(np.asarray(m0, dtype=np.float32))
        self._y.append(np.asarray(y))
        self._t.append(self._cursor + np.arange(n, dtype=np.float64))
        self._cursor += n

        Phi = np.concatenate(self._phi, axis=0)
        M0 = np.concatenate(self._m0, axis=0)
        Y = np.concatenate(self._y, axis=0)
        T = np.concatenate(self._t, axis=0)
        if len(Y) > self.window_size:
            Phi = Phi[-self.window_size :]
            M0 = M0[-self.window_size :]
            Y = Y[-self.window_size :]
            T = T[-self.window_size :]
        self._phi, self._m0, self._y, self._t = [Phi], [M0], [Y], [T]

        if math.isfinite(self.half_life):
            dt = np.maximum(T[-1] - T, 0.0)
            w = np.exp(-math.log(2.0) * dt / self.half_life).astype(np.float64)
            active = w >= 1e-4 * float(w.max())
            Phi, M0, Y, w = Phi[active], M0[active], Y[active], w[active]
        else:
            w = np.ones(len(Y), dtype=np.float64)

        if self.task == "binary":
            self._fit_binary(Phi.astype(np.float64), M0.astype(np.float64), Y.astype(np.float64), w)
        else:
            self._fit_mc(Phi, M0, Y.astype(np.int64), w)

    def _fit_binary(self, X: np.ndarray, m0: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
        if self.global_only:
            x0 = np.array([self._a, 0.0 if self._b is None else float(self._b)], dtype=np.float64)

            def fg_g(theta: np.ndarray):
                a, b = theta[0], theta[1]
                z = a * m0 + b
                loss = float(np.dot(w, np.logaddexp(0.0, z) - y * z)) + 0.005 * (a - 1.0) ** 2 + 0.005 * b * b
                diff = w * (sigmoid_np(z) - y)
                ga = float(np.dot(diff, m0)) + 0.01 * (a - 1.0)
                gb = float(diff.sum()) + 0.01 * b
                return loss, np.array([ga, gb], dtype=np.float64)

            res = minimize(fg_g, x0, jac=True, method="L-BFGS-B", options={"maxiter": 40, "ftol": 1e-11})
            self._a = float(res.x[0])
            self._b = float(res.x[1])
            return

        d = X.shape[1]
        lam = self.l2_reg
        if self.fix_slope:
            x0 = np.zeros(d + 1, dtype=np.float64)
            if self._W is not None:
                x0[:d] = self._W
                x0[d] = float(self._b)

            def fg_fix(theta: np.ndarray):
                W, b = theta[:d], theta[d]
                z = m0 + X @ W + b
                loss = float(np.dot(w, np.logaddexp(0.0, z) - y * z)) + 0.5 * lam * float(np.dot(W, W)) + 0.25 * b * b
                diff = w * (sigmoid_np(z) - y)
                return loss, np.append(X.T @ diff + lam * W, float(diff.sum()) + 0.5 * b)

            res = minimize(fg_fix, x0, jac=True, method="L-BFGS-B", options={"maxiter": 40, "ftol": 1e-11})
            self._a = 1.0
            self._W = res.x[:d].copy()
            self._b = float(res.x[d])
            return

        x0 = np.zeros(d + 2, dtype=np.float64)
        x0[d] = self._a
        if self._W is not None:
            x0[:d] = self._W
            x0[d + 1] = float(self._b)

        def fg(theta: np.ndarray):
            W, a, b = theta[:d], theta[d], theta[d + 1]
            z = a * m0 + X @ W + b
            loss = (
                float(np.dot(w, np.logaddexp(0.0, z) - y * z))
                + 0.5 * lam * float(np.dot(W, W))
                + 0.005 * (a - 1.0) ** 2
                + 0.005 * b * b
            )
            diff = w * (sigmoid_np(z) - y)
            gW = X.T @ diff + lam * W
            ga = float(np.dot(diff, m0)) + 0.01 * (a - 1.0)
            gb = float(diff.sum()) + 0.01 * b
            return loss, np.concatenate([gW, [ga, gb]])

        res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 50, "ftol": 1e-11})
        self._W = res.x[:d].copy()
        self._a = float(res.x[d])
        self._b = float(res.x[d + 1])

    @torch.no_grad()
    def _fit_mc(self, X: np.ndarray, m0: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
        Xt = torch.from_numpy(X).to(DEVICE, dtype=torch.float32)
        m0t = torch.from_numpy(m0).to(DEVICE, dtype=torch.float32)
        yt = torch.from_numpy(y).to(DEVICE, dtype=torch.long)
        wt = torch.from_numpy(w.astype(np.float32)).to(DEVICE)
        N, d = Xt.shape
        C = self.n_classes
        Y_oh = F.one_hot(yt, num_classes=C).float()

        if self.global_only:
            # 1 scalar temperature a + C class biases b
            a = torch.tensor(float(self._a), device=DEVICE, dtype=torch.float32)
            b = (
                torch.zeros((C,), device=DEVICE, dtype=torch.float32)
                if self._b is None
                else torch.from_numpy(np.asarray(self._b, dtype=np.float32)).to(DEVICE)
            )
            m0_c = m0t - m0t.mean(dim=1, keepdim=True)
            L_a = float((wt * (m0_c * m0_c).sum(dim=1)).sum().item()) * 0.5 + 0.01
            L_b = 0.5 * float(wt.sum().item()) + 0.01
            sa, sb = 1.0 / max(L_a, 1e-4), 1.0 / max(L_b, 1e-4)
            ay, by = a.clone(), b.clone()
            tk = 1.0
            for _ in range(60):
                logits = ay * m0t + by.unsqueeze(0)
                probs = F.softmax(logits, dim=1)
                diff = (probs - Y_oh) * wt.unsqueeze(1)
                ga = (diff * m0t).sum() + 0.01 * (ay - 1.0)
                gb = diff.sum(dim=0) + 0.01 * by
                an = ay - sa * ga
                bn = by - sb * gb
                if float(((ay - an) * (an - a) + ((by - bn) * (bn - b)).sum()).item()) > 0.0:
                    tk = 1.0
                    ay, by = an, bn
                else:
                    tn = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
                    beta = (tk - 1.0) / tn
                    ay = an + beta * (an - a)
                    by = bn + beta * (bn - b)
                    tk = tn
                a, b = an, bn
            b = b - b.mean()
            self._a = float(a.item())
            self._b = b.cpu().numpy().astype(np.float64)
            return

        lam = self.l2_reg
        # Spectral norm of X^T diag(w) X via 4 power iterations
        v = torch.ones((d, 1), device=DEVICE, dtype=torch.float32)
        v = v / v.norm()
        wX = Xt * wt.unsqueeze(1)
        for _ in range(4):
            u = Xt @ v
            v = wX.T @ u
            nrm = v.norm().clamp(min=1e-8)
            v = v / nrm
        L_W = 0.5 * float(nrm.item()) + lam
        L_b = 0.5 * float(wt.sum().item()) + 0.01
        m0_c = m0t - m0t.mean(dim=1, keepdim=True)
        L_a = float((wt * (m0_c * m0_c).sum(dim=1)).sum().item()) * 0.5 + 0.01
        sW = 1.0 / max(L_W, 1e-4)
        sb = 1.0 / max(L_b, 1e-4)
        sa = 1.0 / max(L_a, 1e-4)

        if self._W is None:
            W = torch.zeros((d, C), device=DEVICE, dtype=torch.float32)
            b = torch.zeros((C,), device=DEVICE, dtype=torch.float32)
            a = torch.tensor(1.0, device=DEVICE, dtype=torch.float32)
        else:
            W = torch.from_numpy(self._W.astype(np.float32)).to(DEVICE)
            b = torch.from_numpy(np.asarray(self._b, dtype=np.float32)).to(DEVICE)
            a = torch.tensor(float(self._a), device=DEVICE, dtype=torch.float32)

        Wy, by, ay = W.clone(), b.clone(), a.clone()
        tk = 1.0
        for _ in range(60):
            logits = (m0t if self.fix_slope else ay * m0t) + Xt @ Wy + by.unsqueeze(0)
            probs = F.softmax(logits, dim=1)
            diff = (probs - Y_oh) * wt.unsqueeze(1)
            gW = Xt.T @ diff + lam * Wy
            gb = diff.sum(dim=0) + (0.5 if self.fix_slope else 0.01) * by
            Wn = Wy - sW * gW
            bn = by - sb * gb
            if self.fix_slope:
                an = a
                opp = float(((Wy - Wn) * (Wn - W)).sum().item())
            else:
                ga = (diff * m0t).sum() + 0.01 * (ay - 1.0)
                an = ay - sa * ga
                opp = float(((Wy - Wn) * (Wn - W)).sum().item() + ((ay - an) * (an - a)).item())
            if opp > 0.0:
                tk = 1.0
                Wy, by, ay = Wn, bn, an
            else:
                tn = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
                beta = (tk - 1.0) / tn
                Wy = Wn + beta * (Wn - W)
                by = bn + beta * (bn - b)
                ay = an + beta * (an - a)
                tk = tn
            W, b, a = Wn, bn, an

        W = W - W.mean(dim=1, keepdim=True)
        b = b - b.mean()
        self._W = W.cpu().numpy().astype(np.float64)
        self._b = b.cpu().numpy().astype(np.float64)
        self._a = 1.0 if self.fix_slope else float(a.item())


class CausalHedgeEnsemble:
    """Strictly causal discounted Fixed-Share Hedge over a fixed list of base learners."""

    def __init__(self, experts: list, task: str, eta: float = 0.15, rho: float = 0.996, alpha: float = 5e-4):
        self.experts = experts
        self.task = task
        self.eta = eta
        self.rho = rho
        self.alpha = alpha
        self.log_w = np.zeros(len(experts), dtype=np.float64)

    def _weights(self) -> np.ndarray:
        lw = self.log_w - self.log_w.max()
        w = np.exp(lw)
        return w / w.sum()

    def predict_proba(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        w = self._weights()
        preds = [ex.predict_proba(phi, m0) for ex in self.experts]
        return sum(wi * pi for wi, pi in zip(w, preds))

    def update(self, phi: np.ndarray, m0: np.ndarray, y: np.ndarray) -> None:
        preds = [ex.predict_proba(phi, m0) for ex in self.experts]
        n = len(y)
        losses = np.zeros(len(self.experts), dtype=np.float64)
        for k, pk in enumerate(preds):
            if self.task == "binary":
                losses[k] = float(np.sum(row_nll_binary(y, pk)))
            else:
                losses[k] = float(np.sum(row_nll_mc(y, pk)))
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
        # History of strictly prequential (m0, m_knn, y) for causal blending
        self._hist_m0: list[np.ndarray] = []
        self._hist_mk: list[np.ndarray] = []
        self._hist_y: list[np.ndarray] = []
        self._hist_t: list[np.ndarray] = []
        self._a = 1.0
        self._c = 0.0
        self._b: np.ndarray | float = 0.0 if task == "binary" else np.zeros(n_classes, dtype=np.float64)

    def _knn_logits(self, phi: np.ndarray) -> np.ndarray:
        X = _l2_norm(phi)
        n = len(X)
        if not self._phi:
            return np.zeros(n, dtype=np.float64) if self.task == "binary" else np.zeros((n, self.n_classes), dtype=np.float64)
        Phi = self._phi[0]
        Y = self._y[0]
        T = self._t[0]
        sims = X @ Phi.T  # (n, M)
        kk = min(self.k, len(Y))
        idx = np.argpartition(sims, -kk, axis=1)[:, -kk:]
        top_s = np.take_along_axis(sims, idx, axis=1)
        top_t = T[idx]
        dt = np.maximum(self._cursor - top_t, 0.0)
        decay = np.exp(-math.log(2.0) * dt / self.half_life) if math.isfinite(self.half_life) else 1.0
        w = np.exp(self.temp * (top_s - top_s.max(axis=1, keepdims=True))) * decay
        top_y = Y[idx]
        if self.task == "binary":
            prior = (float(Y.mean()) + 0.05) / 1.1
            num = (w * top_y).sum(axis=1) + 2.0 * prior
            den = w.sum(axis=1) + 2.0
            p = np.clip(num / den, 1e-4, 1.0 - 1e-4)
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
        # Compute strictly prequential kNN logits BEFORE adding current batch to memory!
        mk = self._knn_logits(phi)
        n = len(y)
        t_arr = self._cursor + np.arange(n, dtype=np.float64)
        self._hist_m0.append(np.asarray(m0, dtype=np.float64))
        self._hist_mk.append(mk)
        self._hist_y.append(np.asarray(y))
        self._hist_t.append(t_arr)

        # Update kNN memory
        X = _l2_norm(phi)
        self._phi.append(X)
        self._y.append(np.asarray(y))
        self._t.append(t_arr)
        self._cursor += n
        Phi = np.concatenate(self._phi, axis=0)
        Y = np.concatenate(self._y, axis=0)
        T = np.concatenate(self._t, axis=0)
        if len(Y) > self.window_size:
            Phi, Y, T = Phi[-self.window_size :], Y[-self.window_size :], T[-self.window_size :]
        self._phi, self._y, self._t = [Phi], [Y], [T]

        # Fit 3-param causal blend (a, c, b) on prequential history (skip batch 0 where mk==0)
        if len(self._hist_y) >= 2:
            hm0 = np.concatenate(self._hist_m0[1:], axis=0)
            hmk = np.concatenate(self._hist_mk[1:], axis=0)
            hy = np.concatenate(self._hist_y[1:], axis=0)
            ht = np.concatenate(self._hist_t[1:], axis=0)
            if len(hy) > self.window_size:
                hm0, hmk, hy, ht = hm0[-self.window_size :], hmk[-self.window_size :], hy[-self.window_size :], ht[-self.window_size :]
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

                res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 35})
                self._a, self._c, self._b = float(res.x[0]), float(res.x[1]), float(res.x[2])
            else:
                # 2 scalars (a, c) + zero bias (or C biases on GPU)
                hm0t = torch.from_numpy(hm0.astype(np.float32)).to(DEVICE)
                hmkt = torch.from_numpy(hmk.astype(np.float32)).to(DEVICE)
                hyt = torch.from_numpy(hy.astype(np.int64)).to(DEVICE)
                wt = torch.from_numpy(w.astype(np.float32)).to(DEVICE)
                Yoh = F.one_hot(hyt, num_classes=self.n_classes).float()
                a = torch.tensor(float(self._a), device=DEVICE, dtype=torch.float32)
                c = torch.tensor(float(self._c), device=DEVICE, dtype=torch.float32)
                b = torch.from_numpy(np.asarray(self._b, dtype=np.float32)).to(DEVICE)
                lr = 0.05 / max(float(wt.sum().item()), 1.0)
                for _ in range(40):
                    logits = a * hm0t + c * hmkt + b.unsqueeze(0)
                    diff = (F.softmax(logits, dim=1) - Yoh) * wt.unsqueeze(1)
                    ga = (diff * hm0t).sum() + 0.02 * (a - 1.0)
                    gc = (diff * hmkt).sum() + 0.02 * c
                    gb = diff.sum(dim=0) + 0.02 * b
                    # Normalized step
                    a = a - 0.1 * ga / (ga.abs() + float(wt.sum().item()) * 0.25 + 1.0)
                    c = c - 0.1 * gc / (gc.abs() + float(wt.sum().item()) * 0.25 + 1.0)
                    b = b - lr * 5.0 * gb
                b = b - b.mean()
                self._a = float(a.item())
                self._c = float(c.item())
                self._b = b.cpu().numpy().astype(np.float64)


def make_fair_models(task: str, n_classes: int) -> list[tuple[str, object]]:
    return [
        ("Constant_BaseRate", lambda: CausalBaseRate(task, n_classes, half_life=400.0)),
        (
            "Global_Recal",
            lambda: CausalHedgeEnsemble(
                [CalibratedLinearResidual(task, n_classes, half_life=hl, global_only=True) for hl in (400.0, float("inf"))],
                task,
            ),
        ),
        (
            "SpikeB2_UnitSlope_hl400_l5",
            lambda: CalibratedLinearResidual(task, n_classes, half_life=400.0, l2_reg=5.0, fix_slope=True),
        ),
        (
            "Calibrated_LinRes_hl400_l2",
            lambda: CalibratedLinearResidual(task, n_classes, half_life=400.0, l2_reg=2.0),
        ),
        (
            "Calibrated_LinRes_hlInf_l0p5",
            lambda: CalibratedLinearResidual(task, n_classes, half_life=float("inf"), l2_reg=0.5),
        ),
        (
            "Calibrated_LinRes_Causal",
            lambda: CausalHedgeEnsemble(
                [
                    CalibratedLinearResidual(task, n_classes, half_life=hl, l2_reg=l2)
                    for hl in (400.0, float("inf"))
                    for l2 in (0.5, 2.0, 10.0)
                ],
                task,
            ),
        ),
        ("Calibrated_kNN_Sidecar", lambda: CalibratedKNNSidecar(task, n_classes, k=64, half_life=800.0)),
        (
            "URMA_Default",
            lambda: RepresentationAdapter(task=task, n_classes=n_classes if task == "multiclass" else None, window_size=5000),
        ),
    ]


def run_clip_audit() -> dict:
    print("\n" + "=" * 78)
    print("CLIP ViT-B-32 FAIR LINEAR AUDIT (Office-Home, CIFAR-100 S20, CIFAR-100-C)")
    print("=" * 78)
    out = {}

    # 1. Office-Home
    p_oh = _find_asset([
        "benchmarks/foundation/vlm/cache/officehome_killtest_v1_meta.npz",
        "benchmarks/universal_vlm/cache/officehome_killtest_v1_meta.npz",
    ])
    d1 = np.load(p_oh, allow_pickle=True)
    phi, m0, y = d1["phi"], d1["m0"], d1["y"]
    s_rw, s_cl, s_ar, s_pr = d1["slice_p1_rw_stream"], d1["slice_p2a_cl_stream"], d1["slice_p2b_art_stream"], d1["slice_p2c_prod_stream"]
    s_trw, s_tcl = d1["slice_test_rw"], d1["slice_test_cl"]
    idx = np.concatenate([np.arange(s_rw[0], s_rw[1]), np.arange(s_cl[0], s_cl[1]), np.arange(s_ar[0], s_ar[1]), np.arange(s_pr[0], s_pr[1])])
    n_rw, n_cl, n_ar = s_rw[1] - s_rw[0], s_cl[1] - s_cl[0], s_ar[1] - s_ar[0]
    bs = 64

    oh_res = {}
    oh_shift_probs = {}
    y_shift = np.concatenate([y[s_cl[0] : s_cl[1]], y[s_ar[0] : s_ar[1]], y[s_pr[0] : s_pr[1]]])

    # Frozen base
    p0_shift = softmax_np(m0[idx[n_rw:]])
    oh_shift_probs["Frozen_Base"] = p0_shift
    oh_res["Frozen_Base"] = {
        "p1_rw": eval_mc(y[s_rw[0] : s_rw[1]], softmax_np(m0[s_rw[0] : s_rw[1]]))["acc"],
        "shift_acc": eval_mc(y_shift, p0_shift)["acc"],
        "shift_nll": eval_mc(y_shift, p0_shift)["nll"],
        "ret_rw": eval_mc(y[s_trw[0] : s_trw[1]], softmax_np(m0[s_trw[0] : s_trw[1]]))["acc"],
        "wall_s": 0.0,
    }
    print(f"  OH {'Frozen_Base':28s} | Shift Acc={oh_res['Frozen_Base']['shift_acc']:.4f} NLL={oh_res['Frozen_Base']['shift_nll']:.4f}")

    for name, factory in make_fair_models("multiclass", 65):
        mdl = factory()
        t0 = time.perf_counter()
        probs = np.zeros((len(idx), 65), dtype=np.float64)
        for i in range(0, len(idx), bs):
            ii = idx[i : i + bs]
            probs[i : i + len(ii)] = mdl.predict_proba(phi[ii], m0[ii])
            mdl.update(phi[ii], m0[ii], y[ii])
        wall = time.perf_counter() - t0
        p_sh = probs[n_rw:]
        oh_shift_probs[name] = p_sh
        m_sh = eval_mc(y_shift, p_sh)
        m_rw = eval_mc(y[s_rw[0] : s_rw[1]], probs[:n_rw])
        r_rw = eval_mc(y[s_trw[0] : s_trw[1]], mdl.predict_proba(phi[s_trw[0] : s_trw[1]], m0[s_trw[0] : s_trw[1]]))
        r_cl = eval_mc(y[s_tcl[0] : s_tcl[1]], mdl.predict_proba(phi[s_tcl[0] : s_tcl[1]], m0[s_tcl[0] : s_tcl[1]]))
        oh_res[name] = {
            "p1_rw": m_rw["acc"],
            "shift_acc": m_sh["acc"],
            "shift_nll": m_sh["nll"],
            "ret_rw": r_rw["acc"],
            "ret_cl": r_cl["acc"],
            "wall_s": round(wall, 2),
        }
        print(f"  OH {name:28s} | P1={m_rw['acc']:.4f} | Shift Acc={m_sh['acc']:.4f} NLL={m_sh['nll']:.4f} | RetRW={r_rw['acc']:.4f} | {wall:.1f}s")
        del mdl
        gc.collect()

    oh_ci = {}
    for cmp_name in ["Global_Recal", "SpikeB2_UnitSlope_hl400_l5", "Calibrated_LinRes_Causal", "Calibrated_LinRes_hlInf_l0p5", "Calibrated_kNN_Sidecar"]:
        oh_ci[f"URMA_minus_{cmp_name}"] = paired_block_bootstrap_mc(y_shift, oh_shift_probs["URMA_Default"], oh_shift_probs[cmp_name], block_size=bs)
    oh_ci["CalLinCausal_minus_SpikeB2"] = paired_block_bootstrap_mc(y_shift, oh_shift_probs["Calibrated_LinRes_Causal"], oh_shift_probs["SpikeB2_UnitSlope_hl400_l5"], block_size=bs)
    out["office_home"] = {"metrics": oh_res, "paired_block_bootstrap_95ci": oh_ci}
    del oh_shift_probs, d1, phi, m0, y
    gc.collect()

    # 2. CIFAR-100 S20 (synthetic 20-class swap)
    p_c = _find_asset([
        "benchmarks/foundation/vlm/cache/cifar100_killtest_v1_meta.npz",
        "benchmarks/universal_vlm/cache/cifar100_killtest_v1_meta.npz",
    ])
    d2 = np.load(p_c, allow_pickle=True)
    phi2, m02, y2, y_orig, remap, smask = d2["phi"], d2["m0"], d2["y"], d2["y_orig"], d2["remap"], d2["shifted_mask"]
    s_loc, s_tc = d2["slice_p2d_locshift"], d2["slice_test_clean"]
    y_tc_orig = y_orig[s_tc[0] : s_tc[1]]
    y_tc_new = remap[y_tc_orig]
    is_s20 = smask[y_tc_orig].astype(bool)
    idx_loc = np.arange(s_loc[0], s_loc[1])

    s20_res = {}
    s20_probs = {}
    for name, factory in make_fair_models("multiclass", 100):
        mdl = factory()
        t0 = time.perf_counter()
        for i in range(0, len(idx_loc), bs):
            ii = idx_loc[i : i + bs]
            mdl.predict_proba(phi2[ii], m02[ii])
            mdl.update(phi2[ii], m02[ii], y2[ii])
        wall = time.perf_counter() - t0
        p_tc = mdl.predict_proba(phi2[s_tc[0] : s_tc[1]], m02[s_tc[0] : s_tc[1]])
        s20_probs[name] = p_tc
        ma = eval_mc(y_tc_new, p_tc)
        ms = eval_mc(y_tc_new[is_s20], p_tc[is_s20])
        mi = eval_mc(y_tc_new[~is_s20], p_tc[~is_s20])
        s20_res[name] = {"all_acc": ma["acc"], "all_nll": ma["nll"], "s20_acc": ms["acc"], "i80_acc": mi["acc"], "wall_s": round(wall, 2)}
        print(f"  S20 {name:27s} | All={ma['acc']:.4f} NLL={ma['nll']:.4f} | S20={ms['acc']:.4f} | I80={mi['acc']:.4f} | {wall:.1f}s")
        del mdl
        gc.collect()

    s20_ci = {}
    for cmp_name in ["Global_Recal", "SpikeB2_UnitSlope_hl400_l5", "Calibrated_LinRes_Causal", "Calibrated_LinRes_hlInf_l0p5", "Calibrated_kNN_Sidecar"]:
        s20_ci[f"URMA_minus_{cmp_name}"] = paired_block_bootstrap_mc(y_tc_new, s20_probs["URMA_Default"], s20_probs[cmp_name], block_size=bs)
    out["cifar100_s20_synthetic"] = {"metrics": s20_res, "paired_block_bootstrap_95ci": s20_ci}
    del s20_probs
    gc.collect()

    # 3. CIFAR-100-C Corruptions
    s_p1, s_n, s_b, s_t = d2["slice_p1_clean"], d2["slice_p2a_noise"], d2["slice_p2b_blur"], d2["slice_p2c_tint"]
    idx_c = np.concatenate([np.arange(s_p1[0], s_p1[1]), np.arange(s_n[0], s_n[1]), np.arange(s_b[0], s_b[1]), np.arange(s_t[0], s_t[1])])
    n1 = s_p1[1] - s_p1[0]
    y_corr = np.concatenate([y2[s_n[0] : s_n[1]], y2[s_b[0] : s_b[1]], y2[s_t[0] : s_t[1]]])

    c100_res = {}
    c100_probs = {}
    for name, factory in make_fair_models("multiclass", 100):
        mdl = factory()
        t0 = time.perf_counter()
        probs = np.zeros((len(idx_c), 100), dtype=np.float64)
        for i in range(0, len(idx_c), bs):
            ii = idx_c[i : i + bs]
            probs[i : i + len(ii)] = mdl.predict_proba(phi2[ii], m02[ii])
            mdl.update(phi2[ii], m02[ii], y2[ii])
        wall = time.perf_counter() - t0
        p_c = probs[n1:]
        c100_probs[name] = p_c
        mc = eval_mc(y_corr, p_c)
        c100_res[name] = {"corr_acc": mc["acc"], "corr_nll": mc["nll"], "wall_s": round(wall, 2)}
        print(f"  C100C {name:25s} | Corr Acc={mc['acc']:.4f} NLL={mc['nll']:.4f} | {wall:.1f}s")
        del mdl
        gc.collect()

    c100_ci = {}
    for cmp_name in ["Global_Recal", "SpikeB2_UnitSlope_hl400_l5", "Calibrated_LinRes_Causal", "Calibrated_kNN_Sidecar"]:
        c100_ci[f"URMA_minus_{cmp_name}"] = paired_block_bootstrap_mc(y_corr, c100_probs["URMA_Default"], c100_probs[cmp_name], block_size=bs)
    out["cifar100c_corruptions"] = {"metrics": c100_res, "paired_block_bootstrap_95ci": c100_ci}
    del c100_probs, d2, phi2, m02, y2
    gc.collect()
    return out


@torch.no_grad()
def run_toxicbert_audit() -> dict:
    print("\n" + "=" * 78)
    print("TOXICBERT CIVILCOMMENTS FAIR LINEAR AUDIT (Internal 768d & Decoupled BGE-33M)")
    print("=" * 78)
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    p_civ = _find_asset([
        "benchmarks/foundation/llm/civil_comments_5800.json",
        "benchmarks/universal_llm/civil_comments_5800.json",
    ])
    rows = json.loads(p_civ.read_text(encoding="utf-8"))
    texts = [r["text"] for r in rows]
    y_std = np.array([int(r["toxicity"] >= 0.5) for r in rows], dtype=np.int64)
    y_tgt = np.array([int((r["identity_attack"] >= 0.15) or (r["threat"] >= 0.15)) for r in rows], dtype=np.int64)
    n1, n2 = 1600, 3200
    y_s = np.concatenate([y_std[:n1], y_tgt[n1 : n1 + n2]])
    y_ho_std, y_ho_tgt = y_std[n1 + n2 :], y_tgt[n1 + n2 :]

    tok = AutoTokenizer.from_pretrained("unitary/toxic-bert")
    mdl = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert").to(DEVICE).eval()
    phis, m0s = [], []
    for i in range(0, len(texts), 64):
        enc = tok(texts[i : i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
        out = mdl(**enc, output_hidden_states=True)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        h = (out.hidden_states[-1] * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        phis.append(h.cpu().numpy().astype(np.float32))
        m0s.append(out.logits[:, 0].cpu().numpy().astype(np.float64))
    phi_int = np.concatenate(phis, axis=0)
    m0 = np.concatenate(m0s, axis=0)
    del mdl
    torch.cuda.empty_cache()

    tok_b = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    mdl_b = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").to(DEVICE).eval()
    phis_b = []
    for i in range(0, len(texts), 128):
        enc = tok_b(texts[i : i + 128], padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
        phis_b.append(mdl_b(**enc).last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32))
    phi_bge = np.concatenate(phis_b, axis=0)
    del mdl_b
    torch.cuda.empty_cache()

    out = {}
    bs = 32
    m0_s, m0_h = m0[: n1 + n2], m0[n1 + n2 :]
    for rname, phi_all in [("internal_768d", phi_int), ("decoupled_BGE_33M", phi_bge)]:
        phi_s, phi_h = phi_all[: n1 + n2], phi_all[n1 + n2 :]
        rep_metrics = {}
        p2_preds = {}
        ho_preds = {}

        # Frozen base
        p0_s = sigmoid_np(m0_s)
        p0_h = sigmoid_np(m0_h)
        p2_preds["Frozen_Base"] = p0_s[n1:]
        ho_preds["Frozen_Base"] = p0_h
        rep_metrics["Frozen_Base"] = {
            "p2": eval_binary(y_s[n1:], p0_s[n1:]),
            "ho_tgt": eval_binary(y_ho_tgt, p0_h),
            "ho_std": eval_binary(y_ho_std, p0_h),
        }

        for mname, factory in make_fair_models("binary", 2):
            model = factory()
            t0 = time.perf_counter()
            preds = np.zeros(len(y_s), dtype=np.float64)
            for i in range(0, len(y_s), bs):
                p = model.predict_proba(phi_s[i : i + bs], m0_s[i : i + bs])
                preds[i : i + bs] = p[:, 1] if p.ndim == 2 else p
                model.update(phi_s[i : i + bs], m0_s[i : i + bs], y_s[i : i + bs])
            wall = time.perf_counter() - t0
            ph = model.predict_proba(phi_h, m0_h)
            ph = ph[:, 1] if ph.ndim == 2 else ph
            p2_preds[mname] = preds[n1:]
            ho_preds[mname] = ph
            rep_metrics[mname] = {
                "p2": eval_binary(y_s[n1:], preds[n1:]),
                "p2_late": eval_binary(y_s[n1 + 1600 :], preds[n1 + 1600 :]),
                "ho_tgt": eval_binary(y_ho_tgt, ph),
                "ho_std": eval_binary(y_ho_std, ph),
                "wall_s": round(wall, 2),
            }
            r = rep_metrics[mname]
            print(
                f"  {rname:17s} {mname:27s} | P2 NLL={r['p2']['nll']:.4f} AUC={r['p2']['auroc']:.4f} "
                f"| HO_tgt NLL={r['ho_tgt']['nll']:.4f} AUC={r['ho_tgt']['auroc']:.4f} | HO_std AUC={r['ho_std']['auroc']:.4f}"
            )
            del model
            gc.collect()

        ci_p2 = {}
        ci_ho = {}
        for cmp_name in ["Global_Recal", "SpikeB2_UnitSlope_hl400_l5", "Calibrated_LinRes_Causal", "Calibrated_kNN_Sidecar"]:
            ci_p2[f"URMA_minus_{cmp_name}"] = paired_block_bootstrap_binary(y_s[n1:], p2_preds["URMA_Default"], p2_preds[cmp_name], block_size=bs)
            ci_ho[f"URMA_minus_{cmp_name}"] = paired_block_bootstrap_binary(y_ho_tgt, ho_preds["URMA_Default"], ho_preds[cmp_name], block_size=bs)
        ci_p2["CalLinCausal_minus_SpikeB2"] = paired_block_bootstrap_binary(y_s[n1:], p2_preds["Calibrated_LinRes_Causal"], p2_preds["SpikeB2_UnitSlope_hl400_l5"], block_size=bs)
        out[rname] = {"metrics": rep_metrics, "p2_block_bootstrap_95ci": ci_p2, "ho_tgt_block_bootstrap_95ci": ci_ho}
    return out


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = {
        "protocol": "Fair Calibrated Linear Residual & kNN audit of PR #24 Spike B2 (paired block-bootstrap B=2000)",
        "device": str(DEVICE),
        "clip": run_clip_audit(),
        "toxicbert": run_toxicbert_audit(),
    }
    res["wall_s"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nDONE in {res['wall_s']}s -> {out_path}")


if __name__ == "__main__":
    main()
