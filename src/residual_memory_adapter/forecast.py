"""Causal correction of fixed-horizon point forecasts without model access."""
from collections import deque
from operator import index

import numpy as np


class ForecastBlend:
    """Learn one convex weight for a second forecast from completed blocks.

    Issue predict(base, reference), then update(base, reference, actual).
    Missing reference values fall back to the base. One call to update
    counts as one block, regardless of its size.
    """

    def __init__(self, *, half_life: float = 56.):
        if not np.isfinite(half_life) or half_life <= 0:
            raise ValueError("half_life must be finite and positive")
        self._decay = 0.5 ** (1 / half_life)
        self._dot = self._norm = 0.

    @property
    def weight(self) -> float:
        """Least-squares reference weight clipped to the unit interval."""
        return float(np.clip(self._dot / self._norm, 0., 1.)) if self._norm > 0 else 0.

    @staticmethod
    def _vectors(*args):
        values = [np.asarray(a, dtype=float) for a in args]
        if any(v.ndim != 1 or v.shape != values[0].shape or np.isinf(v).any() for v in values):
            raise ValueError("expected aligned forecast vectors with finite values or NaN")
        return values

    def predict(self, base, reference):
        p, ref = self._vectors(base, reference)
        return p + self.weight * np.where(np.isfinite(ref), ref - p, 0.)

    def update(self, base, reference, actual):
        p, ref, y = self._vectors(base, reference, actual)
        valid = np.isfinite(p) & np.isfinite(y) & np.isfinite(ref)
        gap = (ref - p)[valid]
        self._dot = self._decay * self._dot + gap @ (y - p)[valid]
        self._norm = self._decay * self._norm + gap @ gap


class ForecastAdapter:
    """Learn from one forecaster's sequential, nonoverlapping blocks.

    Call predict(base) before outcomes arrive. Then call update(base, actual)
    once with the same unadjusted forecast before predicting the next block.
    Both inputs have shape (horizon,). Missing pairs (NaNs) are ignored.
    Advance even on missing blocks to preserve the seasonal clock. Keep
    one instance per series and model.

    Optionally supply a second, contemporaneous forecast as reference
    to both calls. Use the exact same reference at update time. Missing
    reference values contribute zero disagreement.

    period counts blocks per cycle, e.g. 7 for daily forecasts of 24 hourly
    values. half_life is measured in blocks. Ridge coefficients are shared
    across leads. Shrinkage depends on earlier out-of-sample corrections.
    This is a squared-error heuristic. It can still increase error.
    """

    def __init__(self, horizon: int, *, period: int = 7, half_life: float = 56.0):
        self.horizon = index(horizon)
        self.period = index(period)
        if min(self.horizon, self.period) < 1:
            raise ValueError("horizon and period must be positive")
        if not np.isfinite(half_life) or half_life <= 0:
            raise ValueError("half_life must be finite and positive")
        self._decay = 0.5 ** (1.0 / half_life)
        self._history = deque(maxlen=self.period)
        self._profiles = np.zeros((3, self.horizon))
        self._rates = 1 - 0.5 ** (1 / np.array([2., 7., 28.])[:, None])
        self._gram = self._rhs = None
        self._count = self._sse = 0.
        self._dot = self._norm = 0.

    def _vector(self, a):
        v = np.asarray(a, dtype=float)
        if v.shape != (self.horizon,) or np.isinf(v).any():
            raise ValueError(f"expected shape ({self.horizon},) with finite values or NaN")
        return v

    def _features(self, base, reference):
        mean = base[~np.isnan(base)].mean() if np.isfinite(base).any() else 0.
        p = np.where(np.isnan(base), mean, base)
        prev = np.r_[p[0], p[:-1]]
        nxt = np.r_[p[1:], p[-1]]
        ones = np.ones_like(p)
        cols = [ones, p - mean, nxt - prev, nxt + prev - 2 * p]
        for lag in (1, self.period):
            if len(self._history) >= lag:
                old, error = self._history[-lag]
                change = np.where(np.isnan(old), 0., p - old)
            else:
                change = error = np.zeros_like(p)
            cols.extend([change, error, ones * error.mean()])
        for profile in self._profiles:
            cols.extend([profile, ones * profile.mean()])
        other = base if reference is None else self._vector(reference)
        gap = np.where(np.isfinite(other) & np.isfinite(base), other - base, 0.)
        cols.extend([gap, ones * gap.mean()])
        return np.column_stack(cols)

    @property
    def correction_weight(self) -> float:
        """Fraction of the raw correction supported by previous forecasts."""
        return float(np.clip(self._dot / self._norm, 0., 1.)) if self._norm > 0 else 0.

    def _correction(self, x):
        if not self._count or not self._sse:
            return np.zeros(self.horizon)
        # Scale by past RMS and regularize by eight blocks of observations.
        rms = np.sqrt(self._sse / self._count)
        scale = np.sqrt(self._gram.diagonal() / self._count)
        scale[1:] = np.maximum(scale[1:], 0.1 * rms)
        gram = self._gram / scale[:, None] / scale
        gram.flat[::len(gram) + 1] += 8 * self.horizon
        coef = np.linalg.solve(gram, self._rhs / scale)
        return np.clip((x / scale) @ coef, -2 * rms, 2 * rms)

    def predict(self, base, *, reference=None, shrink: bool = True) -> np.ndarray:
        """Return an adjusted copy. Use shrink=False to inspect the raw fit."""
        p = self._vector(base)
        weight = self.correction_weight if shrink else 1.
        return p + weight * self._correction(self._features(p, reference))

    def update(self, base, actual, *, reference=None) -> None:
        """Advance one block using original forecasts and newly observed labels."""
        p, y = self._vector(base), self._vector(actual)
        valid = np.isfinite(p) & np.isfinite(y)
        x = self._features(p, reference)
        error = np.where(valid, y - p, 0.)
        # Score counterfactual corrections before fitting, even when the
        # deployed forecast used a zero weight.
        delta = self._correction(x)[valid]
        z, e = x[valid], error[valid]
        decay = self._decay
        self._dot = decay * self._dot + delta @ e
        self._norm = decay * self._norm + delta @ delta
        if self._gram is None:
            self._gram = np.zeros((x.shape[1], x.shape[1]))
            self._rhs = np.zeros(x.shape[1])
        self._gram = decay * self._gram + z.T @ z
        self._rhs = decay * self._rhs + z.T @ e
        self._count = decay * self._count + len(e)
        self._sse = decay * self._sse + e @ e
        self._profiles += self._rates * (error - self._profiles) * valid
        self._history.append((p.copy(), error))
