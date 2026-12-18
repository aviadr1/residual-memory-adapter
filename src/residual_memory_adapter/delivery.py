"""Experimental adjustment of capped delivery times using order exposure."""
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.integrate import trapezoid

DAY_NS = 86_400_000_000_000
GRID = np.linspace(0.0, 30.0, 61)


@dataclass
class BaselineSurvival:
    """Nonparametric baseline conditional survival curves S_0(u | mu_0) and DOW factors."""
    bin_centers: np.ndarray   # (B,) sorted mean base prediction per quantile bin
    S_bins: np.ndarray        # (B, G) empirical survival P(Y > u) on GRID
    H_bins: np.ndarray        # (B, G) cumulative hazard -log(S_bins) on GRID
    dow_mult: np.ndarray      # (7,) delivery intensity multiplier for Mon..Sun

    @classmethod
    def fit(cls, mu_train: np.ndarray, y_train: np.ndarray,
            receipt_train: np.ndarray, n_bins: int = 20) -> "BaselineSurvival":
        mu = np.clip(np.asarray(mu_train, dtype=float), 0.0, 30.0)
        y = np.asarray(y_train, dtype=float)

        # Quantile-binned empirical survival curves
        n_bins = min(n_bins, len(mu))
        order = np.argsort(mu, kind="stable")
        chunks = np.array_split(order, n_bins)
        centers = np.zeros(len(chunks), dtype=float)
        S_bins = np.zeros((len(chunks), len(GRID)), dtype=float)

        for b, idx in enumerate(chunks):
            centers[b] = float(mu[idx].mean())
            yb = y[idx]
            # Strictly empirical survival P(T > u) on GRID.
            # Orders with y == 30.0 are right-censored at 30 (timeout/missing receipt),
            # NOT delivered at u = 30.0, so at u == 30.0 survival is P(y >= 30.0).
            at_cap = GRID[None, :] >= 30.0
            surv = np.where(at_cap, yb[:, None] >= 30.0, yb[:, None] > GRID[None, :]).mean(axis=0)
            surv = np.clip(surv, 1e-4, 1.0)
            surv[0] = 1.0
            # Enforce monotone non-increasing
            surv = np.minimum.accumulate(surv)
            S_bins[b] = surv

        H_bins = -np.log(S_bins)

        # Day-of-week delivery intensity multipliers from observed deliveries (y < 30)
        delivered = y < 30.0
        dows = (np.asarray(receipt_train)[delivered].astype('datetime64[D]').astype(int) + 3) % 7
        counts = np.bincount(dows, minlength=7).astype(float)
        # Mild Laplace smoothing to avoid zero division on tiny subsets
        counts = counts + 1.0
        dow_mult = counts / counts.mean()

        return cls(
            bin_centers=centers,
            S_bins=S_bins,
            H_bins=H_bins,
            dow_mult=dow_mult,
        )

    def _interp_weights(self, mu: np.ndarray):
        """Linear interpolation indices and weights across bin_centers."""
        mu_c = np.clip(mu, self.bin_centers[0], self.bin_centers[-1])
        hi = np.searchsorted(self.bin_centers, mu_c, side="right")
        hi = np.clip(hi, 1, len(self.bin_centers) - 1)
        lo = hi - 1
        denom = np.maximum(self.bin_centers[hi] - self.bin_centers[lo], 1e-9)
        w = np.clip((mu_c - self.bin_centers[lo]) / denom, 0.0, 1.0)
        return lo, hi, w

    def cumulative_hazard(self, mu: np.ndarray, age: np.ndarray) -> np.ndarray:
        """Evaluate baseline cumulative hazard Lambda_0(age | mu) via bilinear interpolation."""
        lo, hi, w = self._interp_weights(mu)
        a = np.clip(age, 0.0, 30.0)
        pos = a * 2.0  # since GRID step is 0.5 days
        g_lo = np.minimum(np.floor(pos).astype(int), len(GRID) - 2)
        g_hi = g_lo + 1
        gw = pos - g_lo

        # Interpolate in age for both lo and hi mu-bins, then across mu
        h_lo = (1.0 - gw) * self.H_bins[lo, g_lo] + gw * self.H_bins[lo, g_hi]
        h_hi = (1.0 - gw) * self.H_bins[hi, g_lo] + gw * self.H_bins[hi, g_hi]
        return (1.0 - w) * h_lo + w * h_hi

    def survival_delta(self, mu: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Approximate the Lehmann / PH restricted-mean shift:
            Delta(mu, theta) = integral_0^30 [S_0(u | mu)^theta - S_0(u | mu)] du.
        At theta = 1.0, Delta is identically 0.0.
        """
        lo, hi, w = self._interp_weights(mu)
        S_curve = (1.0 - w)[:, None] * self.S_bins[lo] + w[:, None] * self.S_bins[hi]
        th = np.asarray(theta, dtype=float)[:, None]
        shifted = np.power(S_curve, th)
        return trapezoid(shifted - S_curve, GRID, axis=1)


class MartingaleHazardTracker:
    """Daily decayed delivery counts with regional shrinkage.

    Tracks observed deliveries O_d and expected baseline hazard exposure E_d
    across ALL orders at risk (both delivered and still-pending) during [d-1, d).
    """

    def __init__(
        self,
        half_life: float = 7.0,
        prior_global: float = 50.0,
        prior_region: float = 60.0,
        n_regions: int = 1,
        theta_bounds: tuple[float, float] = (0.25, 3.0),
    ):
        self.half_life = float(half_life)
        self.gamma = float(0.5 ** (1.0 / half_life))
        self.prior_global = float(prior_global)
        self.prior_region = float(prior_region)
        self.n_regions = n_regions
        self.theta_min, self.theta_max = theta_bounds
        self.reset()

    def reset(self):
        self.O_global = 0.0
        self.E_global = 0.0
        self.O_reg = np.zeros(self.n_regions, dtype=float)
        self.E_reg = np.zeros(self.n_regions, dtype=float)

    def update_day(
        self,
        day: np.datetime64,
        bought_active: np.ndarray,
        receipt_active: np.ndarray,
        mu_active: np.ndarray,
        reg_active: np.ndarray,
        surv: BaselineSurvival,
    ) -> tuple[float, float]:
        """Ingest counting-process increments from [day - 1d, day).

        Strictly causal: only uses whether receipt occurred strictly before `day`.
        Any order with receipt >= day is treated identically as right-censored
        (still pending) at midnight `day`, regardless of its future receipt date.
        """
        day_ns = int(day.astype('datetime64[ns]').astype(np.int64))
        prev_ns = day_ns - DAY_NS

        # Decay previous sufficient statistics
        self.O_global *= self.gamma
        self.E_global *= self.gamma
        self.O_reg *= self.gamma
        self.E_reg *= self.gamma

        if len(bought_active) == 0:
            return 0.0, 0.0

        # Active risk set during [day - 1, day):
        # purchased before `day`, age at `day - 1` < 30 days, not delivered before `day - 1`.
        age_start = np.maximum(0.0, (prev_ns - bought_active) / DAY_NS)
        at_risk = (bought_active < day_ns) & (age_start < 30.0) & (receipt_active >= prev_ns)
        if not np.any(at_risk):
            return 0.0, 0.0

        b = bought_active[at_risk]
        r = receipt_active[at_risk]
        m = mu_active[at_risk]
        rg = reg_active[at_risk]
        a_start = age_start[at_risk]

        # Event dN = 1 iff delivered in [day - 1, day) AND strictly before 30-day timeout
        mature_ns = b + 30 * DAY_NS
        delivered_today = (r >= prev_ns) & (r < day_ns) & (r < mature_ns)

        # Exposure ends at actual delivery time if delivered today, else min(30, age at midnight)
        a_end_midnight = np.minimum(30.0, (day_ns - b) / DAY_NS)
        a_stop = np.where(delivered_today, (r - b) / DAY_NS, a_end_midnight)
        a_stop = np.maximum(a_stop, a_start)

        # Baseline cumulative hazard increment scaled by calendar day-of-week factor
        dow = (day_ns // DAY_NS + 2) % 7
        dH = surv.cumulative_hazard(m, a_stop) - surv.cumulative_hazard(m, a_start)
        dH = np.maximum(dH, 0.0) * surv.dow_mult[dow]

        dN = delivered_today.astype(float)
        o_day = float(dN.sum())
        e_day = float(dH.sum())

        self.O_global += o_day
        self.E_global += e_day
        self.O_reg += np.bincount(rg, weights=dN, minlength=self.n_regions)
        self.E_reg += np.bincount(rg, weights=dH, minlength=self.n_regions)
        return o_day, e_day

    def theta_global(self) -> float:
        th = (self.prior_global + self.O_global) / (self.prior_global + self.E_global)
        return float(np.clip(th, self.theta_min, self.theta_max))

    def theta_for_regions(self, reg: np.ndarray) -> np.ndarray:
        th_g = self.theta_global()
        th_r = (self.prior_region * th_g + self.O_reg) / (self.prior_region + self.E_reg)
        th_r = np.clip(th_r, self.theta_min, self.theta_max)
        return th_r[reg]


class PendingOrderAdapter:
    """Adjust checkout predictions of days to receipt capped at 30 days.

    Initialize with one model's predictions and labels on fully mature
    orders only. A timeout or missing receipt has duration 30. Supply
    receipt timestamps as datetime64, using NaT for undelivered orders.
    Use a common, timezone-naive clock throughout. Whenever the model
    changes, rebuild calibration and replay recent exposure under it.

    Call update_day at consecutive midnights with all orders at risk
    during the preceding day, including deliveries and open orders.
    Specify integer regions in [0, n_regions) for local adjustments.
    This plug-in estimator assumes historical survival curves remain
    informative about outstanding orders.
    """

    def __init__(self, base, duration, receipts, *, n_regions=1,
                 half_life=7., prior_global=50., prior_region=60.):
        self.n_regions = index(n_regions)
        strengths = np.array([half_life, prior_global, prior_region])
        if self.n_regions < 1 or not np.isfinite(strengths).all() or np.any(strengths <= 0):
            raise ValueError("region count, half-life and prior strengths must be positive")
        p = self._predictions(base)
        y = np.asarray(duration, dtype=float)
        r = np.asarray(receipts, dtype="datetime64[ns]")
        if len(p) < 2 or y.shape != p.shape or r.shape != p.shape:
            raise ValueError("expected at least two aligned mature orders")
        if not np.isfinite(y).all() or np.any((y < 0) | (y > 30) | ((y < 30) & np.isnat(r))):
            raise ValueError("expected durations in [0, 30] with receipts before timeout")
        self._survival = BaselineSurvival.fit(p, y, r)
        self._tracker = MartingaleHazardTracker(half_life, prior_global, prior_region, self.n_regions)
        self._last_day = None

    @staticmethod
    def _predictions(base):
        p = np.asarray(base, dtype=float)
        if p.ndim != 1 or not np.isfinite(p).all():
            raise ValueError("expected a finite vector of delivery predictions")
        return np.clip(p, 0., 30.)

    def _regions(self, regions, p):
        ids = np.asarray(regions)
        if ids.shape != p.shape or (len(ids) and (ids.dtype.kind not in "iu" or
                np.any(ids < 0) or np.any(ids >= self.n_regions))):
            raise ValueError("expected one valid integer region per order")
        return ids.astype(np.intp, copy=False)

    def update_day(self, day, purchased, receipts, base, *, regions=None):
        """Process [day - 1, day). Return delivery count and expected exposure."""
        cutoff = np.datetime64(day, "ns")
        if np.isnat(cutoff) or cutoff != cutoff.astype("datetime64[D]"):
            raise ValueError("expected a midnight cutoff")
        if self._last_day is not None and cutoff - self._last_day != np.timedelta64(1, "D"):
            raise ValueError("advance one calendar day at a time")
        p = self._predictions(base)
        bought = np.asarray(purchased, dtype="datetime64[ns]")
        receipt = np.asarray(receipts, dtype="datetime64[ns]")
        if bought.shape != p.shape or receipt.shape != p.shape or np.isnat(bought).any():
            raise ValueError("expected aligned purchase and receipt times")
        if np.any(receipt < bought):
            raise ValueError("receipt before purchase")
        # Never use a future delivery timestamp to compute exposure.
        receipt = np.where(receipt < cutoff, receipt, cutoff)
        if regions is None and self.n_regions != 1 and len(p):
            raise ValueError("missing region ids for regional update")
        ids = np.zeros(len(p), dtype=int) if regions is None else self._regions(regions, p)
        stats = self._tracker.update_day(cutoff, bought.view("i8"), receipt.view("i8"),
                                         p, ids, self._survival)
        self._last_day = cutoff
        return stats

    def predict(self, base, *, regions=None):
        """Apply the current correction. Omit regions for global speed only."""
        p = self._predictions(base)
        if regions is None:
            speed = np.full_like(p, self._tracker.theta_global())
        else:
            speed = self._tracker.theta_for_regions(self._regions(regions, p))
        return np.clip(p + self._survival.survival_delta(p, speed), 0., 30.)
