"""Multi-Level Order Flow Imbalance (OFI) & Self-Exciting Hawkes Cascade Detector (New-Age Step 2).

1. ``MultiLevelOFITracker`` (Cont, Kukanov & Stoikov, 2014):
   Measures tick-by-tick *changes* in passive limit-order queues across top-L levels rather than
   static queue snapshots (OBI). Detects silent bid-pulling / spoofing evaporation milliseconds
   before mid-price moves or trade-tape VPIN reacts.

2. ``HawkesCascadeDetector``:
   O(1) recursive exponential-kernel Hawkes point-process intensity filter on forced liquidations
   and aggressive trade sweeps:
       lambda(t) = mu + (lambda(t_-) - mu) * exp(-beta * dt) + alpha * w_k
   Distinguishes an *accelerating* liquidation waterfall (pull passive maker quotes, block knife-catching)
   from *exhaustion rollover* (intensity decaying below 70% of peak while OFI flips to absorption).
"""

from __future__ import annotations

import math
from datetime import datetime

from core.models import OrderBookLevel, OrderBookSnapshot, Side, ensure_utc


class MultiLevelOFITracker:
    """Distance-weighted Cont-Kukanov-Stoikov Multi-Level Order Flow Imbalance in ``[-1.0, +1.0]``."""

    def __init__(
        self,
        *,
        levels: int = 5,
        ewma_alpha: float = 0.35,
        scale_alpha: float = 0.08,
    ) -> None:
        self._levels = max(1, int(levels))
        self._ewma_alpha = min(1.0, max(0.01, float(ewma_alpha)))
        self._scale_alpha = min(1.0, max(0.005, float(scale_alpha)))
        self._prev_bids: tuple[OrderBookLevel, ...] | None = None
        self._prev_asks: tuple[OrderBookLevel, ...] | None = None
        self._ofi_ewma: float = 0.0
        self._depth_scale_ewma: float = 0.0
        self._last_raw_ofi: float = 0.0

    @property
    def raw_ofi(self) -> float:
        return self._last_raw_ofi

    @property
    def normalized_ofi(self) -> float:
        if self._depth_scale_ewma <= 1e-12:
            return 0.0
        val = self._ofi_ewma / self._depth_scale_ewma
        return max(-1.0, min(1.0, val))

    def reset(self) -> None:
        self._prev_bids = None
        self._prev_asks = None
        self._ofi_ewma = 0.0
        self._last_raw_ofi = 0.0

    @staticmethod
    def _bid_delta(cur: OrderBookLevel, prev: OrderBookLevel, tol: float = 1e-12) -> float:
        if cur.price > prev.price + tol:
            return cur.size
        if abs(cur.price - prev.price) <= tol:
            return cur.size - prev.size
        return -prev.size

    @staticmethod
    def _ask_delta(cur: OrderBookLevel, prev: OrderBookLevel, tol: float = 1e-12) -> float:
        if cur.price < prev.price - tol:
            return cur.size
        if abs(cur.price - prev.price) <= tol:
            return cur.size - prev.size
        return -prev.size

    def update(self, snap: OrderBookSnapshot) -> float:
        """Ingest a fresh L2 ``OrderBookSnapshot`` and return normalized OFI in ``[-1.0, +1.0]``."""
        bids = snap.bids[: self._levels]
        asks = snap.asks[: self._levels]
        if not bids or not asks:
            return self.normalized_ofi

        # Weighted top-L book depth for scale-invariant normalization across BTC and micro-cap alts
        weighted_depth = 0.0
        n_cur = min(self._levels, len(bids), len(asks))
        for m in range(n_cur):
            w = 1.0 / (1.0 + 0.5 * m)
            weighted_depth += w * 0.5 * (bids[m].size + asks[m].size)

        if self._depth_scale_ewma <= 1e-12:
            self._depth_scale_ewma = max(weighted_depth, 1e-9)
        else:
            self._depth_scale_ewma = (
                (1.0 - self._scale_alpha) * self._depth_scale_ewma + self._scale_alpha * max(weighted_depth, 1e-9)
            )

        if self._prev_bids is None or self._prev_asks is None:
            self._prev_bids = bids
            self._prev_asks = asks
            self._last_raw_ofi = 0.0
            return 0.0

        n = min(self._levels, len(bids), len(asks), len(self._prev_bids), len(self._prev_asks))
        weighted_ofi = 0.0
        for m in range(n):
            w = 1.0 / (1.0 + 0.5 * m)
            e_bid = self._bid_delta(bids[m], self._prev_bids[m])
            e_ask = self._ask_delta(asks[m], self._prev_asks[m])
            weighted_ofi += w * (e_bid - e_ask)

        self._prev_bids = bids
        self._prev_asks = asks
        self._last_raw_ofi = weighted_ofi
        self._ofi_ewma = (1.0 - self._ewma_alpha) * self._ofi_ewma + self._ewma_alpha * weighted_ofi
        return self.normalized_ofi


class HawkesCascadeDetector:
    """O(1) recursive exponential-kernel Hawkes detector for self-exciting liquidation cascades."""

    def __init__(
        self,
        *,
        mu: float = 0.05,
        alpha: float = 0.85,
        beta: float = 1.25,
        cascade_threshold: float = 1.50,
        rollover_ratio: float = 0.70,
        ref_notional_usd: float = 5_000.0,
    ) -> None:
        if mu < 0.0 or alpha <= 0.0 or beta <= 0.0:
            raise ValueError("Hawkes parameters mu >= 0, alpha > 0, beta > 0 required.")
        if alpha >= beta:
            raise ValueError(f"Stationary Hawkes process requires alpha < beta (got {alpha} >= {beta}).")
        self._mu = float(mu)
        self._alpha = float(alpha)
        self._beta = float(beta)
        self._cascade_threshold = float(cascade_threshold)
        self._rollover_ratio = float(rollover_ratio)
        self._ref_notional_usd = max(100.0, float(ref_notional_usd))

        self._lambda: float = self._mu
        self._last_ts: datetime | None = None
        self._episode_peak: float = 0.0
        self._cascade_sign: int = 0  # -1 = sell/long-liq waterfall, +1 = buy/short-squeeze cascade
        self._signed_pressure: float = 0.0

    @property
    def branching_ratio(self) -> float:
        """Expected fraction of endogenous child liquidations triggered per event (alpha / beta < 1)."""
        return self._alpha / self._beta

    @property
    def cascade_sign(self) -> int:
        return self._cascade_sign

    @property
    def episode_peak(self) -> float:
        return self._episode_peak

    def _decay_to(self, ts: datetime) -> float:
        t = ensure_utc(ts)
        if self._last_ts is None:
            self._last_ts = t
            return self._lambda
        dt = max(0.0, (t - self._last_ts).total_seconds())
        if dt > 0.0:
            decay = math.exp(-self._beta * min(dt, 300.0))
            self._lambda = self._mu + (self._lambda - self._mu) * decay
            self._signed_pressure *= decay
            self._last_ts = t
            if self._lambda < 0.40 * self._cascade_threshold:
                self._episode_peak = 0.0
                self._cascade_sign = 0
        return self._lambda

    def intensity_at(self, now_utc: datetime) -> float:
        """Return time-decayed Hawkes intensity ``lambda(t)`` at ``now_utc``."""
        return self._decay_to(now_utc)

    def on_event(
        self,
        timestamp_utc: datetime,
        *,
        notional_usd: float,
        side: Side,
        is_liquidation: bool = True,
    ) -> float:
        """Update Hawkes intensity with a liquidation print (or large sweep) and return ``lambda(t)``."""
        self._decay_to(timestamp_utc)
        usd = max(0.0, float(notional_usd))
        if is_liquidation:
            weight = min(4.0, 0.75 + math.log1p(usd / self._ref_notional_usd))
        else:
            # Non-liquidation sweeps excite intensity only when large relative to reference notional
            if usd < self._ref_notional_usd * 2.0:
                return self._lambda
            weight = min(1.0, 0.20 * math.log1p(usd / self._ref_notional_usd))

        jump = self._alpha * weight
        self._lambda += jump
        sign = 1.0 if side == Side.BUY else -1.0
        self._signed_pressure += sign * jump

        if self._lambda >= self._cascade_threshold:
            if self._lambda > self._episode_peak:
                self._episode_peak = self._lambda
            self._cascade_sign = 1 if self._signed_pressure >= 0.0 else -1
        return self._lambda

    def is_cascade_active(self, now_utc: datetime) -> bool:
        return self.intensity_at(now_utc) >= self._cascade_threshold

    def is_exhaustion_rollover(self, now_utc: datetime, *, ofi: float, min_reversal_ofi: float = 0.08) -> bool:
        """True when a recent cascade peaked above threshold, decayed below rollover_ratio * peak, AND OFI flipped."""
        cur = self.intensity_at(now_utc)
        if self._episode_peak < self._cascade_threshold or self._cascade_sign == 0:
            return False
        if cur > self._rollover_ratio * self._episode_peak:
            return False
        # Sell waterfall (-1) requires positive bid-absorption OFI; buy squeeze (+1) requires negative ask-absorption OFI
        if self._cascade_sign < 0 and ofi >= min_reversal_ofi:
            return True
        if self._cascade_sign > 0 and ofi <= -min_reversal_ofi:
            return True
        return False
