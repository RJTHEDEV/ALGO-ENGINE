"""Cross-Market Breadth Engine & Deribit Options Implied Volatility (DVOL) Client.

Zero-API-key institutional market intelligence:
1. ``compute_market_breadth`` — Aggregates 4h trend direction & ADX across the entire watchlist
   to classify true macro breadth (``RISK_ON``, ``RISK_OFF``, or ``ROTATION``) and compute
   directional sizing tilt multipliers.
2. ``DeribitDVOLClient`` — Queries Deribit's public ``get_volatility_index_data`` endpoint
   (BTC 30-day Implied Volatility Index) to detect options-implied tail-risk stress before
   spot/perp flash crashes and throttle leverage automatically.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import requests

from core.models import Side, utc_now

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MarketBreadthSnapshot:
    """Cross-watchlist 4h trend breadth and directional tilt."""

    total_pairs: int
    bull_count: int
    bear_count: int
    chop_count: int
    bull_pct: float
    bear_pct: float
    regime: str  # RISK_ON | RISK_OFF | ROTATION

    def size_multiplier(self, side: Side) -> float:
        """Tilt position size with strong cross-market breadth while trimming counter-tape fights."""
        if self.regime == "RISK_ON":
            return 1.08 if side == Side.BUY else 0.78
        if self.regime == "RISK_OFF":
            return 1.08 if side == Side.SELL else 0.78
        return 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total_pairs,
            "bull": self.bull_count,
            "bear": self.bear_count,
            "chop": self.chop_count,
            "bull_pct": round(self.bull_pct, 1),
            "bear_pct": round(self.bear_pct, 1),
            "regime": self.regime,
        }


def compute_market_breadth(per_sym_scan: dict[str, dict[str, Any]]) -> MarketBreadthSnapshot:
    """Compute cross-watchlist breadth from per-symbol scanner snapshots (``htf_trend``, ``htf_adx``)."""
    bull = 0
    bear = 0
    chop = 0
    total = 0
    for info in per_sym_scan.values():
        if not isinstance(info, dict) or "htf_trend" not in info:
            continue
        total += 1
        adx = float(info.get("htf_adx") or 0.0)
        trend = str(info.get("htf_trend") or "")
        if adx < 20.0:
            chop += 1
        elif trend == "BULL":
            bull += 1
        elif trend == "BEAR":
            bear += 1

    if total == 0:
        return MarketBreadthSnapshot(0, 0, 0, 0, 0.0, 0.0, "ROTATION")

    trending = max(1, bull + bear)
    bull_pct = (bull / total) * 100.0
    bear_pct = (bear / total) * 100.0

    # Require >= 65% of trending pairs (and >= 50% of total pairs) aligned for RISK_ON / RISK_OFF
    if bull / trending >= 0.68 and bull_pct >= 50.0:
        regime = "RISK_ON"
    elif bear / trending >= 0.68 and bear_pct >= 50.0:
        regime = "RISK_OFF"
    else:
        regime = "ROTATION"

    return MarketBreadthSnapshot(
        total_pairs=total,
        bull_count=bull,
        bear_count=bear,
        chop_count=chop,
        bull_pct=bull_pct,
        bear_pct=bear_pct,
        regime=regime,
    )


@dataclass(frozen=True, slots=True)
class DVOLSnapshot:
    """Deribit 30-day BTC Options Implied Volatility (DVOL) stress snapshot."""

    currency: str
    dvol_now: float
    dvol_30d_mean: float
    zscore: float
    regime: str  # CALM | ELEVATED | TAIL_STRESS
    timestamp_utc: datetime

    @property
    def size_multiplier(self) -> float:
        """Throttle leverage/size automatically when options desks price tail-risk stress."""
        if self.regime == "TAIL_STRESS":
            return 0.65
        if self.regime == "ELEVATED":
            return 0.85
        return 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "currency": self.currency,
            "dvol": round(self.dvol_now, 1),
            "mean_30d": round(self.dvol_30d_mean, 1),
            "zscore": round(self.zscore, 2),
            "regime": self.regime,
            "mult": self.size_multiplier,
        }


class DeribitDVOLClient:
    """Public Deribit Options Implied Volatility (DVOL) fetcher with 15-minute TTL cache (zero auth)."""

    _ENDPOINT = "https://www.deribit.com/api/v2/public/get_volatility_index_data"

    def __init__(
        self,
        *,
        currency: str = "BTC",
        cache_ttl_seconds: float = 900.0,
        get_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._currency = currency.upper()
        self._cache_ttl = max(30.0, cache_ttl_seconds)
        self._get_fn = get_fn or requests.get
        self._cached: tuple[float, DVOLSnapshot] | None = None

    @property
    def latest(self) -> DVOLSnapshot | None:
        return self._cached[1] if self._cached is not None else None

    async def fetch_dvol(self, *, force: bool = False) -> DVOLSnapshot | None:
        """Fetch latest 30d BTC DVOL hourly series and compute z-score stress regime."""
        now_m = time.monotonic()
        if not force and self._cached is not None and (now_m - self._cached[0]) < self._cache_ttl:
            return self._cached[1]

        end_dt = utc_now()
        start_dt = end_dt - timedelta(days=30)
        params = {
            "currency": self._currency,
            "start_timestamp": int(start_dt.timestamp() * 1000),
            "end_timestamp": int(end_dt.timestamp() * 1000),
            "resolution": "3600",
        }
        try:
            resp = await asyncio.to_thread(self._get_fn, self._ENDPOINT, params=params, timeout=6)
            payload = resp.json() if hasattr(resp, "json") else resp
            rows = (payload.get("result") or {}).get("data") or []
            # Each row: [timestamp_ms, open, high, low, close]
            closes = [float(r[4]) for r in rows if isinstance(r, (list, tuple)) and len(r) >= 5 and float(r[4]) > 0]
            if len(closes) < 10:
                return self.latest
            arr = np.array(closes, dtype=float)
            dvol_now = float(arr[-1])
            mean_30d = float(np.mean(arr))
            std_30d = float(np.std(arr, ddof=1))
            z = ((dvol_now - mean_30d) / std_30d) if std_30d > 1e-6 else 0.0

            if z >= 1.5 or dvol_now >= 80.0:
                regime = "TAIL_STRESS"
            elif z >= 0.75 or dvol_now >= 65.0:
                regime = "ELEVATED"
            else:
                regime = "CALM"

            snap = DVOLSnapshot(
                currency=self._currency,
                dvol_now=dvol_now,
                dvol_30d_mean=mean_30d,
                zscore=z,
                regime=regime,
                timestamp_utc=end_dt,
            )
            self._cached = (now_m, snap)
            return snap
        except Exception as exc:
            logger.debug("Deribit DVOL fetch skipped: %s", exc)
            return self.latest
