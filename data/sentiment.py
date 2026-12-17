"""Bybit v5 live Funding-Rate & Open-Interest sentiment client for positioning-aware sizing."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from config.settings import Settings
from core.models import AssetClass, Instrument, Side, utc_now


class SentimentSnapshot(BaseModel):
    """Perpetual futures derivatives-positioning snapshot (funding, velocity, basis & OI x Price matrix)."""

    symbol: str
    funding_rate_8h: float = 0.0
    funding_velocity_8h: float = 0.0  # Change vs previous 8h funding interval
    basis_bps: float = 0.0  # (mark_price - index_price) / index_price * 10,000
    open_interest: float = 0.0
    oi_change_pct: float = 0.0
    price_change_1h_pct: float = 0.0
    long_short_buy_ratio: float | None = None  # Bybit retail account buyRatio in [0, 1]
    regime: str = "neutral"  # crowded_long | crowded_short | neutral
    oi_price_regime: str = "neutral"  # fresh_long_trend | fresh_short_trend | short_squeeze_exhaustion | long_liquidation_exhaustion | neutral
    timestamp: datetime = Field(default_factory=utc_now)

    def size_multiplier(self, side: Side) -> float:
        """Adjust position size using funding crowding, OI x Price confirmation, basis, and retail L/S ratio.

        - Crowded funding (>= ±0.05%/8h): throttles crowded side (0.50x), rewards carry side (1.15x).
        - OI x Price Matrix:
          * ``fresh_long_trend`` (price↑ + OI↑): boosts LONG (1.10x), trims counter-trend SHORT (0.80x).
          * ``fresh_short_trend`` (price↓ + OI↑): boosts SHORT (1.10x), trims counter-trend LONG (0.80x).
          * ``short_squeeze_exhaustion`` (price↑ + OI↓): throttles chasing LONG (0.70x).
          * ``long_liquidation_exhaustion`` (price↓ + OI↓): throttles chasing SHORT (0.70x).
        - Retail Long/Short Account Ratio contrarian crowding guard:
          * ``buy_ratio >= 0.72`` (retail heavily long): trims LONG (0.80x), boosts SHORT (1.10x).
          * ``buy_ratio <= 0.28`` (retail heavily short): trims SHORT (0.80x), boosts LONG (1.10x).
        - Extreme perp basis (> ±25 bps) applies a mild crowding dampener (0.85x) on the crowded side.
        """
        mult = 1.0
        if self.regime == "crowded_long":
            mult *= 0.50 if side == Side.BUY else 1.15
        elif self.regime == "crowded_short":
            mult *= 0.50 if side == Side.SELL else 1.15

        if self.oi_price_regime == "fresh_long_trend":
            mult *= 1.10 if side == Side.BUY else 0.80
        elif self.oi_price_regime == "fresh_short_trend":
            mult *= 1.10 if side == Side.SELL else 0.80
        elif self.oi_price_regime == "short_squeeze_exhaustion" and side == Side.BUY:
            mult *= 0.70
        elif self.oi_price_regime == "long_liquidation_exhaustion" and side == Side.SELL:
            mult *= 0.70

        if self.long_short_buy_ratio is not None:
            if self.long_short_buy_ratio >= 0.72:
                mult *= 0.80 if side == Side.BUY else 1.10
            elif self.long_short_buy_ratio <= 0.28:
                mult *= 0.80 if side == Side.SELL else 1.10

        if self.basis_bps >= 25.0 and side == Side.BUY:
            mult *= 0.85
        elif self.basis_bps <= -25.0 and side == Side.SELL:
            mult *= 0.85

        return round(max(0.40, min(1.25, mult)), 4)


class BybitSentimentClient:
    """Fetches public Bybit v5 funding rate and open interest data (zero auth required)."""

    def __init__(
        self,
        settings: Settings,
        http_client: Any | None = None,
        *,
        crowded_funding_threshold: float = 0.0005,
    ) -> None:
        self._settings = settings
        self._http = http_client
        self._threshold = crowded_funding_threshold

    def _ensure_http(self) -> Any:
        if self._http is None:
            from pybit.unified_trading import HTTP

            self._http = HTTP(testnet=self._settings.bybit_testnet)
        return self._http

    async def fetch_sentiment(self, instrument: Instrument) -> SentimentSnapshot:
        """Fetch current 8h funding rate and recent 1h open interest % change."""
        if instrument.asset_class != AssetClass.CRYPTO_PERP:
            return SentimentSnapshot(symbol=instrument.symbol, regime="neutral")

        http = self._ensure_http()
        ticker_resp = await asyncio.to_thread(
            http.get_tickers,
            category="linear",
            symbol=instrument.symbol,
        )
        ticker_items = ticker_resp.get("result", {}).get("list", [])
        item = ticker_items[0] if ticker_items else {}
        funding_rate = float(item.get("fundingRate") or 0.0)
        open_interest = float(item.get("openInterest") or 0.0)
        mark_px = float(item.get("markPrice") or item.get("lastPrice") or 0.0)
        index_px = float(item.get("indexPrice") or 0.0)
        basis_bps = ((mark_px - index_px) / index_px * 10_000.0) if (mark_px > 0 and index_px > 0) else 0.0
        price_chg_1h = float(item.get("price24hPcnt") or 0.0) / 12.0  # fallback proxy if 1h return not supplied

        oi_change_pct = 0.0
        if hasattr(http, "get_open_interest"):
            oi_resp = await asyncio.to_thread(
                http.get_open_interest,
                category="linear",
                symbol=instrument.symbol,
                intervalTime="1h",
                limit=2,
            )
            oi_items = oi_resp.get("result", {}).get("list", [])
            if len(oi_items) >= 2:
                latest_oi = float(oi_items[0].get("openInterest") or 0.0)
                prev_oi = float(oi_items[1].get("openInterest") or 0.0)
                if prev_oi > 0:
                    oi_change_pct = (latest_oi - prev_oi) / prev_oi
                    open_interest = latest_oi

        funding_velocity = 0.0
        if hasattr(http, "get_funding_rate_history"):
            try:
                fh_resp = await asyncio.to_thread(
                    http.get_funding_rate_history,
                    category="linear",
                    symbol=instrument.symbol,
                    limit=2,
                )
                fh_items = fh_resp.get("result", {}).get("list", [])
                if fh_items:
                    prev_fr = float(fh_items[0].get("fundingRate") or 0.0)
                    funding_velocity = funding_rate - prev_fr
            except Exception:
                funding_velocity = 0.0

        ls_buy_ratio: float | None = None
        if hasattr(http, "get_long_short_ratio"):
            try:
                ls_resp = await asyncio.to_thread(
                    http.get_long_short_ratio,
                    category="linear",
                    symbol=instrument.symbol,
                    period="1h",
                    limit=1,
                )
                ls_items = ls_resp.get("result", {}).get("list", [])
                if ls_items and ls_items[0].get("buyRatio") is not None:
                    ls_buy_ratio = float(ls_items[0]["buyRatio"])
            except Exception:
                ls_buy_ratio = None

        if funding_rate >= self._threshold:
            regime = "crowded_long"
        elif funding_rate <= -self._threshold:
            regime = "crowded_short"
        else:
            regime = "neutral"

        oi_price_regime = classify_oi_price_regime(price_chg_1h, oi_change_pct)

        return SentimentSnapshot(
            symbol=instrument.symbol,
            funding_rate_8h=funding_rate,
            funding_velocity_8h=funding_velocity,
            basis_bps=basis_bps,
            open_interest=open_interest,
            oi_change_pct=oi_change_pct,
            price_change_1h_pct=price_chg_1h,
            long_short_buy_ratio=ls_buy_ratio,
            regime=regime,
            oi_price_regime=oi_price_regime,
            timestamp=utc_now(),
        )


def classify_oi_price_regime(price_change_pct: float, oi_change_pct: float, *, threshold: float = 0.005) -> str:
    """Classify derivatives positioning via the institutional Open Interest x Price matrix."""
    if price_change_pct >= threshold and oi_change_pct >= threshold:
        return "fresh_long_trend"
    if price_change_pct <= -threshold and oi_change_pct >= threshold:
        return "fresh_short_trend"
    if price_change_pct >= threshold and oi_change_pct <= -threshold:
        return "short_squeeze_exhaustion"
    if price_change_pct <= -threshold and oi_change_pct <= -threshold:
        return "long_liquidation_exhaustion"
    return "neutral"
