"""Bybit v5 live Funding-Rate & Open-Interest sentiment client for positioning-aware sizing."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from config.settings import Settings
from core.models import AssetClass, Instrument, Side, utc_now


class SentimentSnapshot(BaseModel):
    """Perpetual futures positioning snapshot (funding rate + open interest delta)."""

    symbol: str
    funding_rate_8h: float = 0.0
    open_interest: float = 0.0
    oi_change_pct: float = 0.0
    regime: str = "neutral"  # crowded_long | crowded_short | neutral
    timestamp: datetime = Field(default_factory=utc_now)

    def size_multiplier(self, side: Side) -> float:
        """Adjust position size inversely to crowded funding to avoid squeezes and capture carry.

        - ``crowded_long`` (funding >= +0.05% / 8h): throttle longs to 0.5x, boost shorts to 1.15x.
        - ``crowded_short`` (funding <= -0.05% / 8h): throttle shorts to 0.5x, boost longs to 1.15x.
        - ``neutral``: 1.0x.
        """
        if self.regime == "crowded_long":
            return 0.50 if side == Side.BUY else 1.15
        if self.regime == "crowded_short":
            return 0.50 if side == Side.SELL else 1.15
        return 1.0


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
        funding_rate = float(ticker_items[0].get("fundingRate") or 0.0) if ticker_items else 0.0
        open_interest = float(ticker_items[0].get("openInterest") or 0.0) if ticker_items else 0.0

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

        if funding_rate >= self._threshold:
            regime = "crowded_long"
        elif funding_rate <= -self._threshold:
            regime = "crowded_short"
        else:
            regime = "neutral"

        return SentimentSnapshot(
            symbol=instrument.symbol,
            funding_rate_8h=funding_rate,
            open_interest=open_interest,
            oi_change_pct=oi_change_pct,
            regime=regime,
            timestamp=utc_now(),
        )
