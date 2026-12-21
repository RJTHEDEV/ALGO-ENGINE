"""Global Stablecoin Mint/Burn Macro Liquidity Fuel via DefiLlama Public API (Tier 2 Intel #4).

Polls ``https://stablecoins.llama.fi/stablecoins?includePrices=false`` (100% free, zero API key,
cached 30-minute TTL, executed off-thread) to measure total ``USDT + USDC`` circulating dollar
supply and its 7-day / 30-day net mint or burn delta:
- ``INFLOW_EXPANSION`` (7d net mint >= +$1.0B): fresh institutional dry powder entering crypto.
- ``NEUTRAL``: normal stablecoin float.
- ``LIQUIDITY_DRAIN`` (7d net burn <= -$1.0B): capital exiting crypto -> defensive ``0.85x`` alt-LONG trim.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Literal

import requests

from core.models import Side, utc_now

logger = logging.getLogger(__name__)

DEFILLAMA_STABLECOINS_URL = "https://stablecoins.llama.fi/stablecoins"
LiquidityRegime = Literal["INFLOW_EXPANSION", "NEUTRAL", "LIQUIDITY_DRAIN"]


@dataclass(frozen=True, slots=True)
class StablecoinLiquiditySnapshot:
    timestamp_utc: datetime
    usdt_supply_b: float = 0.0
    usdc_supply_b: float = 0.0
    total_supply_b: float = 0.0
    delta_7d_b: float = 0.0
    delta_30d_b: float = 0.0
    delta_7d_pct: float = 0.0
    regime: LiquidityRegime = "NEUTRAL"

    def size_multiplier(self, side: Side) -> float:
        """Trim altcoin LONG exposure to 0.85x only during active -$1.0B+ 7-day stablecoin burns."""
        if self.regime == "LIQUIDITY_DRAIN" and side == Side.BUY:
            return 0.85
        return 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_b": round(self.total_supply_b, 2),
            "usdt_b": round(self.usdt_supply_b, 2),
            "usdc_b": round(self.usdc_supply_b, 2),
            "delta_7d_b": round(self.delta_7d_b, 2),
            "delta_30d_b": round(self.delta_30d_b, 2),
            "delta_7d_pct": round(self.delta_7d_pct, 2),
            "regime": self.regime,
        }


class StablecoinLiquidityClient:
    """Cached async client tracking global USDT + USDC 7d/30d net mint/burn flows."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 1_800.0,
        expansion_threshold_b: float = 1.0,
        drain_threshold_b: float = -1.0,
        http_get_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._ttl = max(60.0, float(ttl_seconds))
        self._exp_b = float(expansion_threshold_b)
        self._drain_b = float(drain_threshold_b)
        self._get = http_get_fn or requests.get
        self._cache: tuple[float, StablecoinLiquiditySnapshot] | None = None

    @property
    def latest(self) -> StablecoinLiquiditySnapshot | None:
        return self._cache[1] if self._cache is not None else None

    @staticmethod
    def _extract_usd(bucket: Any) -> float:
        if isinstance(bucket, dict):
            return float(bucket.get("peggedUSD") or 0.0)
        if isinstance(bucket, (int, float)):
            return float(bucket)
        return 0.0

    def _fetch_sync(self) -> StablecoinLiquiditySnapshot:
        try:
            resp = self._get(DEFILLAMA_STABLECOINS_URL, params={"includePrices": "false"}, timeout=8)
            data = resp.json() if hasattr(resp, "json") else resp
            assets = (data or {}).get("peggedAssets") or []

            usdt_now = 0.0
            usdc_now = 0.0
            tot_week = 0.0
            tot_month = 0.0

            for item in assets:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get("symbol") or "").upper()
                if sym not in {"USDT", "USDC"}:
                    continue
                cur = self._extract_usd(item.get("circulating"))
                wk = self._extract_usd(item.get("circulatingPrevWeek")) or cur
                mo = self._extract_usd(item.get("circulatingPrevMonth")) or cur
                if sym == "USDT":
                    usdt_now = cur
                else:
                    usdc_now = cur
                tot_week += wk
                tot_month += mo

            tot_now = usdt_now + usdc_now
            if tot_now <= 0.0:
                return StablecoinLiquiditySnapshot(timestamp_utc=utc_now())

            d7_b = (tot_now - tot_week) / 1e9
            d30_b = (tot_now - tot_month) / 1e9
            d7_pct = ((tot_now - tot_week) / tot_week * 100.0) if tot_week > 0 else 0.0

            if d7_b >= self._exp_b:
                regime: LiquidityRegime = "INFLOW_EXPANSION"
            elif d7_b <= self._drain_b:
                regime = "LIQUIDITY_DRAIN"
            else:
                regime = "NEUTRAL"

            return StablecoinLiquiditySnapshot(
                timestamp_utc=utc_now(),
                usdt_supply_b=usdt_now / 1e9,
                usdc_supply_b=usdc_now / 1e9,
                total_supply_b=tot_now / 1e9,
                delta_7d_b=d7_b,
                delta_30d_b=d30_b,
                delta_7d_pct=d7_pct,
                regime=regime,
            )
        except Exception as exc:
            logger.debug("StablecoinLiquidityClient fetch skipped: %s", exc)
            return self.latest or StablecoinLiquiditySnapshot(timestamp_utc=utc_now())

    async def fetch(self, *, force: bool = False) -> StablecoinLiquiditySnapshot:
        now_m = time.monotonic()
        if not force and self._cache is not None and (now_m - self._cache[0]) < self._ttl:
            return self._cache[1]
        snap = await asyncio.to_thread(self._fetch_sync)
        self._cache = (now_m, snap)
        return snap
