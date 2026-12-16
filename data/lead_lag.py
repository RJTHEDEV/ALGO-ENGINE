"""Cross-exchange lead-lag price-discovery watcher (Binance public BBO -> local MicrostructureState).

Monitors a liquid external reference venue (e.g., Binance Spot/Futures ``bookTicker`` stream)
and computes real-time lead-lag dislocation in basis points relative to the local Bybit mid-price:

    dislocation_bps = (external_mid - local_mid) / local_mid * 10_000

- Positive dislocation: external venue jumped ABOVE local Bybit -> local asks are vulnerable.
- Negative dislocation: external venue dropped BELOW local Bybit -> local bids are vulnerable.

Feeds directly into ``LiveStreamManager.set_lead_lag_dislocation`` so ``MakerOrderExecutor``
can pull vulnerable resting quotes milliseconds before local takers sweep them.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from core.models import ensure_utc, utc_now

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def _decode_json(raw: str | bytes) -> dict[str, Any]:
    if _orjson is not None:
        return _orjson.loads(raw)
    return json.loads(raw)


@dataclass(frozen=True, slots=True)
class ExternalBBO:
    """Best bid/offer snapshot from an external price-discovery venue."""

    venue: str
    symbol: str
    bid: float
    ask: float
    timestamp_utc: datetime

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return 0.5 * (self.bid + self.ask)
        return self.bid or self.ask


class CrossVenueLeadLagWatcher:
    """Async Binance public ``bookTicker`` watcher computing cross-venue lead-lag dislocations."""

    def __init__(
        self,
        symbols: list[str],
        *,
        local_mid_provider: Callable[[str], float | None],
        on_dislocation: Callable[[str, float], Any] | None = None,
        venue: str = "binance",
        ws_base_url: str = "wss://stream.binance.com:9443/stream",
    ) -> None:
        self._symbols = [s.upper() for s in symbols]
        self._local_mid_provider = local_mid_provider
        self._on_dislocation = on_dislocation
        self._venue = venue
        self._ws_base_url = ws_base_url
        self._latest_bbo: dict[str, ExternalBBO] = {}
        self._dislocations_bps: dict[str, float] = {}
        self._running = False
        self._task: asyncio.Task[Any] | None = None

    def get_dislocation_bps(self, symbol: str) -> float:
        return self._dislocations_bps.get(symbol.upper(), 0.0)

    def get_external_bbo(self, symbol: str) -> ExternalBBO | None:
        return self._latest_bbo.get(symbol.upper())

    def on_external_bbo(
        self,
        symbol: str,
        bid: float,
        ask: float,
        timestamp_utc: datetime | None = None,
    ) -> float:
        """Process an external BBO update and return the computed lead-lag dislocation in bps."""
        sym = symbol.upper()
        ts = ensure_utc(timestamp_utc) if timestamp_utc is not None else utc_now()
        bbo = ExternalBBO(venue=self._venue, symbol=sym, bid=float(bid), ask=float(ask), timestamp_utc=ts)
        self._latest_bbo[sym] = bbo

        local_mid = self._local_mid_provider(sym)
        if local_mid is None or local_mid <= 0.0 or bbo.mid <= 0.0:
            self._dislocations_bps[sym] = 0.0
            return 0.0

        dislocation_bps = ((bbo.mid - local_mid) / local_mid) * 10_000.0
        self._dislocations_bps[sym] = dislocation_bps
        if self._on_dislocation is not None:
            self._on_dislocation(sym, dislocation_bps)
        return dislocation_bps

    def _build_stream_url(self) -> str:
        streams = "/".join(f"{s.lower()}@bookTicker" for s in self._symbols)
        return f"{self._ws_base_url}?streams={streams}"

    async def start(self) -> None:
        if self._running or not self._symbols:
            return
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="lead_lag_watcher")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run_loop(self) -> None:
        try:
            import websockets
        except ImportError:  # pragma: no cover
            logger.warning("websockets package not installed; CrossVenueLeadLagWatcher disabled.")
            return

        url = self._build_stream_url()
        backoff = 1.0
        while self._running:
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=10) as ws:
                    backoff = 1.0
                    logger.info("CrossVenueLeadLagWatcher connected (%s, %d symbols)", self._venue, len(self._symbols))
                    async for raw_msg in ws:
                        if not self._running:
                            break
                        payload = _decode_json(raw_msg)
                        data = payload.get("data", payload)
                        sym = str(data.get("s", "")).upper()
                        bid = float(data.get("b") or 0.0)
                        ask = float(data.get("a") or 0.0)
                        if sym and bid > 0 and ask > 0:
                            self.on_external_bbo(sym, bid, ask, utc_now())
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("Lead-lag WS disconnected (%s); retrying in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2.0)
