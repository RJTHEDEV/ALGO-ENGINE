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
from datetime import datetime, timedelta
from statistics import median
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


class SyntheticFairValueEngine:
    """Fuses real-time BBOs across multiple venues (Binance + Coinbase + Bybit) into a single FairPrice.

    Applies venue liquidity weights, drops stale quotes older than ``max_quote_age_seconds``,
    and filters single-venue outlier spikes (> ``outlier_bps`` from cross-venue median).
    """

    DEFAULT_WEIGHTS: dict[str, float] = {
        "binance": 0.50,
        "coinbase": 0.30,
        "bybit": 0.20,
    }

    def __init__(
        self,
        *,
        venue_weights: dict[str, float] | None = None,
        max_quote_age_seconds: float = 5.0,
        outlier_bps: float = 150.0,
    ) -> None:
        self._weights = {k.lower(): float(v) for k, v in (venue_weights or self.DEFAULT_WEIGHTS).items()}
        self._max_age = timedelta(seconds=max(0.5, max_quote_age_seconds))
        self._outlier_bps = max(10.0, outlier_bps)
        self._quotes: dict[str, dict[str, ExternalBBO]] = {}

    def update(self, bbo: ExternalBBO) -> None:
        sym = bbo.symbol.upper()
        self._quotes.setdefault(sym, {})[bbo.venue.lower()] = bbo

    def compute(
        self,
        symbol: str,
        *,
        local_mid: float | None = None,
        now: datetime | None = None,
    ) -> tuple[float, float, int]:
        """Return ``(synthetic_fair_price, dislocation_bps_vs_local, active_venue_count)``."""
        sym = symbol.upper()
        ts_now = ensure_utc(now) if now is not None else utc_now()
        venue_map = self._quotes.get(sym, {})

        fresh: list[tuple[str, float, float]] = []
        for venue, q in venue_map.items():
            if q.mid <= 0.0:
                continue
            if (ts_now - q.timestamp_utc) > self._max_age:
                continue
            fresh.append((venue, q.mid, self._weights.get(venue, 0.20)))

        if local_mid is not None and local_mid > 0.0 and "bybit" not in {v for v, _, _ in fresh}:
            fresh.append(("bybit", float(local_mid), self._weights.get("bybit", 0.20)))

        if not fresh:
            return (float(local_mid) if local_mid and local_mid > 0 else 0.0), 0.0, 0

        # Outlier rejection when 3+ venues are live
        if len(fresh) >= 3:
            med = median(m for _, m, _ in fresh)
            filtered = [item for item in fresh if abs(item[1] - med) / max(med, 1e-12) * 10_000.0 <= self._outlier_bps]
            if filtered:
                fresh = filtered

        w_sum = sum(w for _, _, w in fresh)
        fair_px = sum(m * w for _, m, w in fresh) / max(w_sum, 1e-12)
        disloc_bps = (
            ((fair_px - local_mid) / local_mid) * 10_000.0
            if (local_mid is not None and local_mid > 0.0 and fair_px > 0.0)
            else 0.0
        )
        return fair_px, disloc_bps, len(fresh)


class CrossVenueLeadLagWatcher:
    """Async multi-venue (Binance + Coinbase) watcher computing Synthetic Fair Value & lead-lag dislocations."""

    def __init__(
        self,
        symbols: list[str],
        *,
        local_mid_provider: Callable[[str], float | None],
        on_dislocation: Callable[[str, float], Any] | None = None,
        venue: str = "binance",
        ws_base_url: str = "wss://stream.binance.com:9443/stream",
        enable_coinbase: bool = True,
        coinbase_ws_url: str = "wss://ws-feed.exchange.coinbase.com",
    ) -> None:
        self._symbols = [s.upper() for s in symbols]
        self._spot_to_perp: dict[str, tuple[str, float]] = {}
        for s in self._symbols:
            if s.startswith("10000") and s.endswith("USDT") and len(s) > 9:
                self._spot_to_perp[s[5:]] = (s, 10_000.0)
            elif s.startswith("1000") and s.endswith("USDT") and len(s) > 8:
                self._spot_to_perp[s[4:]] = (s, 1_000.0)
            else:
                self._spot_to_perp[s] = (s, 1.0)
        self._local_mid_provider = local_mid_provider
        self._on_dislocation = on_dislocation
        self._venue = venue
        self._ws_base_url = ws_base_url
        self._enable_coinbase = enable_coinbase
        self._coinbase_ws_url = coinbase_ws_url
        self._fv_engine = SyntheticFairValueEngine()
        self._latest_bbo: dict[str, ExternalBBO] = {}
        self._fair_prices: dict[str, float] = {}
        self._dislocations_bps: dict[str, float] = {}
        self._running = False
        self._task: asyncio.Task[Any] | None = None
        self._cb_task: asyncio.Task[Any] | None = None

    def get_dislocation_bps(self, symbol: str) -> float:
        return self._dislocations_bps.get(symbol.upper(), 0.0)

    def get_fair_price(self, symbol: str) -> float | None:
        val = self._fair_prices.get(symbol.upper())
        return val if (val is not None and val > 0.0) else None

    def get_external_bbo(self, symbol: str) -> ExternalBBO | None:
        return self._latest_bbo.get(symbol.upper())

    def on_external_bbo(
        self,
        symbol: str,
        bid: float,
        ask: float,
        timestamp_utc: datetime | None = None,
        *,
        venue: str | None = None,
    ) -> float:
        """Process an external BBO update, fuse Synthetic Fair Value, and return lead-lag dislocation in bps."""
        sym = symbol.upper()
        ts = ensure_utc(timestamp_utc) if timestamp_utc is not None else utc_now()
        vname = (venue or self._venue).lower()
        bbo = ExternalBBO(venue=vname, symbol=sym, bid=float(bid), ask=float(ask), timestamp_utc=ts)
        self._latest_bbo[sym] = bbo
        self._fv_engine.update(bbo)

        local_mid = self._local_mid_provider(sym)
        if local_mid is None or local_mid <= 0.0 or bbo.mid <= 0.0:
            self._dislocations_bps[sym] = 0.0
            return 0.0

        # When only one external venue is active, preserve exact external-vs-local dislocation;
        # when 2+ external venues are live, use Synthetic Fair Value dislocation.
        ext_venues = len(self._fv_engine._quotes.get(sym, {}))
        if ext_venues >= 2:
            fair_px, dislocation_bps, _ = self._fv_engine.compute(sym, local_mid=local_mid, now=ts)
            self._fair_prices[sym] = fair_px
        else:
            raw_disloc_bps = ((bbo.mid - local_mid) / local_mid) * 10_000.0
            # Reject cross-exchange ticker collisions (e.g. different tokens sharing a ticker >150 bps apart)
            if abs(raw_disloc_bps) > self._fv_engine._outlier_bps:
                self._dislocations_bps[sym] = 0.0
                if self._on_dislocation is not None:
                    self._on_dislocation(sym, 0.0)
                return 0.0
            self._fair_prices[sym] = bbo.mid
            dislocation_bps = raw_disloc_bps

        self._dislocations_bps[sym] = dislocation_bps
        if self._on_dislocation is not None:
            self._on_dislocation(sym, dislocation_bps)
        return dislocation_bps

    def _build_stream_url(self) -> str:
        streams = "/".join(f"{spot_s.lower()}@bookTicker" for spot_s in self._spot_to_perp)
        return f"{self._ws_base_url}?streams={streams}"

    async def start(self) -> None:
        if self._running or not self._symbols:
            return
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="lead_lag_watcher")
        if self._enable_coinbase:
            self._cb_task = asyncio.create_task(self._run_coinbase_loop(), name="lead_lag_coinbase")

    async def stop(self) -> None:
        self._running = False
        for t in (self._task, self._cb_task):
            if t is not None:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        self._task = None
        self._cb_task = None

    async def _run_coinbase_loop(self) -> None:
        """Secondary Coinbase Spot ticker stream feeding USD pairs into SyntheticFairValueEngine."""
        try:
            import websockets
        except ImportError:  # pragma: no cover
            return

        product_to_sym: dict[str, tuple[str, float]] = {
            f"{spot_s[:-4]}-USD": perp_mult
            for spot_s, perp_mult in self._spot_to_perp.items()
            if spot_s.endswith("USDT") and len(spot_s) > 4
        }
        if not product_to_sym:
            return

        sub_msg = json.dumps(
            {
                "type": "subscribe",
                "product_ids": list(product_to_sym.keys()),
                "channels": ["ticker"],
            }
        )
        backoff = 2.0
        while self._running:
            try:
                async with websockets.connect(self._coinbase_ws_url, ping_interval=20, ping_timeout=10) as ws:
                    await ws.send(sub_msg)
                    backoff = 2.0
                    logger.info("Coinbase FairValue feed connected (%d products)", len(product_to_sym))
                    async for raw_msg in ws:
                        if not self._running:
                            break
                        payload = _decode_json(raw_msg)
                        if payload.get("type") != "ticker":
                            continue
                        pid = str(payload.get("product_id", ""))
                        mapped = product_to_sym.get(pid)
                        if not mapped:
                            continue
                        sym, mult = mapped
                        bid = float(payload.get("best_bid") or 0.0) * mult
                        ask = float(payload.get("best_ask") or 0.0) * mult
                        if bid > 0 and ask > 0:
                            self.on_external_bbo(sym, bid, ask, utc_now(), venue="coinbase")
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("Coinbase FairValue WS disconnected (%s); retrying in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2.0)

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
                        raw_sym = str(data.get("s", "")).upper()
                        mapped_b = self._spot_to_perp.get(raw_sym, (raw_sym, 1.0))
                        sym, mult = mapped_b
                        bid = float(data.get("b") or 0.0) * mult
                        ask = float(data.get("a") or 0.0) * mult
                        if sym and bid > 0 and ask > 0:
                            self.on_external_bbo(sym, bid, ask, utc_now())
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("Lead-lag WS disconnected (%s); retrying in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2.0)
