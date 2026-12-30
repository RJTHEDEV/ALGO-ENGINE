"""Bybit v5 unified trading adapter built on pybit (crypto spot & linear perpetuals)."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from typing import Any, Optional

from brokers.base import BarCallback, BaseBroker, PrivateExecutionCallback
from config.settings import Settings
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    OrderBookLevel,
    OrderBookSnapshot,
    OrderRequest,
    OrderResult,
    OrderStatus,
    OrderType,
    Position,
    PrivateExecutionEvent,
    Side,
    TradeTick,
    ensure_utc,
    utc_now,
)

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None  # type: ignore[assignment]
import json as _stdlib_json


def _fast_loads(raw: str | bytes | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if _orjson is not None:
        return _orjson.loads(raw)
    return _stdlib_json.loads(raw)

logger = logging.getLogger(__name__)

_TIMEFRAME_TO_BYBIT_INTERVAL: dict[str, str] = {
    "1m": "1",
    "5m": "5",
    "15m": "15",
    "30m": "30",
    "1h": "60",
    "4h": "240",
    "1d": "D",
}

_BYBIT_KLINE_PAGE_LIMIT = 1000
_BYBIT_CLOCK_OFFSET_MS: int = 0
_BYBIT_CLOCK_LAST_SYNC_MONO: float = 0.0
_PYBIT_TIMESTAMP_PATCHED: bool = False


def _install_pybit_clock_offset_hook() -> None:
    """Patch ``pybit._helpers.generate_timestamp`` once so REST & WS auth track Bybit server time."""
    global _PYBIT_TIMESTAMP_PATCHED
    if _PYBIT_TIMESTAMP_PATCHED:
        return
    try:
        import pybit._helpers as _pybit_helpers

        def _synced_generate_timestamp() -> int:
            return int(time.time() * 1000) + _BYBIT_CLOCK_OFFSET_MS

        _pybit_helpers.generate_timestamp = _synced_generate_timestamp
        _PYBIT_TIMESTAMP_PATCHED = True
    except Exception:
        pass


def _update_clock_offset_from_server_resp(resp: Any, t0_ms: int, t1_ms: int) -> int | None:
    """Update ``_BYBIT_CLOCK_OFFSET_MS`` from a Bybit ``/v5/market/time`` response."""
    global _BYBIT_CLOCK_OFFSET_MS, _BYBIT_CLOCK_LAST_SYNC_MONO
    if not isinstance(resp, dict):
        return None
    res = resp.get("result")
    if not isinstance(res, dict):
        return None
    srv_ms: int | None = None
    if res.get("timeNano"):
        try:
            srv_ms = int(res["timeNano"]) // 1_000_000
        except (TypeError, ValueError):
            srv_ms = None
    elif res.get("timeSecond"):
        try:
            srv_ms = int(res["timeSecond"]) * 1000
        except (TypeError, ValueError):
            srv_ms = None
    if srv_ms is None or srv_ms <= 0:
        return None
    _install_pybit_clock_offset_hook()
    rtt_ms = max(0, t1_ms - t0_ms)
    if _BYBIT_CLOCK_LAST_SYNC_MONO > 0.0 and rtt_ms > 1500:
        return _BYBIT_CLOCK_OFFSET_MS
    local_mid_ms = (t0_ms + t1_ms) // 2
    new_offset = int(srv_ms - local_mid_ms) - 250
    prev_offset = _BYBIT_CLOCK_OFFSET_MS
    _BYBIT_CLOCK_OFFSET_MS = new_offset
    _BYBIT_CLOCK_LAST_SYNC_MONO = time.monotonic()
    if abs(new_offset) >= 1500 and abs(new_offset - prev_offset) >= 1000:
        logger.info(
            "Synchronized Bybit clock offset: local PC clock drift %+d ms compensated automatically (rtt=%dms).",
            -new_offset,
            rtt_ms,
        )
    return new_offset


def sync_bybit_clock(http: Any, *, force: bool = False, ttl_seconds: float = 300.0) -> int:
    """Synchronize ``pybit`` signing timestamps against Bybit ``get_server_time`` (RTT-compensated)."""
    if not hasattr(http, "get_server_time"):
        return _BYBIT_CLOCK_OFFSET_MS
    if not force and _BYBIT_CLOCK_LAST_SYNC_MONO > 0.0 and (time.monotonic() - _BYBIT_CLOCK_LAST_SYNC_MONO) < ttl_seconds:
        return _BYBIT_CLOCK_OFFSET_MS
    try:
        t0 = int(time.time() * 1000)
        resp = http.get_server_time()
        t1 = int(time.time() * 1000)
        _update_clock_offset_from_server_resp(resp, t0, t1)
    except Exception:
        pass
    return _BYBIT_CLOCK_OFFSET_MS


@dataclass(frozen=True)
class BybitInstrumentFilter:
    """Exchange-enforced price and lot size filters from ``get_instruments_info``."""

    tick_size: Decimal
    qty_step: Decimal
    min_order_qty: Decimal

    def round_price(self, price: float) -> float:
        d_price = Decimal(str(price))
        rounded = (d_price / self.tick_size).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * self.tick_size
        return float(rounded)

    def round_qty(self, qty: float) -> float:
        if qty <= 0:
            return 0.0
        d_qty = Decimal(str(qty))
        rounded = (d_qty / self.qty_step).quantize(Decimal("1"), rounding=ROUND_DOWN) * self.qty_step
        return float(rounded)


class BybitAdapter(BaseBroker):
    """Concrete Bybit adapter for Spot (``spot``) and Linear Perpetuals (``linear``) via ``pybit``."""

    def __init__(
        self,
        settings: Settings,
        http_client: Any | None = None,
        ws_clients: dict[str, Any] | None = None,
        *,
        kline_page_limit: int = _BYBIT_KLINE_PAGE_LIMIT,
    ) -> None:
        if not settings.is_live and not settings.bybit_testnet:
            raise ValueError(
                "Refusing to initialize BybitAdapter with testnet=False "
                "without LIVE_TRADING=true and LIVE_TRADING_CONFIRMED=true."
            )
        self._settings = settings
        self._http = http_client
        self._ws_clients: dict[str, Any] = ws_clients or {}
        self._kline_page_limit = max(1, min(kline_page_limit, _BYBIT_KLINE_PAGE_LIMIT))
        self._connected = False
        self._filter_cache: dict[tuple[str, str], BybitInstrumentFilter] = {}
        self._preloaded_categories: set[str] = set()
        self._symbol_l2_shard: dict[tuple[str, str], str] = {}
        self._symbol_kline_shard: dict[tuple[str, str], str] = {}

    def _l2_pool_key(self, category: str, symbol: str) -> str:
        key = (category, symbol)
        if key not in self._symbol_l2_shard:
            idx = len(self._symbol_l2_shard) % 8
            self._symbol_l2_shard[key] = f"{category}:l2:{idx}"
        return self._symbol_l2_shard[key]

    def _kline_pool_key(self, category: str, symbol: str) -> str:
        key = (category, symbol)
        if key not in self._symbol_kline_shard:
            idx = len(self._symbol_kline_shard) % 2
            self._symbol_kline_shard[key] = f"{category}:kline:{idx}"
        return self._symbol_kline_shard[key]

    @property
    def name(self) -> str:
        return "bybit"

    @property
    def supported_asset_classes(self) -> frozenset[AssetClass]:
        return frozenset({AssetClass.CRYPTO_SPOT, AssetClass.CRYPTO_PERP})

    @staticmethod
    def _category_for(asset_class: AssetClass) -> str:
        if asset_class == AssetClass.CRYPTO_SPOT:
            return "spot"
        if asset_class == AssetClass.CRYPTO_PERP:
            return "linear"
        raise ValueError(f"Unsupported Bybit asset class: {asset_class.value}")

    def _ensure_http(self) -> Any:
        if self._http is None:
            from pybit.unified_trading import HTTP

            _install_pybit_clock_offset_hook()
            self._http = HTTP(
                testnet=self._settings.bybit_testnet,
                api_key=self._settings.bybit_api_key.get_secret_value() or None,
                api_secret=self._settings.bybit_api_secret.get_secret_value() or None,
                recv_window=30000,
            )
            sync_bybit_clock(self._http)
        return self._http

    def _ensure_ws(self, channel_type: str, *, pool_key: str | None = None) -> Any:
        key = pool_key or channel_type
        # Preserve test-injected mock clients stored directly under ``channel_type``
        if key not in self._ws_clients and channel_type in self._ws_clients and pool_key is not None:
            existing = self._ws_clients[channel_type]
            if not type(existing).__module__.startswith("pybit"):
                return existing
        if key not in self._ws_clients:
            from pybit.unified_trading import WebSocket

            self._ws_clients[key] = WebSocket(
                testnet=self._settings.bybit_testnet,
                channel_type=channel_type,
                ping_interval=25,
                ping_timeout=20,
                retries=30,
            )
        return self._ws_clients[key]

    async def get_instrument_filter(self, instrument: Instrument) -> BybitInstrumentFilter:
        """Fetch and cache Bybit ``tickSize``, ``qtyStep``, and ``minOrderQty`` filters."""
        self.validate_instrument(instrument)
        category = self._category_for(instrument.asset_class)
        key = (category, instrument.symbol)
        if key in self._filter_cache:
            return self._filter_cache[key]

        http = self._ensure_http()
        tick_size = Decimal(str(instrument.tick_size))
        qty_step = Decimal(str(instrument.qty_step))
        min_order_qty = Decimal(str(instrument.effective_min_qty))

        if hasattr(http, "get_instruments_info"):
            resp = await asyncio.to_thread(
                http.get_instruments_info,
                category=category,
                symbol=instrument.symbol,
            )
            items = resp.get("result", {}).get("list", [])
            if items:
                info = items[0]
                price_filter = info.get("priceFilter", {})
                lot_filter = info.get("lotSizeFilter", {})
                if price_filter.get("tickSize"):
                    tick_size = Decimal(str(price_filter["tickSize"]))
                raw_step = lot_filter.get("qtyStep") or lot_filter.get("basePrecision")
                if raw_step:
                    qty_step = Decimal(str(raw_step))
                if lot_filter.get("minOrderQty"):
                    min_order_qty = Decimal(str(lot_filter["minOrderQty"]))

        flt = BybitInstrumentFilter(
            tick_size=tick_size,
            qty_step=qty_step,
            min_order_qty=min_order_qty,
        )
        self._filter_cache[key] = flt
        return flt

    async def connect(self) -> None:
        http = self._ensure_http()
        logger.info("Connecting to Bybit (testnet=%s)", self._settings.bybit_testnet)
        t0 = int(time.time() * 1000)
        resp = await asyncio.to_thread(http.get_server_time)
        t1 = int(time.time() * 1000)
        _update_clock_offset_from_server_resp(resp, t0, t1)
        self._connected = True

    async def disconnect(self) -> None:
        for ws in self._ws_clients.values():
            if hasattr(ws, "exit"):
                ws.exit()
        self._ws_clients.clear()
        self._connected = False

    async def health_check(self) -> bool:
        if not self._connected:
            return False
        try:
            http = self._ensure_http()
            t0 = int(time.time() * 1000)
            resp = await asyncio.to_thread(http.get_server_time)
            t1 = int(time.time() * 1000)
            _update_clock_offset_from_server_resp(resp, t0, t1)
            return resp.get("retCode", -1) == 0
        except Exception:
            return False

    async def fetch_historical_bars(
        self,
        instrument: Instrument,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[Bar]:
        """Fetch historical klines with backwards pagination across large date ranges."""
        self.validate_instrument(instrument)
        interval = _TIMEFRAME_TO_BYBIT_INTERVAL.get(timeframe)
        if not interval:
            raise ValueError(f"Unsupported Bybit timeframe: {timeframe!r}")

        start_dt = ensure_utc(start_utc)
        end_dt = ensure_utc(end_utc)
        if end_dt < start_dt:
            return []

        start_ms = int(start_dt.timestamp() * 1000)
        cursor_end_ms = int(end_dt.timestamp() * 1000)
        category = self._category_for(instrument.asset_class)
        http = self._ensure_http()

        bars_by_ts: dict[datetime, Bar] = {}
        while cursor_end_ms >= start_ms:
            resp = None
            last_err: Exception | None = None
            for attempt in range(1, 4):
                try:
                    resp = await asyncio.to_thread(
                        http.get_kline,
                        category=category,
                        symbol=instrument.symbol,
                        interval=interval,
                        start=start_ms,
                        end=cursor_end_ms,
                        limit=self._kline_page_limit,
                    )
                    break
                except Exception as exc:
                    last_err = exc
                    if attempt < 3:
                        await asyncio.sleep(attempt)
            if resp is None:
                assert last_err is not None
                raise last_err
            rows_raw = resp.get("result", {}).get("list", [])
            if not rows_raw:
                break

            earliest_ms = cursor_end_ms
            for item in rows_raw:
                ts_ms = int(item[0])
                if ts_ms < earliest_ms:
                    earliest_ms = ts_ms
                ts = ensure_utc(ts_ms)
                if start_dt <= ts <= end_dt:
                    bars_by_ts[ts] = Bar(
                        timestamp=ts,
                        open=float(item[1]),
                        high=float(item[2]),
                        low=float(item[3]),
                        close=float(item[4]),
                        volume=float(item[5]),
                        instrument=instrument,
                        timeframe=timeframe,
                    )

            if len(rows_raw) < self._kline_page_limit or earliest_ms <= start_ms:
                break
            cursor_end_ms = earliest_ms - 1
            await asyncio.sleep(0.1)

        return sorted(bars_by_ts.values(), key=lambda b: b.timestamp)

    async def subscribe_bars(
        self,
        instrument: Instrument,
        timeframe: str,
        callback: BarCallback,
    ) -> None:
        self.validate_instrument(instrument)
        interval = _TIMEFRAME_TO_BYBIT_INTERVAL.get(timeframe)
        if not interval:
            raise ValueError(f"Unsupported Bybit timeframe: {timeframe!r}")

        channel_type = self._category_for(instrument.asset_class)
        # Isolate klines across 2 balanced zero-congestion WS shards
        ws = self._ensure_ws(channel_type, pool_key=self._kline_pool_key(channel_type, instrument.symbol))

        loop = asyncio.get_running_loop()
        last_confirmed_start_ms = -1

        def _handle_kline(message: dict[str, Any]) -> None:
            nonlocal last_confirmed_start_ms
            for item in message.get("data", []):
                if not item.get("confirm", False):
                    continue
                start_ms = int(item["start"])
                if start_ms <= last_confirmed_start_ms:
                    continue
                last_confirmed_start_ms = start_ms
                bar = Bar(
                    timestamp=ensure_utc(start_ms),
                    open=float(item["open"]),
                    high=float(item["high"]),
                    low=float(item["low"]),
                    close=float(item["close"]),
                    volume=float(item["volume"]),
                    instrument=instrument,
                    timeframe=timeframe,
                )
                result = callback(bar)
                if inspect.isawaitable(result):
                    asyncio.run_coroutine_threadsafe(result, loop)

        ws.kline_stream(
            interval=interval,
            symbol=instrument.symbol,
            callback=_handle_kline,
        )

    async def place_order(self, order: OrderRequest) -> OrderResult:
        """Enforce Bybit tickSize / qtyStep / minOrderQty filters before placing an order."""
        self.validate_instrument(order.instrument)
        flt = await self.get_instrument_filter(order.instrument)

        rounded_qty = flt.round_qty(order.quantity)
        if Decimal(str(rounded_qty)) < flt.min_order_qty:
            raise ValueError(
                f"Rounded quantity {rounded_qty} is below Bybit minOrderQty {flt.min_order_qty} "
                f"for {order.instrument.symbol}."
            )

        rounded_limit = (
            flt.round_price(order.limit_price) if order.limit_price is not None else None
        )
        rounded_stop = (
            flt.round_price(order.stop_price) if order.stop_price is not None else None
        )

        http = self._ensure_http()
        params: dict[str, Any] = {
            "category": self._category_for(order.instrument.asset_class),
            "symbol": order.instrument.symbol,
            "side": "Buy" if order.side == Side.BUY else "Sell",
            "orderType": "Market" if order.order_type == OrderType.MARKET else "Limit",
            "qty": f"{Decimal(str(rounded_qty)):f}".rstrip("0").rstrip(".") or "0",
            "orderLinkId": order.client_order_id[:36],
            "timeInForce": order.time_in_force.value,
        }
        if rounded_limit is not None:
            params["price"] = f"{Decimal(str(rounded_limit)):f}".rstrip("0").rstrip(".")
        if rounded_stop is not None:
            params["triggerPrice"] = f"{Decimal(str(rounded_stop)):f}".rstrip("0").rstrip(".")
        if order.reduce_only and order.instrument.asset_class == AssetClass.CRYPTO_PERP:
            params["reduceOnly"] = True
        elif not order.reduce_only and order.instrument.asset_class == AssetClass.CRYPTO_PERP:
            if order.stop_loss is not None:
                rounded_sl = flt.round_price(order.stop_loss)
                params["stopLoss"] = f"{Decimal(str(rounded_sl)):f}".rstrip("0").rstrip(".")
                params["tpslMode"] = "Full"
                params["slOrderType"] = "Market"
            if order.take_profit is not None:
                rounded_tp = flt.round_price(order.take_profit)
                params["takeProfit"] = f"{Decimal(str(rounded_tp)):f}".rstrip("0").rstrip(".")
                params["tpslMode"] = "Full"
                params["tpOrderType"] = "Market"

        try:
            resp = await asyncio.to_thread(http.place_order, **params)
        except Exception as exc:
            logger.warning("Bybit place_order rejected %s (%s): %s", order.instrument.symbol, order.side.value, exc)
            return OrderResult(
                client_order_id=order.client_order_id,
                broker_order_id="",
                instrument=order.instrument,
                side=order.side,
                order_type=order.order_type,
                quantity=rounded_qty,
                limit_price=rounded_limit,
                stop_price=rounded_stop,
                status=OrderStatus.REJECTED,
                timestamp=utc_now(),
                raw={"error": str(exc)},
            )
        result = resp.get("result", {})
        ret_code = int(resp.get("retCode", 0) or 0)
        status = OrderStatus.SUBMITTED if ret_code == 0 else OrderStatus.REJECTED
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=str(result.get("orderId", "")),
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=rounded_qty,
            limit_price=rounded_limit,
            stop_price=rounded_stop,
            status=status,
            timestamp=utc_now(),
            raw=resp,
        )

    async def get_best_bid_ask(self, instrument: Instrument) -> tuple[float, float]:
        """Fetch current best bid and best ask prices from Bybit v5 ticker endpoint."""
        snap = await self.get_market_snapshot(instrument)
        return snap["bid"], snap["ask"]

    async def get_market_snapshot(self, instrument: Instrument) -> dict[str, float]:
        """Fetch live bid, ask, spread_bps, last price, and 8h funding_rate in one call."""
        self.validate_instrument(instrument)
        http = self._ensure_http()
        resp = await asyncio.to_thread(
            http.get_tickers,
            category=self._category_for(instrument.asset_class),
            symbol=instrument.symbol,
        )
        items = resp.get("result", {}).get("list", [])
        if not items:
            raise ValueError(f"No ticker data returned by Bybit for {instrument.symbol}.")
        item = items[0]
        last = float(item.get("lastPrice") or 0.0)
        bid = float(item.get("bid1Price") or last or 0.0)
        ask = float(item.get("ask1Price") or last or 0.0)
        if bid <= 0 or ask <= 0:
            raise ValueError(f"Invalid bid/ask ({bid}, {ask}) returned for {instrument.symbol}.")
        mid = (bid + ask) / 2.0
        spread_bps = ((ask - bid) / mid) * 10_000.0 if mid > 0 else 0.0
        funding_rate = float(item.get("fundingRate") or 0.0)
        return {
            "bid": bid,
            "ask": ask,
            "last": last or mid,
            "spread_bps": spread_bps,
            "funding_rate": funding_rate,
        }

    async def modify_position_sl(self, instrument: Instrument, stop_loss: float) -> bool:
        """Update the server-side stop-loss on an open Bybit linear perpetual position."""
        self.validate_instrument(instrument)
        if instrument.asset_class != AssetClass.CRYPTO_PERP:
            return False
        flt = await self.get_instrument_filter(instrument)
        rounded_sl = flt.round_price(stop_loss)
        if rounded_sl <= 0:
            return False
        http = self._ensure_http()
        sl_str = f"{Decimal(str(rounded_sl)):f}".rstrip("0").rstrip(".")
        resp = await asyncio.to_thread(
            http.set_trading_stop,
            category="linear",
            symbol=instrument.symbol,
            stopLoss=sl_str,
            tpslMode="Full",
            slOrderType="Market",
            positionIdx=0,
        )
        return int(resp.get("retCode", -1) or 0) == 0

    async def amend_order(
        self,
        broker_order_id: str,
        instrument: Instrument,
        *,
        new_price: float | None = None,
        new_quantity: float | None = None,
    ) -> OrderResult:
        """Amend price and/or quantity of an open Bybit order in-place via v5 ``amend_order``."""
        self.validate_instrument(instrument)
        flt = await self.get_instrument_filter(instrument)
        http = self._ensure_http()
        params: dict[str, Any] = {
            "category": self._category_for(instrument.asset_class),
            "symbol": instrument.symbol,
            "orderId": broker_order_id,
        }
        rounded_price: float | None = None
        rounded_qty: float | None = None
        if new_price is not None:
            rounded_price = flt.round_price(new_price)
            params["price"] = f"{Decimal(str(rounded_price)):f}".rstrip("0").rstrip(".")
        if new_quantity is not None:
            rounded_qty = flt.round_qty(new_quantity)
            if rounded_qty < float(flt.min_order_qty):
                return OrderResult(
                    client_order_id=broker_order_id,
                    broker_order_id=broker_order_id,
                    instrument=instrument,
                    side=Side.BUY,
                    quantity=rounded_qty,
                    limit_price=rounded_price,
                    status=OrderStatus.REJECTED,
                    timestamp=utc_now(),
                    raw={"error": "BELOW_MIN_ORDER_QTY"},
                )
            params["qty"] = f"{Decimal(str(rounded_qty)):f}".rstrip("0").rstrip(".")

        try:
            resp = await asyncio.to_thread(http.amend_order, **params)
        except Exception as exc:
            if "110001" in str(exc) or "too late to" in str(exc).lower() or "order not exists" in str(exc).lower():
                return OrderResult(
                    client_order_id=broker_order_id,
                    broker_order_id=broker_order_id,
                    instrument=instrument,
                    side=Side.BUY,
                    quantity=rounded_qty or 0.0,
                    limit_price=rounded_price,
                    status=OrderStatus.REJECTED,
                    timestamp=utc_now(),
                    raw={"retCode": 110001, "retMsg": str(exc)},
                )
            raise
        ret_code = int(resp.get("retCode", 0) or 0)
        result = resp.get("result", {})
        return OrderResult(
            client_order_id=str(result.get("orderLinkId") or broker_order_id),
            broker_order_id=str(result.get("orderId") or broker_order_id),
            instrument=instrument,
            side=Side.BUY,
            order_type=OrderType.LIMIT,
            quantity=rounded_qty or 0.0,
            limit_price=rounded_price,
            status=OrderStatus.SUBMITTED if ret_code == 0 else OrderStatus.REJECTED,
            timestamp=utc_now(),
            raw=resp,
        )

    async def fetch_orderbook_snapshot(
        self,
        instrument: Instrument,
        *,
        depth: int = 50,
    ) -> OrderBookSnapshot:
        """Fetch an authoritative L2 order-book snapshot via REST for initial seed or gap resync."""
        self.validate_instrument(instrument)
        http = self._ensure_http()
        resp = await asyncio.to_thread(
            http.get_orderbook,
            category=self._category_for(instrument.asset_class),
            symbol=instrument.symbol,
            limit=max(1, min(depth, 200)),
        )
        res = resp.get("result", {})
        bids = tuple(
            OrderBookLevel(price=float(p), size=float(s))
            for p, s in res.get("b", [])
            if float(p) > 0 and float(s) > 0
        )
        asks = tuple(
            OrderBookLevel(price=float(p), size=float(s))
            for p, s in res.get("a", [])
            if float(p) > 0 and float(s) > 0
        )
        ts = ensure_utc(int(res.get("ts") or int(utc_now().timestamp() * 1000)))
        uid = int(res.get("u") or 1)
        return OrderBookSnapshot(
            symbol=instrument.symbol,
            timestamp_utc=ts,
            update_id=uid,
            bids=bids,
            asks=asks,
        )

    async def subscribe_orderbook(
        self,
        instrument: Instrument,
        callback: Any,
        *,
        depth: int = 50,
    ) -> None:
        """Subscribe to Bybit v5 L2 order-book WebSocket stream (``orderbook.50``)."""
        self.validate_instrument(instrument)
        category = self._category_for(instrument.asset_class)
        ws = self._ensure_ws(category, pool_key=self._l2_pool_key(category, instrument.symbol))
        loop = asyncio.get_running_loop()

        def _on_message(raw_msg: Any) -> None:
            msg = _fast_loads(raw_msg)
            data = msg.get("data") or {}
            if not isinstance(data, dict):
                return
            frame = {
                "type": msg.get("type", "delta"),
                "symbol": data.get("s", instrument.symbol),
                "bids": [(float(p), float(s)) for p, s in data.get("b", [])],
                "asks": [(float(p), float(s)) for p, s in data.get("a", [])],
                "update_id": int(data.get("u", 0) or 0),
                "seq": int(data["seq"]) if data.get("seq") is not None else None,
                "timestamp_utc": ensure_utc(int(msg.get("ts") or int(utc_now().timestamp() * 1000))),
            }
            res = callback(frame)
            if inspect.isawaitable(res):
                loop.call_soon_threadsafe(asyncio.create_task, res)

        ws.orderbook_stream(depth=depth, symbol=instrument.symbol, callback=_on_message)

    async def subscribe_trades(
        self,
        instrument: Instrument,
        callback: Any,
    ) -> None:
        """Subscribe to Bybit v5 public trade tape WebSocket stream (``publicTrade``)."""
        self.validate_instrument(instrument)
        category = self._category_for(instrument.asset_class)
        ws = self._ensure_ws(category, pool_key=self._l2_pool_key(category, instrument.symbol))
        loop = asyncio.get_running_loop()

        def _on_message(raw_msg: Any) -> None:
            msg = _fast_loads(raw_msg)
            for item in msg.get("data") or []:
                # Note: Bybit V5 publicTrade ``"L"`` is tickDirection ("PlusTick"/"MinusTick"), NOT liquidation;
                # genuine forced liquidations arrive on the dedicated ``allLiquidation`` stream.
                tick = TradeTick(
                    symbol=str(item.get("s", instrument.symbol)),
                    timestamp_utc=ensure_utc(int(item.get("T") or int(utc_now().timestamp() * 1000))),
                    price=float(item.get("p") or 0.0),
                    size=float(item.get("v") or 0.0),
                    side=Side.BUY if str(item.get("S", "")).lower() == "buy" else Side.SELL,
                    is_liquidation=False,
                )
                res = callback(tick)
                if inspect.isawaitable(res):
                    loop.call_soon_threadsafe(asyncio.create_task, res)

        ws.trade_stream(symbol=instrument.symbol, callback=_on_message)

    async def subscribe_liquidations(
        self,
        instrument: Instrument,
        callback: Any,
    ) -> None:
        """Subscribe to Bybit v5 real-time forced liquidation stream (``allLiquidation``)."""
        self.validate_instrument(instrument)
        if instrument.asset_class != AssetClass.CRYPTO_PERP:
            return
        category = self._category_for(instrument.asset_class)
        # Share the 2 balanced low-traffic kline shards so liquidations never add L2 congestion
        ws = self._ensure_ws(category, pool_key=self._kline_pool_key(category, instrument.symbol))
        if not hasattr(ws, "all_liquidation_stream"):
            return
        loop = asyncio.get_running_loop()

        def _on_message(raw_msg: Any) -> None:
            msg = _fast_loads(raw_msg)
            items = msg.get("data") or []
            if isinstance(items, dict):
                items = [items]
            for item in items:
                px = float(item.get("p") or item.get("price") or 0.0)
                sz = float(item.get("v") or item.get("size") or 0.0)
                if px <= 0 or sz <= 0:
                    continue
                side_raw = str(item.get("S") or item.get("side") or "").lower()
                tick = TradeTick(
                    symbol=str(item.get("s") or item.get("symbol") or instrument.symbol),
                    timestamp_utc=ensure_utc(int(item.get("T") or item.get("updatedTime") or int(utc_now().timestamp() * 1000))),
                    price=px,
                    size=sz,
                    side=Side.BUY if side_raw == "buy" else Side.SELL,
                    is_liquidation=True,
                )
                res = callback(tick)
                if inspect.isawaitable(res):
                    loop.call_soon_threadsafe(asyncio.create_task, res)

        ws.all_liquidation_stream(symbol=instrument.symbol, callback=_on_message)

    async def unsubscribe_symbol(
        self,
        instrument: Instrument,
        timeframes: tuple[str, ...] = ("1h", "4h"),
        *,
        depth: int = 50,
    ) -> None:
        """Best-effort WebSocket topic unsubscription when a cooled-off dynamic symbol rotates out."""
        try:
            self.validate_instrument(instrument)
        except Exception:
            return
        category = self._category_for(instrument.asset_class)
        sym = instrument.symbol

        kline_ws = self._ws_clients.get(self._kline_pool_key(category, sym)) or self._ws_clients.get(category)
        if kline_ws is not None and hasattr(kline_ws, "unsubscribe"):
            for tf in timeframes:
                interval = _TIMEFRAME_TO_BYBIT_INTERVAL.get(tf)
                if interval:
                    try:
                        kline_ws.unsubscribe(f"kline.{interval}.{sym}")
                    except Exception:
                        pass
            if instrument.asset_class == AssetClass.CRYPTO_PERP:
                try:
                    kline_ws.unsubscribe(f"allLiquidation.{sym}")
                except Exception:
                    pass

        l2_ws = self._ws_clients.get(self._l2_pool_key(category, sym)) or self._ws_clients.get(category)
        if l2_ws is not None and hasattr(l2_ws, "unsubscribe"):
            for topic in (f"orderbook.{depth}.{sym}", f"publicTrade.{sym}"):
                try:
                    l2_ws.unsubscribe(topic)
                except Exception:
                    pass

    def _ensure_private_ws(self) -> Any:
        if "private" not in self._ws_clients:
            from pybit.unified_trading import WebSocket

            self._ws_clients["private"] = WebSocket(
                testnet=self._settings.bybit_testnet,
                channel_type="private",
                api_key=self._settings.bybit_api_key.get_secret_value() or None,
                api_secret=self._settings.bybit_api_secret.get_secret_value() or None,
                private_auth_expire=30,
            )
        return self._ws_clients["private"]

    async def subscribe_private_executions(
        self,
        callback: PrivateExecutionCallback,
    ) -> None:
        """Subscribe to Bybit v5 authenticated execution & position WebSocket streams."""
        ws = self._ensure_private_ws()
        loop = asyncio.get_running_loop()

        def _dispatch(ev: PrivateExecutionEvent) -> None:
            res = callback(ev)
            if inspect.isawaitable(res):
                loop.call_soon_threadsafe(asyncio.create_task, res)

        def _on_exec(raw_msg: Any) -> None:
            msg = _fast_loads(raw_msg)
            for item in msg.get("data") or []:
                exec_type = str(item.get("execType", "")).lower()
                if exec_type == "funding":
                    continue
                ev = PrivateExecutionEvent(
                    broker=self.name,
                    event_type="execution",
                    symbol=str(item.get("symbol", "")),
                    timestamp_utc=ensure_utc(int(item.get("execTime") or int(utc_now().timestamp() * 1000))),
                    broker_order_id=str(item.get("orderId", "")),
                    client_order_id=str(item.get("orderLinkId", "")),
                    side=Side.BUY if str(item.get("side", "")).lower() == "buy" else Side.SELL,
                    filled_qty=float(item.get("execQty") or 0.0),
                    avg_fill_price=float(item.get("execPrice") or 0.0),
                    commission=float(item.get("execFee") or 0.0),
                    status=OrderStatus.FILLED if float(item.get("leavesQty") or 0.0) == 0.0 else OrderStatus.PARTIALLY_FILLED,
                    raw=item,
                )
                _dispatch(ev)

        def _on_pos(raw_msg: Any) -> None:
            msg = _fast_loads(raw_msg)
            for item in msg.get("data") or []:
                size = float(item.get("size") or 0.0)
                side_str = str(item.get("side", "")).lower()
                signed_qty = size if side_str == "buy" else (-size if side_str == "sell" else 0.0)
                sl_raw = float(item.get("stopLoss") or 0.0)
                liq_raw = float(item.get("liqPrice") or 0.0)
                ev = PrivateExecutionEvent(
                    broker=self.name,
                    event_type="position",
                    symbol=str(item.get("symbol", "")),
                    timestamp_utc=ensure_utc(int(item.get("updatedTime") or int(utc_now().timestamp() * 1000))),
                    position_qty=signed_qty,
                    position_entry_price=float(item.get("entryPrice") or item.get("avgPrice") or 0.0),
                    stop_loss=sl_raw if sl_raw > 0 else None,
                    liq_price=liq_raw if liq_raw > 0 else None,
                    raw=item,
                )
                _dispatch(ev)

        if hasattr(ws, "execution_stream"):
            ws.execution_stream(callback=_on_exec)
        if hasattr(ws, "position_stream"):
            ws.position_stream(callback=_on_pos)

    async def get_order_status(self, broker_order_id: str, instrument: Instrument) -> OrderResult:
        """Query current execution status and filled quantity for a Bybit order."""
        self.validate_instrument(instrument)
        http = self._ensure_http()
        category = self._category_for(instrument.asset_class)
        resp = await asyncio.to_thread(
            http.get_open_orders,
            category=category,
            symbol=instrument.symbol,
            orderId=broker_order_id,
        )
        items = resp.get("result", {}).get("list", [])
        if not items and hasattr(http, "get_order_history"):
            hist = await asyncio.to_thread(
                http.get_order_history,
                category=category,
                symbol=instrument.symbol,
                orderId=broker_order_id,
            )
            items = hist.get("result", {}).get("list", [])
        if not items:
            return OrderResult(
                client_order_id=broker_order_id,
                broker_order_id=broker_order_id,
                instrument=instrument,
                side=Side.BUY,
                status=OrderStatus.SUBMITTED,
                timestamp=utc_now(),
            )
        item = items[0]
        raw_status = str(item.get("orderStatus", "")).lower()
        status_map = {
            "new": OrderStatus.SUBMITTED,
            "partiallyfilled": OrderStatus.PARTIALLY_FILLED,
            "filled": OrderStatus.FILLED,
            "cancelled": OrderStatus.CANCELLED,
            "rejected": OrderStatus.REJECTED,
        }
        return OrderResult(
            client_order_id=str(item.get("orderLinkId") or broker_order_id),
            broker_order_id=str(item.get("orderId") or broker_order_id),
            instrument=instrument,
            side=Side.BUY if str(item.get("side", "")).lower() == "buy" else Side.SELL,
            order_type=OrderType.LIMIT if str(item.get("orderType", "")).lower() == "limit" else OrderType.MARKET,
            quantity=float(item.get("qty") or 0.0),
            limit_price=float(item["price"]) if item.get("price") and float(item["price"]) > 0 else None,
            status=status_map.get(raw_status, OrderStatus.SUBMITTED),
            filled_qty=float(item.get("cumExecQty") or 0.0),
            avg_fill_price=float(item.get("avgPrice") or 0.0),
            commission=float(item.get("cumExecFee") or 0.0),
            timestamp=utc_now(),
            raw=item,
        )

    async def cancel_order(self, broker_order_id: str, instrument: Instrument) -> bool:
        """Cancel a single open order on Bybit."""
        self.validate_instrument(instrument)
        http = self._ensure_http()
        try:
            resp = await asyncio.to_thread(
                http.cancel_order,
                category=self._category_for(instrument.asset_class),
                symbol=instrument.symbol,
                orderId=broker_order_id,
            )
            return resp.get("retCode", -1) == 0
        except Exception as exc:
            # Bybit ErrCode 110001: order already filled or cancelled milliseconds before cancel arrived
            if "110001" in str(exc) or "too late to cancel" in str(exc).lower() or "order not exists" in str(exc).lower():
                return False
            raise

    async def cancel_all_orders(
        self,
        instrument: Optional[Instrument] = None,
        *,
        include_stop_orders: bool = False,
    ) -> int:
        http = self._ensure_http()
        if instrument is not None:
            self.validate_instrument(instrument)
            cat = self._category_for(instrument.asset_class)
            kwargs_single: dict[str, Any] = {"category": cat, "symbol": instrument.symbol}
            if cat == "linear" and not include_stop_orders:
                kwargs_single["orderFilter"] = "Order"
            resp = await asyncio.to_thread(http.cancel_all_orders, **kwargs_single)
            return len(resp.get("result", {}).get("list", []))

        cancelled = 0
        for category in ("linear", "spot"):
            kwargs: dict[str, Any] = {"category": category}
            if category == "linear":
                kwargs["settleCoin"] = "USDT"
                if not include_stop_orders:
                    # Preserve server-side protective stop-loss / take-profit orders across restarts!
                    kwargs["orderFilter"] = "Order"
            resp = await asyncio.to_thread(http.cancel_all_orders, **kwargs)
            cancelled += len(resp.get("result", {}).get("list", []))
        return cancelled

    async def _preload_category_filters(self, category: str = "linear") -> None:
        """Bulk-cache Bybit instrument filters in one request so get_positions() always has accurate qty_step/tick_size."""
        if category in self._preloaded_categories:
            return
        self._preloaded_categories.add(category)
        http = self._ensure_http()
        if not hasattr(http, "get_instruments_info"):
            return
        try:
            resp = await asyncio.to_thread(http.get_instruments_info, category=category, limit=1000)
        except TypeError:
            try:
                resp = await asyncio.to_thread(http.get_instruments_info, category=category)
            except Exception:
                return
        except Exception:
            return
        for info in resp.get("result", {}).get("list", []) or []:
            sym = str(info.get("symbol") or "").strip()
            if not sym or (category, sym) in self._filter_cache:
                continue
            price_filter = info.get("priceFilter", {}) or {}
            lot_filter = info.get("lotSizeFilter", {}) or {}
            raw_tick = price_filter.get("tickSize")
            raw_step = lot_filter.get("qtyStep") or lot_filter.get("basePrecision")
            raw_min = lot_filter.get("minOrderQty")
            if not raw_tick or not raw_step:
                continue
            try:
                t_dec = Decimal(str(raw_tick))
                s_dec = Decimal(str(raw_step))
                m_dec = Decimal(str(raw_min)) if raw_min else s_dec
                if t_dec > 0 and s_dec > 0 and m_dec > 0:
                    self._filter_cache[(category, sym)] = BybitInstrumentFilter(
                        tick_size=t_dec,
                        qty_step=s_dec,
                        min_order_qty=m_dec,
                    )
            except Exception:
                continue

    async def get_positions(self) -> list[Position]:
        http = self._ensure_http()
        await self._preload_category_filters("linear")
        resp = await asyncio.to_thread(http.get_positions, category="linear", settleCoin="USDT")
        positions: list[Position] = []
        for item in resp.get("result", {}).get("list", []):
            raw_size_str = str(item.get("size", "0") or "0").strip()
            size = float(raw_size_str or 0.0)
            if size == 0.0:
                continue
            sym = str(item["symbol"])
            signed_qty = size if item.get("side", "").lower() == "buy" else -size
            flt = self._filter_cache.get(("linear", sym))
            if flt is not None:
                tick_sz = float(flt.tick_size)
                qty_st = float(flt.qty_step)
                min_q: float | None = float(flt.min_order_qty)
            else:
                # Safe decimal precision fallback so fractional positions (e.g. 0.28 VVVUSDT) never floor to 0.0
                d_size = abs(Decimal(raw_size_str)).normalize()
                size_exp = int(-d_size.as_tuple().exponent) if d_size.as_tuple().exponent < 0 else 0
                qty_st = float(Decimal(10) ** (-size_exp)) if size_exp > 0 else 1.0
                min_q = qty_st
                raw_px_str = str(item.get("avgPrice") or item.get("markPrice") or "0.01").strip()
                try:
                    d_px = abs(Decimal(raw_px_str)).normalize()
                    px_exp = int(-d_px.as_tuple().exponent) if d_px.as_tuple().exponent < 0 else 2
                    tick_sz = float(Decimal(10) ** (-max(2, min(px_exp, 8))))
                except Exception:
                    tick_sz = 0.01
            inst = Instrument(
                symbol=sym,
                exchange="BYBIT",
                currency="USDT",
                asset_class=AssetClass.CRYPTO_PERP,
                tick_size=tick_sz,
                qty_step=qty_st,
                min_qty=min_q,
            )
            sl_raw = float(item.get("stopLoss") or 0.0)
            liq_raw = float(item.get("liqPrice") or 0.0)
            positions.append(
                Position(
                    instrument=inst,
                    quantity=signed_qty,
                    avg_entry_price=float(item.get("avgPrice", 0.0) or 0.0),
                    market_price=float(item.get("markPrice", 0.0) or 0.0),
                    unrealized_pnl=float(item.get("unrealisedPnl", 0.0) or 0.0),
                    stop_loss=sl_raw if sl_raw > 0 else None,
                    liq_price=liq_raw if liq_raw > 0 else None,
                    updated_at=utc_now(),
                )
            )
        return positions

    async def get_account_balance(self) -> dict[str, Any]:
        http = self._ensure_http()
        resp = await asyncio.to_thread(http.get_wallet_balance, accountType="UNIFIED")
        accounts = resp.get("result", {}).get("list", [])
        acct = accounts[0] if accounts else {}
        return {
            "broker": self.name,
            "account_id": "BYBIT_TESTNET" if self._settings.bybit_testnet else "BYBIT_LIVE",
            "currency": "USDT",
            "equity": float(acct.get("totalEquity", 0.0) or 0.0),
            "cash": float(acct.get("totalWalletBalance", 0.0) or 0.0),
            "buying_power": float(acct.get("totalAvailableBalance", 0.0) or 0.0),
            "unrealized_pnl": float(acct.get("totalPerpUPL", 0.0) or 0.0),
            "timestamp": utc_now(),
        }
