"""Interactive Brokers adapter built on ib_async (equities, futures, and crypto)."""

from __future__ import annotations

import asyncio
import inspect
import logging
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Optional

from brokers.base import BarCallback, BaseBroker, PrivateExecutionCallback
from config.settings import IBKR_LIVE_PORTS, Settings
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    OrderRequest,
    OrderResult,
    OrderStatus,
    OrderType,
    Position,
    PrivateExecutionEvent,
    Side,
    ensure_utc,
    utc_now,
)

logger = logging.getLogger(__name__)

_TIMEFRAME_TO_IBKR_BAR_SIZE: dict[str, str] = {
    "1m": "1 min",
    "5m": "5 mins",
    "15m": "15 mins",
    "30m": "30 mins",
    "1h": "1 hour",
    "4h": "4 hours",
    "1d": "1 day",
}


class IBKRAdapter(BaseBroker):
    """Concrete Interactive Brokers adapter via ``ib_async``.

    Features:
    - Enforces paper-trading port guard unless ``settings.is_live`` is explicitly confirmed.
    - Maps ``Instrument`` to ``Stock``, ``Future`` (including specific contract months
      such as ``MES`` / ``MNQ``), or ``Crypto`` and calls ``qualifyContractsAsync`` before
      requesting market data or submitting orders.
    - Rounds order prices to the qualified contract's ``minTick``.
    - Automatic reconnect handling with exponential backoff.
    """

    def __init__(
        self,
        settings: Settings,
        ib_client: Any | None = None,
        *,
        max_reconnect_attempts: int = 5,
        base_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
    ) -> None:
        if not settings.is_live and settings.ibkr_port in IBKR_LIVE_PORTS:
            raise ValueError(
                f"Refusing to initialize IBKRAdapter on live port {settings.ibkr_port} "
                "without LIVE_TRADING=true and LIVE_TRADING_CONFIRMED=true."
            )
        self._settings = settings
        self._ib = ib_client
        self._max_reconnect_attempts = max_reconnect_attempts
        self._base_backoff_seconds = base_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds

        self._subscriptions: dict[tuple[str, AssetClass, str], Any] = {}
        self._qualified_contracts: dict[tuple[str, AssetClass, str, str | None], Any] = {}
        self._min_tick_cache: dict[tuple[str, AssetClass, str, str | None], float] = {}
        self._reconnect_lock = asyncio.Lock()
        self._disconnect_hook_attached = False
        self._manually_disconnected = False

    @property
    def name(self) -> str:
        return "ibkr"

    @property
    def supported_asset_classes(self) -> frozenset[AssetClass]:
        return frozenset({AssetClass.EQUITY, AssetClass.FUTURE, AssetClass.CRYPTO_SPOT})

    def _ensure_client(self) -> Any:
        if self._ib is None:
            from ib_async import IB

            self._ib = IB()
        if not self._disconnect_hook_attached and hasattr(self._ib, "disconnectedEvent"):
            try:
                self._ib.disconnectedEvent += self._on_disconnected
                self._disconnect_hook_attached = True
            except Exception:
                pass
        return self._ib

    def _on_disconnected(self) -> None:
        if self._manually_disconnected:
            return
        logger.warning("IBKR connection dropped; scheduling reconnect with exponential backoff.")
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.reconnect())
        except RuntimeError:
            pass

    def _contract_cache_key(self, instrument: Instrument) -> tuple[str, AssetClass, str, str | None]:
        return (instrument.symbol, instrument.asset_class, instrument.exchange, instrument.expiry)

    def _build_raw_contract(self, instrument: Instrument) -> Any:
        self.validate_instrument(instrument)
        from ib_async import Crypto, Future, Stock

        if instrument.asset_class == AssetClass.EQUITY:
            return Stock(
                instrument.symbol,
                instrument.exchange or "SMART",
                instrument.currency or "USD",
            )
        if instrument.asset_class == AssetClass.FUTURE:
            return Future(
                symbol=instrument.symbol,
                lastTradeDateOrContractMonth=instrument.expiry or "",
                exchange=instrument.exchange or "CME",
                currency=instrument.currency or "USD",
            )
        if instrument.asset_class == AssetClass.CRYPTO_SPOT:
            return Crypto(
                symbol=instrument.symbol,
                exchange=instrument.exchange or "PAXOS",
                currency=instrument.currency or "USD",
            )
        raise ValueError(f"Unsupported IBKR asset class: {instrument.asset_class.value}")

    async def _qualify_contract(self, instrument: Instrument) -> Any:
        """Build and qualify an IBKR contract via ``qualifyContractsAsync`` (cached)."""
        self.validate_instrument(instrument)
        key = self._contract_cache_key(instrument)
        if key in self._qualified_contracts:
            return self._qualified_contracts[key]

        ib = self._ensure_client()
        raw_contract = self._build_raw_contract(instrument)
        qualified_list = await ib.qualifyContractsAsync(raw_contract)
        if not qualified_list or qualified_list[0] is None:
            raise ValueError(f"IBKR failed to qualify contract for {instrument.symbol} ({instrument.asset_class.value}).")

        qualified = qualified_list[0]
        self._qualified_contracts[key] = qualified
        return qualified

    async def _get_min_tick(self, instrument: Instrument, qualified_contract: Any) -> float:
        """Resolve contract ``minTick`` via ``reqContractDetailsAsync`` (fallback to ``instrument.tick_size``)."""
        key = self._contract_cache_key(instrument)
        if key in self._min_tick_cache:
            return self._min_tick_cache[key]

        min_tick = instrument.tick_size
        ib = self._ensure_client()
        if hasattr(ib, "reqContractDetailsAsync"):
            try:
                details = await ib.reqContractDetailsAsync(qualified_contract)
                if details and getattr(details[0], "minTick", None):
                    fetched_tick = float(details[0].minTick)
                    if fetched_tick > 0:
                        min_tick = fetched_tick
            except Exception as exc:
                logger.debug("Could not fetch IBKR minTick for %s (%s); using %s", instrument.symbol, exc, min_tick)

        self._min_tick_cache[key] = min_tick
        return min_tick

    @staticmethod
    def _round_to_tick(price: float, min_tick: float) -> float:
        d_price = Decimal(str(price))
        d_tick = Decimal(str(min_tick))
        rounded = (d_price / d_tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * d_tick
        return float(rounded)

    async def connect(self) -> None:
        """Connect asynchronously to IBKR with exponential backoff retries."""
        self._manually_disconnected = False
        ib = self._ensure_client()
        if ib.isConnected():
            return

        last_exc: Exception | None = None
        for attempt in range(1, self._max_reconnect_attempts + 1):
            try:
                logger.info(
                    "Connecting to IBKR at %s:%s (client_id=%s, live=%s, attempt=%d/%d)",
                    self._settings.ibkr_host,
                    self._settings.ibkr_port,
                    self._settings.ibkr_client_id,
                    self._settings.is_live,
                    attempt,
                    self._max_reconnect_attempts,
                )
                await ib.connectAsync(
                    host=self._settings.ibkr_host,
                    port=self._settings.ibkr_port,
                    clientId=self._settings.ibkr_client_id,
                    readonly=False,
                )
                return
            except Exception as exc:
                last_exc = exc
                if attempt >= self._max_reconnect_attempts:
                    break
                delay = min(
                    self._base_backoff_seconds * (2 ** (attempt - 1)),
                    self._max_backoff_seconds,
                )
                logger.warning(
                    "IBKR connect attempt %d failed (%s); retrying in %.2fs",
                    attempt,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)

        assert last_exc is not None
        raise ConnectionError(
            f"Failed to connect to IBKR at {self._settings.ibkr_host}:{self._settings.ibkr_port} "
            f"after {self._max_reconnect_attempts} attempts"
        ) from last_exc

    async def reconnect(self) -> None:
        """Reconnect safely using a lock so concurrent disconnect events don't race."""
        async with self._reconnect_lock:
            if self._manually_disconnected:
                return
            if self._ib is not None and self._ib.isConnected():
                return
            await self.connect()

    async def disconnect(self) -> None:
        self._manually_disconnected = True
        if self._ib is not None and self._ib.isConnected():
            self._ib.disconnect()
        self._subscriptions.clear()

    async def health_check(self) -> bool:
        return bool(self._ib is not None and self._ib.isConnected())

    async def fetch_historical_bars(
        self,
        instrument: Instrument,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[Bar]:
        self.validate_instrument(instrument)
        bar_size = _TIMEFRAME_TO_IBKR_BAR_SIZE.get(timeframe)
        if not bar_size:
            raise ValueError(f"Unsupported IBKR timeframe: {timeframe!r}")

        start_dt = ensure_utc(start_utc)
        end_dt = ensure_utc(end_utc)
        delta_seconds = max(60, int((end_dt - start_dt).total_seconds()))
        delta_days = max(1, (delta_seconds // 86400) + 1)
        duration_str = f"{delta_days} D" if delta_days <= 365 else f"{max(1, delta_days // 365)} Y"

        ib = self._ensure_client()
        if not ib.isConnected():
            await self.reconnect()

        contract = await self._qualify_contract(instrument)
        what_to_show = "AGGTRADES" if instrument.asset_class == AssetClass.CRYPTO_SPOT else "TRADES"
        raw_bars = await ib.reqHistoricalDataAsync(
            contract,
            endDateTime=end_dt.strftime("%Y%m%d-%H:%M:%S"),
            durationStr=duration_str,
            barSizeSetting=bar_size,
            whatToShow=what_to_show,
            useRTH=False,
            formatDate=2,  # UTC timestamps from IBKR
        )
        bars: list[Bar] = []
        for raw in raw_bars or []:
            ts = ensure_utc(raw.date, assume_utc_if_naive=True)
            if start_dt <= ts <= end_dt:
                bars.append(
                    Bar(
                        timestamp=ts,
                        open=float(raw.open),
                        high=float(raw.high),
                        low=float(raw.low),
                        close=float(raw.close),
                        volume=float(raw.volume),
                        instrument=instrument,
                        timeframe=timeframe,
                    )
                )
        bars.sort(key=lambda b: b.timestamp)
        return bars

    async def subscribe_bars(
        self,
        instrument: Instrument,
        timeframe: str,
        callback: BarCallback,
    ) -> None:
        self.validate_instrument(instrument)
        bar_size = _TIMEFRAME_TO_IBKR_BAR_SIZE.get(timeframe)
        if not bar_size:
            raise ValueError(f"Unsupported IBKR timeframe: {timeframe!r}")

        ib = self._ensure_client()
        if not ib.isConnected():
            await self.reconnect()

        contract = await self._qualify_contract(instrument)
        what_to_show = "AGGTRADES" if instrument.asset_class == AssetClass.CRYPTO_SPOT else "TRADES"
        live_bars = await ib.reqHistoricalDataAsync(
            contract,
            endDateTime="",
            durationStr="1 D",
            barSizeSetting=bar_size,
            whatToShow=what_to_show,
            useRTH=False,
            formatDate=2,
            keepUpToDate=True,
        )

        def _on_update(bar_list: Any, has_new_bar: bool) -> None:
            if not has_new_bar or not bar_list:
                return
            latest = bar_list[-1]
            bar = Bar(
                timestamp=ensure_utc(latest.date, assume_utc_if_naive=True),
                open=float(latest.open),
                high=float(latest.high),
                low=float(latest.low),
                close=float(latest.close),
                volume=float(latest.volume),
                instrument=instrument,
                timeframe=timeframe,
            )
            res = callback(bar)
            if inspect.isawaitable(res):
                asyncio.create_task(res)

        live_bars.updateEvent += _on_update
        self._subscriptions[(instrument.symbol, instrument.asset_class, timeframe)] = live_bars

    async def place_order(self, order: OrderRequest) -> OrderResult:
        self.validate_instrument(order.instrument)
        ib = self._ensure_client()
        if not ib.isConnected():
            await self.reconnect()

        contract = await self._qualify_contract(order.instrument)
        min_tick = await self._get_min_tick(order.instrument, contract)

        limit_price = (
            self._round_to_tick(order.limit_price, min_tick)
            if order.limit_price is not None
            else None
        )
        stop_price = (
            self._round_to_tick(order.stop_price, min_tick)
            if order.stop_price is not None
            else None
        )
        qty = order.instrument.round_qty(order.quantity)
        if qty <= 0:
            raise ValueError(
                f"Order quantity {order.quantity} rounds to 0 for {order.instrument.symbol} "
                f"(qty_step={order.instrument.qty_step})."
            )

        from ib_async import LimitOrder, MarketOrder, StopLimitOrder, StopOrder

        action = "BUY" if order.side == Side.BUY else "SELL"
        if order.order_type == OrderType.MARKET:
            ib_order = MarketOrder(action, qty)
        elif order.order_type == OrderType.LIMIT:
            ib_order = LimitOrder(action, qty, limit_price)
        elif order.order_type == OrderType.STOP:
            ib_order = StopOrder(action, qty, stop_price)
        else:
            ib_order = StopLimitOrder(action, qty, limit_price, stop_price)

        ib_order.orderRef = order.client_order_id
        ib_order.tif = order.time_in_force.value
        if self._settings.ibkr_account_id:
            ib_order.account = self._settings.ibkr_account_id

        trade = ib.placeOrder(contract, ib_order)
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=str(trade.order.orderId),
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=qty,
            limit_price=limit_price,
            stop_price=stop_price,
            status=self._map_ib_status(trade.orderStatus.status),
            filled_qty=float(trade.orderStatus.filled),
            avg_fill_price=float(trade.orderStatus.avgFillPrice),
            timestamp=utc_now(),
        )

    async def cancel_all_orders(self, instrument: Optional[Instrument] = None) -> int:
        ib = self._ensure_client()
        cancelled = 0
        for trade in list(ib.openTrades()):
            if instrument is not None and trade.contract.symbol != instrument.symbol:
                continue
            ib.cancelOrder(trade.order)
            cancelled += 1
        return cancelled

    async def get_positions(self) -> list[Position]:
        ib = self._ensure_client()
        positions: list[Position] = []
        for pos in ib.positions():
            if self._settings.ibkr_account_id and pos.account != self._settings.ibkr_account_id:
                continue
            sec_type = getattr(pos.contract, "secType", "STK")
            if sec_type == "FUT":
                asset_class = AssetClass.FUTURE
            elif sec_type == "CRYPTO":
                asset_class = AssetClass.CRYPTO_SPOT
            else:
                asset_class = AssetClass.EQUITY
            multiplier = float(getattr(pos.contract, "multiplier", 1.0) or 1.0)
            inst = Instrument(
                symbol=pos.contract.symbol,
                exchange=getattr(pos.contract, "exchange", "") or ("CME" if sec_type == "FUT" else "SMART"),
                currency=getattr(pos.contract, "currency", "USD") or "USD",
                asset_class=asset_class,
                contract_multiplier=multiplier,
                expiry=getattr(pos.contract, "lastTradeDateOrContractMonth", None) or None,
            )
            positions.append(
                Position(
                    instrument=inst,
                    quantity=float(pos.position),
                    avg_entry_price=float(pos.avgCost) / multiplier if multiplier else float(pos.avgCost),
                    unrealized_pnl=0.0,
                    updated_at=utc_now(),
                )
            )
        return positions

    async def get_account_balance(self) -> dict[str, Any]:
        ib = self._ensure_client()
        summary_rows = await ib.accountSummaryAsync(self._settings.ibkr_account_id or "")
        if not summary_rows and hasattr(ib, "accountValues"):
            summary_rows = ib.accountValues()
        values: dict[str, float] = {}
        account_id = self._settings.ibkr_account_id
        for row in summary_rows:
            if not account_id:
                account_id = row.account
            if row.tag in {"NetLiquidation", "TotalCashValue", "BuyingPower", "UnrealizedPnL", "RealizedPnL"}:
                try:
                    values[row.tag] = float(row.value)
                except (TypeError, ValueError):
                    continue
        return {
            "broker": self.name,
            "account_id": account_id or "PAPER",
            "currency": "USD",
            "equity": values.get("NetLiquidation", 0.0),
            "cash": values.get("TotalCashValue", 0.0),
            "buying_power": values.get("BuyingPower", 0.0),
            "unrealized_pnl": values.get("UnrealizedPnL", 0.0),
            "realized_pnl": values.get("RealizedPnL", 0.0),
            "timestamp": utc_now(),
        }

    async def amend_order(
        self,
        broker_order_id: str,
        instrument: Instrument,
        *,
        new_price: float | None = None,
        new_quantity: float | None = None,
    ) -> OrderResult:
        """Amend an open IBKR working order in-place with minTick rounding."""
        self.validate_instrument(instrument)
        ib = self._ensure_client()
        target_trade = None
        for trade in ib.openTrades():
            if str(trade.order.orderId) == str(broker_order_id):
                target_trade = trade
                break
        if target_trade is None:
            return OrderResult(
                client_order_id=broker_order_id,
                broker_order_id=broker_order_id,
                instrument=instrument,
                side=Side.BUY,
                status=OrderStatus.REJECTED,
                timestamp=utc_now(),
                raw={"error": "ORDER_NOT_FOUND"},
            )
        if new_price is not None:
            target_trade.order.lmtPrice = instrument.round_price(new_price)
        if new_quantity is not None:
            target_trade.order.totalQuantity = instrument.round_qty(new_quantity)
        ib.placeOrder(target_trade.contract, target_trade.order)
        return OrderResult(
            client_order_id=str(getattr(target_trade.order, "orderRef", "") or broker_order_id),
            broker_order_id=str(target_trade.order.orderId),
            instrument=instrument,
            side=Side.BUY if str(target_trade.order.action).upper() == "BUY" else Side.SELL,
            order_type=OrderType.LIMIT,
            quantity=float(target_trade.order.totalQuantity),
            limit_price=float(getattr(target_trade.order, "lmtPrice", 0.0) or 0.0) or None,
            status=self._map_ib_status(target_trade.orderStatus.status),
            timestamp=utc_now(),
        )

    async def subscribe_private_executions(
        self,
        callback: PrivateExecutionCallback,
    ) -> None:
        """Subscribe to IBKR real-time execution fill events."""
        ib = self._ensure_client()
        loop = asyncio.get_running_loop()

        def _on_exec_details(trade: Any, fill: Any) -> None:
            execution = getattr(fill, "execution", None)
            ev = PrivateExecutionEvent(
                broker=self.name,
                event_type="execution",
                symbol=str(getattr(trade.contract, "symbol", "")),
                timestamp_utc=utc_now(),
                broker_order_id=str(getattr(trade.order, "orderId", "")),
                client_order_id=str(getattr(trade.order, "orderRef", "")),
                side=Side.BUY if str(getattr(trade.order, "action", "")).upper() == "BUY" else Side.SELL,
                filled_qty=float(getattr(execution, "shares", 0.0) or 0.0),
                avg_fill_price=float(getattr(execution, "price", 0.0) or 0.0),
                status=self._map_ib_status(getattr(trade.orderStatus, "status", "Filled")),
            )
            res = callback(ev)
            if inspect.isawaitable(res):
                loop.call_soon_threadsafe(asyncio.create_task, res)

        if hasattr(ib, "execDetailsEvent"):
            ib.execDetailsEvent += _on_exec_details

    @staticmethod
    def _map_ib_status(status: str) -> OrderStatus:
        mapping = {
            "PendingSubmit": OrderStatus.PENDING,
            "PreSubmitted": OrderStatus.SUBMITTED,
            "Submitted": OrderStatus.SUBMITTED,
            "Filled": OrderStatus.FILLED,
            "Cancelled": OrderStatus.CANCELLED,
            "ApiCancelled": OrderStatus.CANCELLED,
            "Inactive": OrderStatus.REJECTED,
        }
        return mapping.get(status, OrderStatus.SUBMITTED)
