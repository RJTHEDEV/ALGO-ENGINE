"""Live/paper execution runner with multi-broker orchestration, reconciliation, graceful shutdown, and webhook alerts."""

from __future__ import annotations

import asyncio
import logging
import signal
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml
from pydantic import BaseModel

from brokers.base import BaseBroker
from config.settings import Settings
from core.models import AssetClass, Bar, Instrument, OrderResult, OrderStatus, Position, bars_to_dataframe, utc_now
from data.store import TIMEFRAME_TO_TIMEDELTA
from data.streams import LiveStreamManager
from execution.state_db import StateDB
from execution.telemetry import TelemetryAnalyzer
from risk.manager import RiskManager
from strategy.base import BaseStrategy

logger = logging.getLogger(__name__)


class WatchlistEntry(BaseModel):
    """Single instrument subscription entry loaded from ``config/watchlist.yaml``."""

    broker: str
    instrument: Instrument
    timeframe: str = "1h"


def load_watchlist(path: Path | str) -> list[WatchlistEntry]:
    """Parse ``config/watchlist.yaml`` into typed ``WatchlistEntry`` objects."""
    raw_text = Path(path).read_text(encoding="utf-8")
    payload = yaml.safe_load(raw_text) or {}
    entries: list[WatchlistEntry] = []
    for item in payload.get("instruments", []):
        inst = Instrument(
            symbol=str(item["symbol"]),
            exchange=str(item.get("exchange", "")),
            currency=str(item.get("currency", "USD")),
            asset_class=AssetClass(str(item["asset_class"]).upper()),
            tick_size=float(item.get("tick_size", 0.01)),
            qty_step=float(item.get("qty_step", 1.0)),
            contract_multiplier=float(item.get("contract_multiplier", 1.0)),
            expiry=str(item["expiry"]) if item.get("expiry") else None,
            min_qty=float(item["min_qty"]) if item.get("min_qty") is not None else None,
        )
        entries.append(
            WatchlistEntry(
                broker=str(item["broker"]).lower(),
                instrument=inst,
                timeframe=str(item.get("timeframe", "1h")),
            )
        )
    return entries


class WebhookAlerter:
    """Optional async Discord/Telegram webhook alerter for fills, disconnects, and kill-switch events."""

    def __init__(
        self,
        settings: Settings,
        post_fn: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        self._discord_url = settings.discord_webhook_url.get_secret_value().strip()
        self._telegram_url = settings.telegram_webhook_url.get_secret_value().strip()
        self._telegram_token = settings.telegram_bot_token.get_secret_value().strip()
        self._telegram_chat_id = settings.telegram_chat_id.strip()
        self._post_fn = post_fn or self._default_post

    @staticmethod
    def _default_post(url: str, payload: dict[str, Any]) -> Any:
        return requests.post(url, json=payload, timeout=5)

    @property
    def enabled(self) -> bool:
        return bool(
            self._discord_url
            or self._telegram_url
            or (self._telegram_token and self._telegram_chat_id)
        )

    async def send(self, event_type: str, message: str) -> None:
        """Send an alert without ever raising into the trading event loop."""
        formatted = f"[{event_type}] {message}"
        tasks: list[Any] = []

        if self._discord_url:
            tasks.append(asyncio.to_thread(self._post_fn, self._discord_url, {"content": formatted}))

        if self._telegram_url:
            payload = {"text": formatted}
            if self._telegram_chat_id:
                payload["chat_id"] = self._telegram_chat_id
            tasks.append(asyncio.to_thread(self._post_fn, self._telegram_url, payload))
        elif self._telegram_token and self._telegram_chat_id:
            url = f"https://api.telegram.org/bot{self._telegram_token}/sendMessage"
            tasks.append(
                asyncio.to_thread(
                    self._post_fn,
                    url,
                    {"chat_id": self._telegram_chat_id, "text": formatted},
                )
            )

        if not tasks:
            return
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for res in results:
            if isinstance(res, Exception):
                logger.warning("Webhook alert delivery failed (%s): %s", event_type, res)


class LiveRunner:
    """Orchestrates concurrent IBKR & Bybit streams, strategy -> RiskManager -> broker routing,
    60-second broker reconciliation, SQLite state logging, webhook alerts, and graceful shutdown.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        strategy: BaseStrategy,
        risk_manager: RiskManager,
        brokers: dict[str, BaseBroker] | None = None,
        broker: BaseBroker | None = None,
        watchlist: list[WatchlistEntry] | None = None,
        instruments: dict[str, Instrument] | None = None,
        state_db: StateDB | None = None,
        trade_logger: Any | None = None,
        alerter: WebhookAlerter | None = None,
        maker_executor: Any | None = None,
    ) -> None:
        if brokers:
            self._brokers: dict[str, BaseBroker] = {k.lower(): v for k, v in brokers.items()}
        elif broker is not None:
            self._brokers = {broker.name.lower(): broker}
        else:
            raise ValueError("LiveRunner requires either `brokers` or `broker`.")

        self._settings = settings
        self._strategy = strategy
        self._risk = risk_manager
        self._db: Any = state_db or trade_logger or StateDB(settings.execution_sqlite_path)
        self._alerter = alerter or WebhookAlerter(settings)
        self._maker_executor = maker_executor

        self._entries: list[WatchlistEntry] = []
        if watchlist is not None:
            self._entries = list(watchlist)
        elif instruments is not None:
            default_broker = next(iter(self._brokers.keys()))
            default_tf = strategy.timeframes[0]
            self._entries = [
                WatchlistEntry(broker=default_broker, instrument=inst, timeframe=default_tf)
                for inst in instruments.values()
            ]

        self._symbol_to_entry: dict[str, WatchlistEntry] = {
            e.instrument.symbol: e for e in self._entries
        }
        self._streams: dict[str, LiveStreamManager] = {
            name: LiveStreamManager(brk) for name, brk in self._brokers.items()
        }
        self._positions: dict[str, Position] = {}
        self._broker_equities: dict[str, float] = {}
        self._last_health: dict[str, bool] = {}
        self._running = False
        self._tasks: list[asyncio.Task[Any]] = []
        self._stop_event = asyncio.Event()
        self._order_lock = asyncio.Lock()

    @property
    def positions(self) -> dict[str, Position]:
        return dict(self._positions)

    def _broker_for_symbol(self, symbol: str) -> BaseBroker:
        entry = self._symbol_to_entry[symbol]
        if entry.broker not in self._brokers:
            raise KeyError(f"Broker {entry.broker!r} for symbol {symbol} is not configured.")
        return self._brokers[entry.broker]

    async def start(self) -> None:
        """Initialize StateDB, connect all brokers concurrently, reconcile, and subscribe streams."""
        await self._db.initialize()
        await asyncio.gather(*(brk.connect() for brk in self._brokers.values()))
        for name in self._brokers:
            self._last_health[name] = True

        await self.reconcile_once()
        await self.emit_heartbeat(status="STARTED")

        # Pre-seed rolling bar windows so the strategy is ready on the very first closed candle
        warmup_bars = max(self._strategy.lookback_bars + 10, 50)
        end_utc = utc_now()
        for entry in self._entries:
            stream_mgr = self._streams[entry.broker]
            brk = self._brokers[entry.broker]
            tf_delta = TIMEFRAME_TO_TIMEDELTA.get(entry.timeframe)
            if tf_delta is not None:
                # Pad lookback window (3x for equities/futures weekends, 1.5x for 24/7 crypto)
                pad = 1.5 if entry.instrument.asset_class in {AssetClass.CRYPTO_SPOT, AssetClass.CRYPTO_PERP} else 4.0
                start_utc = end_utc - tf_delta * int(warmup_bars * pad)
                try:
                    hist_bars = await brk.fetch_historical_bars(
                        entry.instrument,
                        entry.timeframe,
                        start_utc,
                        end_utc,
                    )
                    if hist_bars:
                        stream_mgr.seed_bars(
                            entry.instrument,
                            entry.timeframe,
                            bars_to_dataframe(hist_bars),
                        )
                        logger.info(
                            "Seeded %d warmup %s bars for %s (%s)",
                            len(hist_bars),
                            entry.timeframe,
                            entry.instrument.symbol,
                            entry.broker,
                        )
                except Exception as exc:
                    logger.warning(
                        "Warmup seed failed for %s (%s): %s",
                        entry.instrument.symbol,
                        entry.broker,
                        exc,
                    )
            await stream_mgr.subscribe(entry.instrument, entry.timeframe, self.handle_bar)

        self._running = True
        self._stop_event.clear()
        self._tasks = [
            asyncio.create_task(self._reconciliation_loop(), name="reconciliation_loop"),
            asyncio.create_task(self._heartbeat_loop(), name="heartbeat_loop"),
            asyncio.create_task(self._watchdog_loop(), name="watchdog_loop"),
            asyncio.create_task(self._daily_digest_loop(), name="daily_digest_loop"),
        ]

    async def stop(self) -> None:
        """Graceful shutdown: stop loops, cancel open working orders, log final state, disconnect."""
        if not self._running and not self._tasks:
            # Still ensure working orders are cancelled and brokers disconnected if connected
            pass
        self._running = False
        self._stop_event.set()

        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        # Cancel all open working orders on every broker before disconnecting
        for name, brk in self._brokers.items():
            try:
                if await brk.health_check():
                    cancelled = await brk.cancel_all_orders(None)
                    logger.info("Graceful shutdown: cancelled %d open orders on %s", cancelled, name)
            except Exception:
                logger.exception("Error cancelling open orders on %s during shutdown", name)

        await self.emit_heartbeat(status="STOPPED", message="Graceful shutdown complete")

        for name, brk in self._brokers.items():
            try:
                await brk.disconnect()
            except Exception:
                logger.exception("Error disconnecting broker %s", name)

    async def run_forever(self) -> None:
        """Start the runner and block cleanly until SIGINT or SIGTERM triggers graceful shutdown."""
        loop = asyncio.get_running_loop()

        def _trigger_shutdown(*_args: Any) -> None:
            logger.info("Shutdown signal received; initiating graceful stop...")
            loop.call_soon_threadsafe(self._stop_event.set)

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _trigger_shutdown)
            except (NotImplementedError, RuntimeError):
                # Windows ProactorEventLoop does not support add_signal_handler
                signal.signal(sig, _trigger_shutdown)

        await self.start()
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()

    async def _log_order(
        self,
        *,
        broker_name: str,
        order: Any,
        result: OrderResult | None = None,
        status: OrderStatus | None = None,
        risk_reason: str = "",
    ) -> None:
        if hasattr(self._db, "log_order_update"):
            await self._db.log_order_update(
                broker=broker_name,
                order=order,
                result=result,
                status=status,
                risk_reason=risk_reason,
            )
        elif hasattr(self._db, "log_order"):
            await self._db.log_order(
                broker=broker_name,
                order=order,
                result=result,
                status=status,
                risk_reason=risk_reason,
            )

    async def handle_bar(self, bar: Bar, entry_df: pd.DataFrame) -> OrderResult | None:
        """Closed-candle pipeline: bar window -> Strategy -> RiskManager -> Broker -> StateDB."""
        symbol = bar.instrument.symbol
        entry = self._symbol_to_entry.get(symbol)
        if entry is None:
            logger.warning("Received bar for unregistered symbol %s; ignoring.", symbol)
            return None

        broker = self._brokers[entry.broker]
        stream_mgr = self._streams[entry.broker]
        bars_by_tf: dict[str, pd.DataFrame] = {bar.timeframe: entry_df}
        for tf in self._strategy.timeframes:
            if tf != bar.timeframe:
                tf_df = stream_mgr.get_dataframe(entry.instrument, tf)
                if not tf_df.empty:
                    bars_by_tf[tf] = tf_df

        current_pos = self._positions.get(symbol)
        signal_obj = self._strategy.on_bars(
            instrument=entry.instrument,
            bars_by_tf=bars_by_tf,
            current_position=current_pos,
        )
        if signal_obj is None:
            return None

        if hasattr(self._db, "log_signal"):
            await self._db.log_signal(signal_obj)

        balance = await broker.get_account_balance()
        broker_equity = float(balance.get("equity", 0.0))
        self._broker_equities[entry.broker] = broker_equity
        total_equity = sum(self._broker_equities.values())

        # Evaluate daily drawdown kill switch against total portfolio equity across all brokers
        was_killed = self._risk.kill_switch_active
        is_killed = self._risk.update_equity(total_equity, now=bar.timestamp)
        if is_killed and not was_killed:
            logger.critical("KILL SWITCH TRIGGERED: %s", self._risk.kill_switch_reason)
            for b_name, brk in self._brokers.items():
                await self._risk.enforce_kill_switch(brk, now=bar.timestamp)
            await self._alerter.send("KILL_SWITCH", self._risk.kill_switch_reason)

        # Serialize RiskManager gating + optimistic position reservation across concurrent
        # top-of-the-hour bar closes so max_open_positions and leverage caps are never exceeded.
        async with self._order_lock:
            current_pos = self._positions.get(symbol)
            order = self._risk.build_order_from_signal(
                signal_obj,
                equity=broker_equity,
                mark_price=bar.close,
                current_position=current_pos,
            )
            if order is None:
                return None

            decision = self._risk.evaluate(
                order,
                equity=total_equity,
                open_positions=list(self._positions.values()),
                mark_price=bar.close,
                now=bar.timestamp,
            )
            if hasattr(self._db, "log_risk_decision"):
                await self._db.log_risk_decision(
                    order=order,
                    decision=decision,
                    equity=total_equity,
                    timestamp=bar.timestamp,
                )

            if not decision.approved or decision.order is None:
                logger.warning("Order rejected by RiskManager: %s", decision.reason)
                await self._log_order(
                    broker_name=broker.name,
                    order=order,
                    status=OrderStatus.REJECTED,
                    risk_reason=decision.reason,
                )
                return None

            # Optimistically reserve/clear slot immediately before releasing lock
            prev_pos = self._positions.get(symbol)
            if decision.order.reduce_only:
                self._positions.pop(symbol, None)
            else:
                signed_qty = (
                    decision.order.quantity
                    if decision.order.side.value == "BUY"
                    else -decision.order.quantity
                )
                self._positions[symbol] = Position(
                    instrument=entry.instrument,
                    quantity=signed_qty,
                    avg_entry_price=bar.close,
                    market_price=bar.close,
                    updated_at=bar.timestamp,
                )

        if self._maker_executor is not None:
            result = await self._maker_executor.execute(broker, decision.order)
        else:
            result = await broker.place_order(decision.order)

        # Roll back optimistic reservation if order was rejected/cancelled with zero fill
        if result.filled_qty <= 0 and result.status in {OrderStatus.REJECTED, OrderStatus.CANCELLED}:
            async with self._order_lock:
                if prev_pos is not None:
                    self._positions[symbol] = prev_pos
                else:
                    self._positions.pop(symbol, None)
        elif result.filled_qty > 0 and not decision.order.reduce_only:
            async with self._order_lock:
                signed_fill = (
                    result.filled_qty if result.side.value == "BUY" else -result.filled_qty
                )
                self._positions[symbol] = Position(
                    instrument=entry.instrument,
                    quantity=signed_fill,
                    avg_entry_price=result.avg_fill_price or bar.close,
                    market_price=result.avg_fill_price or bar.close,
                    updated_at=result.timestamp,
                )
        await self._log_order(
            broker_name=broker.name,
            order=decision.order,
            result=result,
            risk_reason=decision.reason,
        )

        if result.filled_qty > 0:
            if hasattr(self._db, "log_fill"):
                await self._db.log_fill(broker=broker.name, result=result)
            tag = "EXIT" if decision.order.reduce_only else "ENTRY"
            notional = result.instrument.notional_value(result.filled_qty, result.avg_fill_price)
            sl_str = f" | SL={decision.order.stop_loss}" if decision.order.stop_loss else ""
            await self._alerter.send(
                "FILL",
                (
                    f"[{tag}] {broker.name.upper()} {result.side.value} {result.filled_qty} "
                    f"{result.instrument.symbol} @ {result.avg_fill_price} "
                    f"(notional=${notional:,.2f}{sl_str})"
                ),
            )
        return result

    async def reconcile_once(self) -> list[dict[str, Any]]:
        """Reconcile actual broker positions against internal state across all brokers."""
        all_discrepancies: list[dict[str, Any]] = []
        new_positions: dict[str, Position] = {}

        for name, brk in self._brokers.items():
            broker_positions = await brk.get_positions()
            broker_map = {p.instrument.symbol: p for p in broker_positions if not p.is_flat}
            local_symbols = {
                sym for sym, e in self._symbol_to_entry.items() if e.broker == name
            } | set(broker_map.keys())

            broker_discrepancies: list[dict[str, Any]] = []
            for symbol in sorted(local_symbols):
                b_qty = broker_map[symbol].quantity if symbol in broker_map else 0.0
                l_pos = self._positions.get(symbol)
                l_qty = l_pos.quantity if (l_pos is not None and not l_pos.is_flat) else 0.0
                if abs(b_qty - l_qty) > 1e-8:
                    broker_discrepancies.append(
                        {"broker": name, "symbol": symbol, "local_qty": l_qty, "broker_qty": b_qty}
                    )

            new_positions.update(broker_map)
            await self._db.log_reconciliation(broker=brk.name, discrepancies=broker_discrepancies)
            if broker_discrepancies:
                logger.warning("Reconciliation discrepancies on %s: %s", name, broker_discrepancies)
                all_discrepancies.extend(broker_discrepancies)

        self._positions = new_positions
        return all_discrepancies

    async def emit_heartbeat(self, status: str = "OK", message: str = "") -> None:
        """Record periodic health heartbeats for each broker and alert on disconnects."""
        for name, brk in self._brokers.items():
            healthy = await brk.health_check()
            prev_healthy = self._last_health.get(name, True)
            self._last_health[name] = healthy

            equity = 0.0
            if healthy:
                balance = await brk.get_account_balance()
                equity = float(balance.get("equity", 0.0))
                self._broker_equities[name] = equity
            elif prev_healthy and status == "OK":
                await self._alerter.send("DISCONNECT", f"Broker '{name}' health check failed.")

            broker_pos_count = sum(
                1
                for sym, pos in self._positions.items()
                if not pos.is_flat and (
                    sym not in self._symbol_to_entry or self._symbol_to_entry[sym].broker == name
                )
            )
            await self._db.log_heartbeat(
                component="LiveRunner",
                broker=brk.name,
                status=status if healthy else "DISCONNECTED",
                equity=equity,
                open_positions=broker_pos_count,
                message=message or (self._risk.kill_switch_reason if self._risk.kill_switch_active else ""),
            )

        if self._broker_equities:
            self._risk.update_equity(sum(self._broker_equities.values()))

    async def _reconciliation_loop(self) -> None:
        while self._running:
            await asyncio.sleep(self._settings.reconciliation_interval_seconds)
            try:
                await self.reconcile_once()
            except Exception:
                logger.exception("Error during broker reconciliation")

    async def _heartbeat_loop(self) -> None:
        while self._running:
            await asyncio.sleep(self._settings.heartbeat_interval_seconds)
            try:
                await self.emit_heartbeat()
            except Exception:
                logger.exception("Error emitting heartbeat")

    async def _watchdog_loop(self) -> None:
        """Periodically checks broker health and auto-reconnects + re-subscribes if dropped."""
        check_interval = max(30, self._settings.heartbeat_interval_seconds * 2)
        while self._running:
            await asyncio.sleep(check_interval)
            for name, brk in self._brokers.items():
                try:
                    if not await brk.health_check():
                        logger.warning("Watchdog detected unhealthy broker '%s'; reconnecting...", name)
                        await self._alerter.send("DISCONNECT", f"Watchdog reconnecting broker '{name}'...")
                        await brk.connect()
                        for entry in self._entries:
                            if entry.broker == name:
                                await self._streams[name].subscribe(entry.instrument, entry.timeframe, self.handle_bar)
                        await self.reconcile_once()
                        logger.info("Watchdog successfully restored broker '%s'.", name)
                except (ConnectionError, OSError, TimeoutError) as exc:
                    logger.warning("Watchdog reconnect pending for '%s' (network unavailable: %s)", name, exc)
                except Exception as exc:
                    logger.warning("Watchdog reconnect failed for broker '%s': %s", name, exc)

    async def _daily_digest_loop(self) -> None:
        """Automatically emits a 24h telemetry digest at 00:00 UTC each day."""
        while self._running:
            now = utc_now()
            next_midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=5, microsecond=0)
            wait_seconds = max(1.0, (next_midnight - now).total_seconds())
            await asyncio.sleep(wait_seconds)
            if not self._running:
                break
            try:
                db_path = getattr(self._db, "db_path", self._settings.execution_sqlite_path)
                report = await TelemetryAnalyzer(db_path).generate_report(window_hours=24)
                digest = report.format_text()
                logger.info("\n%s", digest)
                await self._alerter.send("DAILY_DIGEST", digest)
            except Exception:
                logger.exception("Error generating scheduled daily digest")
