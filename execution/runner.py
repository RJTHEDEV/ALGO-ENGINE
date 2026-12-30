"""Live/paper execution runner with multi-broker orchestration, reconciliation, graceful shutdown, and webhook alerts."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import signal
import time
from collections import deque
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
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    MicrostructureState,
    OrderBookSnapshot,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
    PrivateExecutionEvent,
    Side,
    Signal,
    SignalAction,
    TimeInForce,
    bars_to_dataframe,
    utc_now,
)
from core.telemetry_models import RiskThrottleState
from data.alt_venue_intel import AltVenueIntelClient
from data.cross_exchange_intel import CrossExchangeIntelClient
from data.lead_lag import CrossVenueLeadLagWatcher
from data.market_intel import DeribitDVOLClient, MarketBreadthSnapshot, compute_market_breadth
from data.sentiment import BybitSentimentClient, SentimentSnapshot
from data.stablecoin_liquidity import StablecoinLiquidityClient
from data.store import TIMEFRAME_TO_TIMEDELTA
from data.streams import LiveStreamManager
from data.universe_scanner import DynamicMoverCandidate, DynamicUniverseConfig, DynamicUniverseScanner
from execution.batch_ranker import SignalBatchRanker, score_entry_signal
from execution.partial_tp import PartialTakeProfitManager, PartialTPConfig
from execution.shadow_arena import ShadowArena
from execution.state_db import StateDB
from execution.telegram_control import TelegramController
from execution.telemetry import ExecutionMetricsTracker, TelemetryAnalyzer
from execution.trailing_stop import TrailingStopConfig, TrailingStopManager
from risk.alpha_decay import CUSUMAlphaDecayGuard
from risk.beta_hedge import BetaHedgeConfig, PortfolioBetaHedger
from risk.catalyst_guard import CatalystGuard
from risk.liquidation_clusters import LiquidationClusterMapper
from risk.macro_shield import MacroEventShield
from risk.manager import RiskDecision, RiskManager
from risk.pipeline import OrderSizingPipeline
from risk.token_unlock_shield import TokenUnlockShield
from strategy.base import BaseStrategy
from strategy.crypto_algos import (
    SupertrendADXConfig,
    SupertrendADXStrategy,
    SupertrendEnsembleConfig,
    SupertrendEnsembleStrategy,
    compute_pair_scanner_snapshot,
)
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.l2_scalper import L2MakerScalperConfig, L2MakerScalperStrategy
from strategy.liquidation_exhaustion import LiquidationExhaustionConfig, LiquidationExhaustionStrategy
from strategy.regime_allocator import MarketRegime, RegimeAllocator
from strategy.session_timing import SessionTimingModel
from strategy.universe_rotator import HurstUniverseRotator
from strategy.volume_clock_pod import VolumeClockStrategyAdapter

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
    """Optional async Discord/Telegram webhook alerter with smart silent delivery and alert-tier filtering."""

    _CRITICAL_EVENTS: frozenset[str] = frozenset({"KILL_SWITCH", "DISCONNECT", "STATE_DRIFT"})
    _FILL_EVENTS: frozenset[str] = frozenset({"FILL", "TRADE_CLOSED", "DAILY_DIGEST"})
    _SILENT_EVENTS: frozenset[str] = frozenset({"TRAILING_SL"})
    VALID_MODES: tuple[str, ...] = ("all", "fills", "critical")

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
        self._alert_mode: str = "all"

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

    @property
    def alert_mode(self) -> str:
        return self._alert_mode

    def set_alert_mode(self, mode: str) -> str:
        clean = mode.strip().lower()
        if clean not in self.VALID_MODES:
            raise ValueError(f"Unsupported alert mode {mode!r}; choose from {self.VALID_MODES}.")
        self._alert_mode = clean
        return self._alert_mode

    def _should_deliver(self, event_type: str) -> bool:
        ev = event_type.upper()
        if self._alert_mode == "critical":
            return ev in self._CRITICAL_EVENTS
        if self._alert_mode == "fills":
            return ev in self._CRITICAL_EVENTS or ev in self._FILL_EVENTS
        return True

    async def send(self, event_type: str, message: str, *, silent: bool | None = None) -> None:
        """Send an alert without ever raising into the trading event loop."""
        if not self._should_deliver(event_type):
            return
        is_silent = (event_type.upper() in self._SILENT_EVENTS) if silent is None else bool(silent)
        formatted = f"[{event_type}] {message}"
        tasks: list[Any] = []

        if self._discord_url:
            tasks.append(asyncio.to_thread(self._post_fn, self._discord_url, {"content": formatted}))

        if self._telegram_url:
            payload: dict[str, Any] = {"text": formatted}
            if self._telegram_chat_id:
                payload["chat_id"] = self._telegram_chat_id
            if is_silent:
                payload["disable_notification"] = True
            tasks.append(asyncio.to_thread(self._post_fn, self._telegram_url, payload))
        elif self._telegram_token and self._telegram_chat_id:
            url = f"https://api.telegram.org/bot{self._telegram_token}/sendMessage"
            tg_payload: dict[str, Any] = {"chat_id": self._telegram_chat_id, "text": formatted}
            if is_silent:
                tg_payload["disable_notification"] = True
            tasks.append(
                asyncio.to_thread(
                    self._post_fn,
                    url,
                    tg_payload,
                )
            )

        if not tasks:
            return
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for res in results:
            if isinstance(res, Exception):
                msg = str(res)
                if self._telegram_token:
                    msg = msg.replace(self._telegram_token, "***REDACTED***")
                logger.warning("Webhook alert delivery failed (%s): %s", event_type, msg)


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
        stat_arb_pod: Any | None = None,
        shadow_arena: ShadowArena | None = None,
        alpha_decay_guard: CUSUMAlphaDecayGuard | None = None,
        catalyst_guard: CatalystGuard | None = None,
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
        self._sizing_pipeline = OrderSizingPipeline(risk_manager)
        self._db: Any = state_db or trade_logger or StateDB(settings.execution_sqlite_path)
        self._alerter = alerter or WebhookAlerter(settings)
        self._maker_executor = maker_executor
        self._stat_arb_pod = stat_arb_pod
        self._alpha_decay = alpha_decay_guard or CUSUMAlphaDecayGuard()
        self._shadow_arena: ShadowArena = shadow_arena or ShadowArena(
            [
                L2MakerScalperStrategy(L2MakerScalperConfig.champion_v2()),
                ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h")),
                SupertrendEnsembleStrategy(SupertrendEnsembleConfig(entry_timeframe="1h", trend_timeframe="4h")),
                LiquidationExhaustionStrategy(LiquidationExhaustionConfig(entry_timeframe="1h")),
                VolumeClockStrategyAdapter(
                    SupertrendADXStrategy(
                        SupertrendADXConfig(
                            entry_timeframe="1h",
                            trend_timeframe="4h",
                            st_multiplier=3.5,
                            adx_threshold=28.0,
                        )
                    ),
                    bucket_mult=1.25,
                ),
            ]
        )
        self._l2_scalper_sleeve = L2MakerScalperStrategy(L2MakerScalperConfig.champion_v2())
        self._l2_scalper_owned_symbols: set[str] = set()
        self._last_l2_sleeve_eval_mono: dict[str, float] = {}
        self._last_market_regime: MarketRegime = MarketRegime.MEAN_REVERTING_CHOP
        self._l2_scalper_major_whitelist: frozenset[str] = frozenset(
            {
                "SOLUSDT",
                "XRPUSDT",
                "DOGEUSDT",
                "SUIUSDT",
                "UNIUSDT",
                "LINKUSDT",
                "BCHUSDT",
                "ADAUSDT",
                "LTCUSDT",
                "NEARUSDT",
                "ENAUSDT",
                "AVAXUSDT",
            }
        )
        self._bandit = self._shadow_arena.bandit
        self._bandit.register_arm(self._strategy.strategy_id)
        self._bandit.register_arm(self._l2_scalper_sleeve.strategy_id)
        for child_pod in getattr(self._strategy, "_pods", ()):
            if hasattr(child_pod, "strategy_id"):
                self._bandit.register_arm(child_pod.strategy_id)
        self._trailing_stop = TrailingStopManager(
            TrailingStopConfig(enabled=settings.trailing_stop_enabled)
        )
        self._partial_tp = PartialTakeProfitManager(
            PartialTPConfig(
                enabled=settings.partial_tp_enabled,
                trigger_r_multiple=settings.partial_tp_r_multiple,
                scale_out_fraction=settings.partial_tp_fraction,
                stage2_enabled=settings.partial_tp_stage2_enabled,
                stage2_r_multiple=settings.partial_tp_stage2_r_multiple,
                stage2_fraction=settings.partial_tp_stage2_fraction,
            )
        )
        self._heartbeat_ping_url = settings.heartbeat_ping_url.get_secret_value().strip()
        self._metrics = ExecutionMetricsTracker()
        self._regime_allocator = RegimeAllocator()
        self._universe_rotator = HurstUniverseRotator()
        self._recent_events: deque[dict[str, str]] = deque(maxlen=8)
        self._lead_lag_watcher: CrossVenueLeadLagWatcher | None = None
        self._entries_paused: bool = False
        self._active_drift: list[dict[str, Any]] = []
        self._last_symbol_note: dict[str, str] = {}
        self._telegram_controller: TelegramController = TelegramController(settings, self)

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
        self._core_symbols: set[str] = {e.instrument.symbol for e in self._entries}
        self._dynamic_movers: dict[str, DynamicMoverCandidate] = {}
        self._universe_scanner: DynamicUniverseScanner = DynamicUniverseScanner(
            DynamicUniverseConfig(
                enabled=settings.dynamic_watchlist_enabled,
                max_dynamic_pairs=settings.dynamic_watchlist_max_pairs,
                scan_interval_seconds=settings.dynamic_watchlist_interval_seconds,
                min_turnover_24h_usd=settings.dynamic_watchlist_min_turnover_usd,
                min_abs_move_24h_pct=settings.dynamic_watchlist_min_move_pct,
                min_listing_age_hours=settings.dynamic_watchlist_min_age_hours,
            )
        )
        self._streams: dict[str, LiveStreamManager] = {
            name: LiveStreamManager(brk) for name, brk in self._brokers.items()
        }
        self._positions: dict[str, Position] = {}
        self._inflight_orders: dict[str, OrderRequest] = {}
        self._optimistic_reservations: set[str] = set()
        self._seen_closed_pnl_keys: set[str] = set()
        self._broker_equities: dict[str, float] = {}
        self._last_health: dict[str, bool] = {}
        self._running = False
        self._tasks: list[asyncio.Task[Any]] = []
        self._stop_event = asyncio.Event()
        self._order_lock = asyncio.Lock()
        self._batch_ranker = SignalBatchRanker(window_seconds=settings.signal_batch_window_seconds)
        self._last_close_receipt_ts: dict[str, float] = {}
        self._symbol_pod_owner: dict[str, str] = {}
        self._sentiment_client: BybitSentimentClient | None = (
            BybitSentimentClient(settings) if "bybit" in self._brokers else None
        )
        self._sentiment_cache: dict[str, tuple[float, SentimentSnapshot]] = {}
        self._dvol_client: DeribitDVOLClient = DeribitDVOLClient()
        self._cross_intel_client: CrossExchangeIntelClient = CrossExchangeIntelClient()
        self._alt_venue_client: AltVenueIntelClient = AltVenueIntelClient(list(self._symbol_to_entry.keys()))
        self._stablecoin_client: StablecoinLiquidityClient = StablecoinLiquidityClient()
        self._market_breadth: MarketBreadthSnapshot | None = None
        self._macro_shield: MacroEventShield = MacroEventShield.from_yaml(Path("config/macro_events.yaml"))
        self._macro_locked_events: set[str] = set()
        self._token_unlock_shield: TokenUnlockShield = TokenUnlockShield.from_yaml(Path("config/token_unlocks.yaml"))
        self._liq_cluster_mapper: LiquidationClusterMapper = LiquidationClusterMapper()
        self._session_timing: SessionTimingModel = SessionTimingModel()
        self._catalyst_guard: CatalystGuard = catalyst_guard or CatalystGuard(
            watchlist_symbols=list(self._symbol_to_entry.keys()),
            enabled=settings.catalyst_guard_enabled,
            gemini_api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.catalyst_guard_model,
        )
        self._beta_hedger: PortfolioBetaHedger = PortfolioBetaHedger(
            risk_manager,
            BetaHedgeConfig(
                enabled=settings.beta_hedge_enabled,
                hedge_ratio=settings.beta_hedge_ratio,
            ),
        )

    @property
    def positions(self) -> dict[str, Position]:
        return dict(self._positions)

    @property
    def metrics(self) -> ExecutionMetricsTracker:
        return self._metrics

    @property
    def entries_paused(self) -> bool:
        return self._entries_paused

    def pause_entries(self) -> None:
        """Pause new entries while keeping exits, trailing SLs, and kill switch active."""
        self._entries_paused = True
        logger.warning("LiveRunner new entries PAUSED via remote/operator control.")

    def resume_entries(self) -> None:
        """Resume normal new entry evaluation."""
        self._entries_paused = False
        logger.info("LiveRunner new entries RESUMED.")

    def _broker_for_symbol(self, symbol: str) -> BaseBroker:
        entry = self._symbol_to_entry[symbol]
        if entry.broker not in self._brokers:
            raise KeyError(f"Broker {entry.broker!r} for symbol {symbol} is not configured.")
        return self._brokers[entry.broker]

    async def _on_htf_bar(self, _bar: Bar, _df: pd.DataFrame) -> None:
        """No-op listener keeping higher-timeframe (e.g. 4h) buffers updated without firing entry logic."""
        return None

    async def _subscribe_entry_streams(self, entry: WatchlistEntry, *, resync_l2: bool = False) -> None:
        """Subscribe primary + higher-timeframe bar streams and L2/trade streams for ``entry``."""
        stream_mgr = self._streams[entry.broker]
        brk = self._brokers[entry.broker]
        await stream_mgr.subscribe(entry.instrument, entry.timeframe, self.handle_bar)
        for htf in self._strategy.timeframes:
            if htf != entry.timeframe:
                try:
                    await stream_mgr.subscribe(entry.instrument, htf, self._on_htf_bar)
                except Exception as exc:
                    logger.debug("HTF %s subscription skipped for %s: %s", htf, entry.instrument.symbol, exc)
        if self._settings.enable_l2_streams:
            try:
                await stream_mgr.subscribe_orderbook(
                    entry.instrument,
                    listener=lambda snap, micro, _e=entry: self._on_l2_orderbook_tick(_e, snap, micro),
                    depth=50,
                )
                await stream_mgr.subscribe_trades(entry.instrument)
                await stream_mgr.subscribe_liquidations(entry.instrument)
                if resync_l2:
                    await stream_mgr.resync_orderbook(entry.instrument, depth=50)
            except Exception as exc:
                logger.warning("L2/trade stream subscription failed for %s: %s", entry.instrument.symbol, exc)

    async def start(self) -> None:
        """Initialize StateDB, restore persisted risk/SL state, connect brokers, reconcile, and subscribe streams."""
        if hasattr(self._db, "enable_persistent_pool"):
            self._db.enable_persistent_pool()
        await self._db.initialize()
        if hasattr(self._db, "load_state"):
            try:
                saved_risk = await self._db.load_state("risk_runtime_state")
                if isinstance(saved_risk, dict):
                    self._risk.restore_runtime_state(saved_risk)
                saved_sl = await self._db.load_state("trailing_stop_state")
                if isinstance(saved_sl, dict):
                    self._trailing_stop.restore_state(saved_sl)
                saved_ptp = await self._db.load_state("partial_tp_state")
                if isinstance(saved_ptp, dict):
                    self._partial_tp.restore_state(saved_ptp)
                saved_decay = await self._db.load_state("alpha_decay_state")
                if isinstance(saved_decay, dict):
                    self._alpha_decay.restore_state(saved_decay)
                saved_bandit = await self._db.load_state("bandit_state")
                if isinstance(saved_bandit, dict):
                    self._bandit.restore_state(saved_bandit)
                saved_shadow = await self._db.load_state("shadow_arena_state")
                if isinstance(saved_shadow, dict):
                    inst_map = {e.instrument.symbol: e.instrument for e in self._entries}
                    self._shadow_arena.restore_state(saved_shadow, inst_map)
                saved_hmm = await self._db.load_state("hmm_regime_state")
                if isinstance(saved_hmm, dict):
                    self._regime_allocator.hmm.restore_state(saved_hmm)
                saved_owners = await self._db.load_state("strategy_owner_state")
                if isinstance(saved_owners, dict) and hasattr(self._strategy, "restore_state"):
                    self._strategy.restore_state(saved_owners)
            except Exception as exc:
                logger.warning("Failed to restore persisted risk/SL state: %s", exc)

        await asyncio.gather(*(brk.connect() for brk in self._brokers.values()))
        for name in self._brokers:
            self._last_health[name] = True

        await self.reconcile_once()
        await self.emit_heartbeat(status="STARTED")

        # Subscribe to real-time authenticated private execution & position WebSocket streams
        for name, brk in self._brokers.items():
            try:
                await brk.subscribe_private_executions(self._on_private_execution)
            except Exception as exc:
                logger.warning("Private execution WS subscription failed on %s: %s", name, exc)

        # Pre-seed rolling bar windows (primary + higher timeframes; >=250 1h bars so 240h Multi-Scale Hurst is live immediately)
        warmup_bars = max(self._strategy.lookback_bars + 10, 250)
        end_utc = utc_now()
        for entry in self._entries:
            stream_mgr = self._streams[entry.broker]
            brk = self._brokers[entry.broker]
            pad = 1.5 if entry.instrument.asset_class in {AssetClass.CRYPTO_SPOT, AssetClass.CRYPTO_PERP} else 4.0
            seed_tfs = [entry.timeframe] + [tf for tf in self._strategy.timeframes if tf != entry.timeframe]
            for tf in seed_tfs:
                tf_delta = TIMEFRAME_TO_TIMEDELTA.get(tf)
                if tf_delta is None:
                    continue
                tf_bars = warmup_bars if tf == entry.timeframe else max(45, warmup_bars // 2)
                start_utc = end_utc - tf_delta * int(tf_bars * pad)
                try:
                    hist_bars = await brk.fetch_historical_bars(
                        entry.instrument,
                        tf,
                        start_utc,
                        end_utc,
                    )
                    if hist_bars:
                        hist_df = bars_to_dataframe(hist_bars)
                        stream_mgr.seed_bars(
                            entry.instrument,
                            tf,
                            hist_df,
                        )
                        if tf == entry.timeframe:
                            self._l2_scalper_sleeve.seed_symbol_bars(entry.instrument.symbol, hist_df)
                            for s_acc in self._shadow_arena._accounts.values():
                                if hasattr(s_acc.strategy, "seed_symbol_bars"):
                                    s_acc.strategy.seed_symbol_bars(entry.instrument.symbol, hist_df)
                        logger.info(
                            "Seeded %d warmup %s bars for %s (%s)",
                            len(hist_bars),
                            tf,
                            entry.instrument.symbol,
                            entry.broker,
                        )
                except Exception as exc:
                    logger.warning(
                        "Warmup seed failed for %s %s (%s): %s",
                        entry.instrument.symbol,
                        tf,
                        entry.broker,
                        exc,
                    )
            await self._subscribe_entry_streams(entry)

        # Hot-plug initial top surging, dumping, and newly-graduated high-volume Bybit movers alongside Core 40
        if self._universe_scanner.config.enabled and "bybit" in self._brokers:
            try:
                await self.refresh_dynamic_watchlist_once()
            except Exception as exc:
                logger.warning("Initial dynamic universe scan skipped: %s", exc)

        # Cold-start warm replay: if ShadowArena has 0 activity after StateDB restore, replay last 36 seeded 1h bars
        if not self._shadow_arena.has_activity and self._entries:
            try:
                inst_map_w = {e.instrument.symbol: e.instrument for e in self._entries}
                ltf_w: dict[str, pd.DataFrame] = {}
                htf_w: dict[str, pd.DataFrame | None] = {}
                primary_tf = self._entries[0].timeframe
                for e in self._entries:
                    sm = self._streams[e.broker]
                    df1 = sm.get_dataframe(e.instrument, e.timeframe)
                    if not df1.empty:
                        ltf_w[e.instrument.symbol] = df1
                        htf_w[e.instrument.symbol] = sm.get_dataframe(e.instrument, "4h") if e.timeframe != "4h" else None
                replayed = self._shadow_arena.warm_seed_from_bars(
                    instruments=inst_map_w,
                    ltf_by_symbol=ltf_w,
                    htf_by_symbol=htf_w,
                    timeframe=primary_tf,
                    replay_bars=36,
                )
                if replayed > 0:
                    logger.info("Warm-seeded ShadowArena & Thompson Bandit across %d historical bar closes.", replayed)
            except Exception as exc:
                logger.debug("ShadowArena warm seed skipped: %s", exc)

        if (
            self._settings.enable_lead_lag_guard
            and "bybit" in self._streams
            and hasattr(self._brokers["bybit"], "subscribe_orderbook")
        ):
            bybit_syms = [e.instrument.symbol for e in self._entries if e.broker == "bybit"]
            if bybit_syms:
                bybit_stream = self._streams["bybit"]
                self._lead_lag_watcher = CrossVenueLeadLagWatcher(
                    bybit_syms,
                    local_mid_provider=lambda s: (
                        book.mid_price if (book := bybit_stream.get_orderbook(s)) is not None else None
                    ),
                    on_dislocation=bybit_stream.set_lead_lag_dislocation,
                )
                await self._lead_lag_watcher.start()

        if self._telegram_controller.enabled:
            await self._telegram_controller.start()

        self._running = True
        self._stop_event.clear()
        self._tasks = [
            asyncio.create_task(self._reconciliation_loop(), name="reconciliation_loop"),
            asyncio.create_task(self._heartbeat_loop(), name="heartbeat_loop"),
            asyncio.create_task(self._watchdog_loop(), name="watchdog_loop"),
            asyncio.create_task(self._daily_digest_loop(), name="daily_digest_loop"),
            asyncio.create_task(self._operator_command_loop(), name="operator_command_loop"),
        ]
        if self._universe_scanner.config.enabled and "bybit" in self._brokers:
            self._tasks.append(
                asyncio.create_task(self._dynamic_watchlist_loop(), name="dynamic_watchlist_loop")
            )

    async def stop(self) -> None:
        """Graceful shutdown: stop loops, cancel open working orders, log final state, disconnect."""
        if not self._running and not self._tasks:
            # Still ensure working orders are cancelled and brokers disconnected if connected
            pass
        self._running = False
        self._stop_event.set()

        await self._telegram_controller.stop()

        if self._lead_lag_watcher is not None:
            await self._lead_lag_watcher.stop()
            self._lead_lag_watcher = None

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

        if hasattr(self._db, "close"):
            try:
                await self._db.close()
            except Exception:
                pass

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

    async def _on_private_execution(self, event: PrivateExecutionEvent) -> None:
        """Apply real-time private WebSocket execution and position updates under ``_order_lock``."""
        closed_prev: Position | None = None
        async with self._order_lock:
            entry = self._symbol_to_entry.get(event.symbol)
            if event.event_type == "position" and event.position_qty is not None:
                if abs(event.position_qty) <= 1e-12:
                    if event.symbol in self._inflight_orders:
                        # Resting/cancelling PostOnly entry quote is still in-flight; keep optimistic reservation
                        # and NEVER mistake a 0-size WS position echo for a closed real position!
                        return
                    was_unfilled_reservation = event.symbol in self._optimistic_reservations
                    self._optimistic_reservations.discard(event.symbol)
                    self._l2_scalper_owned_symbols.discard(event.symbol)
                    popped = self._positions.pop(event.symbol, None)
                    if not was_unfilled_reservation:
                        closed_prev = popped
                    self._trailing_stop.clear_symbol(event.symbol)
                    self._partial_tp.clear_symbol(event.symbol)
                elif entry is not None:
                    self._optimistic_reservations.discard(event.symbol)
                    prev = self._positions.get(event.symbol)
                    keep_ts = (
                        prev.updated_at
                        if (prev is not None and not prev.is_flat and prev.quantity * event.position_qty > 0)
                        else event.timestamp_utc
                    )
                    self._positions[event.symbol] = Position(
                        instrument=entry.instrument,
                        quantity=event.position_qty,
                        avg_entry_price=event.position_entry_price or (prev.avg_entry_price if prev else 0.0),
                        market_price=prev.market_price if prev else (event.position_entry_price or 0.0),
                        stop_loss=event.stop_loss if event.stop_loss is not None else (prev.stop_loss if prev else None),
                        liq_price=event.liq_price if event.liq_price is not None else (prev.liq_price if prev else None),
                        updated_at=keep_ts,
                    )
            elif event.event_type == "execution" and event.filled_qty > 0 and entry is not None:
                self._optimistic_reservations.discard(event.symbol)
                res = OrderResult(
                    client_order_id=event.client_order_id or event.broker_order_id,
                    broker_order_id=event.broker_order_id,
                    instrument=entry.instrument,
                    side=event.side or Side.BUY,
                    quantity=event.filled_qty,
                    status=event.status or OrderStatus.FILLED,
                    filled_qty=event.filled_qty,
                    avg_fill_price=event.avg_fill_price,
                    commission=event.commission,
                    timestamp=event.timestamp_utc,
                    raw=event.raw,
                )
                if hasattr(self._db, "log_fill"):
                    await self._db.log_fill(broker=event.broker, result=res)

        if closed_prev is not None and not closed_prev.is_flat:
            asyncio.create_task(
                self._emit_trade_closed_receipt(event.broker, closed_prev, settle_delay_seconds=0.8),
                name=f"close_receipt_{closed_prev.instrument.symbol}",
            )

    async def _emit_trade_closed_receipt(
        self,
        broker_name: str,
        closed_pos: Position,
        *,
        settle_delay_seconds: float = 0.0,
    ) -> None:
        """Send an authoritative realized PnL receipt when a position closes (including server-side SL/TP)."""
        symbol = closed_pos.instrument.symbol
        now_mono = time.monotonic()
        last_ts = self._last_close_receipt_ts.get(symbol, -999.0)
        if now_mono - last_ts < 30.0:
            return
        self._last_close_receipt_ts[symbol] = now_mono

        if settle_delay_seconds > 0:
            await asyncio.sleep(settle_delay_seconds)

        broker = self._brokers.get(broker_name.lower())
        realized_pnl: float | None = None
        exit_px: float = closed_pos.market_price
        if broker is not None and hasattr(broker, "_ensure_http"):
            try:
                http = broker._ensure_http()
                if hasattr(http, "get_closed_pnl"):
                    for attempt in range(2):
                        resp = await asyncio.to_thread(
                            http.get_closed_pnl,
                            category="linear",
                            symbol=symbol,
                            limit=3,
                        )
                        rows = (resp.get("result") or {}).get("list") or []
                        matched_row: dict[str, Any] | None = None
                        now_utc = utc_now()
                        min_valid_dt = closed_pos.updated_at - timedelta(seconds=60)
                        max_age_cutoff = now_utc - timedelta(minutes=30)
                        for row in rows:
                            raw_ts = row.get("updatedTime") or row.get("createdTime")
                            oid = str(row.get("orderId") or "").strip()
                            dedup_key = f"{symbol}:{oid}:{raw_ts or ''}" if (oid or raw_ts) else ""
                            if dedup_key and dedup_key in self._seen_closed_pnl_keys:
                                continue
                            if raw_ts:
                                try:
                                    row_dt = ensure_utc(int(raw_ts))
                                    if row_dt < min_valid_dt or row_dt < max_age_cutoff:
                                        continue
                                except (TypeError, ValueError):
                                    pass
                            matched_row = row
                            if dedup_key:
                                self._seen_closed_pnl_keys.add(dedup_key)
                                if len(self._seen_closed_pnl_keys) > 2000:
                                    self._seen_closed_pnl_keys.pop()
                            break
                        if matched_row is not None:
                            realized_pnl = float(matched_row.get("closedPnl") or 0.0)
                            exit_px = float(matched_row.get("avgExitPrice") or exit_px or 0.0)
                            break
                        if attempt == 0 and rows:
                            # Exchange closed-pnl ledger can lag WS position event by ~0.5s; retry once
                            await asyncio.sleep(0.6)
                        else:
                            break
            except Exception as exc:
                logger.debug("Closed PnL lookup skipped for %s: %s", symbol, exc)

        if realized_pnl is None:
            # Estimate from last known mark/SL if exchange closed-pnl endpoint unavailable
            ref_exit = exit_px or closed_pos.stop_loss or closed_pos.avg_entry_price
            exit_px = ref_exit
            realized_pnl = (
                (ref_exit - closed_pos.avg_entry_price) * closed_pos.quantity * closed_pos.instrument.contract_multiplier
            )

        if broker is not None:
            try:
                bal = await broker.get_account_balance()
                self._broker_equities[broker_name.lower()] = float(bal.get("equity", 0.0))
            except Exception:
                pass
        total_eq = sum(self._broker_equities.values())

        entry_notional = max(closed_pos.instrument.notional_value(abs(closed_pos.quantity), closed_pos.avg_entry_price), 1e-8)
        net_ret_frac = realized_pnl / entry_notional
        pnl_pct = net_ret_frac * 100.0
        decayed_now = self._alpha_decay.record_trade_return(symbol, net_ret_frac)
        owner_arm = self._symbol_pod_owner.pop(symbol, self._strategy.strategy_id)
        self._bandit.update(owner_arm, net_ret_frac)
        if owner_arm != self._strategy.strategy_id:
            self._bandit.update(self._strategy.strategy_id, net_ret_frac)
        if decayed_now:
            logger.warning("CUSUM Alpha-Decay triggered on %s: throttling slot size to %.0f%%.", symbol, self._alpha_decay.size_multiplier(symbol) * 100.0)
        hold_sec = max(0, int((utc_now() - closed_pos.updated_at).total_seconds()))
        hold_str = f"{hold_sec // 3600}h {(hold_sec % 3600) // 60}m"
        side_lbl = "LONG" if closed_pos.quantity > 0 else "SHORT"
        outcome = "WIN" if realized_pnl >= 0 else "LOSS"

        self._recent_events.appendleft(
            {
                "ts": utc_now().strftime("%Y-%m-%d %H:%M"),
                "type": f"CLOSED_{outcome}",
                "symbol": symbol,
                "detail": f"{side_lbl} Net ${realized_pnl:+.2f} ({pnl_pct:+.1f}%) @ {exit_px:.5g}",
            }
        )
        msg = (
            f"{symbol} {side_lbl} ({outcome}) | Net PnL: ${realized_pnl:+.2f} ({pnl_pct:+.2f}%)\n"
            f"Entry: {closed_pos.avg_entry_price:.5g} -> Exit: {exit_px:.5g} | Qty: {abs(closed_pos.quantity):.4g} | Hold: {hold_str}\n"
            f"Updated Equity: ${total_eq:,.2f}"
        )
        await self._alerter.send("TRADE_CLOSED", msg)

    async def _on_l2_orderbook_tick(
        self,
        entry: WatchlistEntry,
        book: OrderBookSnapshot,
        micro: MicrostructureState,
    ) -> None:
        """Event-driven 1s L2 orderbook callback powering ShadowArena & optional live CHOP scalper sleeve."""
        if not self._running or book.best_bid <= 0.0 or book.best_ask <= 0.0:
            return
        symbol = entry.instrument.symbol

        # 1. Always feed zero-capital live ShadowArena (throttled internally to 1s/symbol)
        if self._shadow_arena is not None:
            self._shadow_arena.on_l2_tick(
                instrument=entry.instrument,
                book=book,
                microstructure=micro,
            )

        # 2. Optional live Stoikov+OFI+OBI L2 Maker Scalper Sleeve (strictly RiskManager-gated)
        if not self._settings.enable_l2_chop_scalper or symbol not in self._l2_scalper_major_whitelist:
            return
        if symbol in self._inflight_orders:
            return
        now_m = time.monotonic()
        if (now_m - self._last_l2_sleeve_eval_mono.get(symbol, 0.0)) < 1.0:
            return
        self._last_l2_sleeve_eval_mono[symbol] = now_m

        sm = self._streams.get(entry.broker)
        broker = self._brokers.get(entry.broker)
        if sm is None or broker is None:
            return
        df_1h = sm.get_dataframe(entry.instrument, entry.timeframe)
        if not df_1h.empty:
            self._l2_scalper_sleeve.seed_symbol_bars(symbol, df_1h)

        cur_pos = self._positions.get(symbol)
        has_open = cur_pos is not None and not cur_pos.is_flat
        if has_open and symbol not in self._l2_scalper_owned_symbols:
            # Never interfere with an open MultiPod v2 trend runner
            return

        # Intra-second +1.0R -> +9 bps fee-covered breakeven SL ratchet on scalper-owned positions
        if has_open and cur_pos is not None and hasattr(broker, "modify_position_sl"):
            be_sl = self._l2_scalper_sleeve.compute_breakeven_stop(cur_pos, book.best_bid, book.best_ask)
            if be_sl is not None:
                try:
                    if await broker.modify_position_sl(entry.instrument, be_sl):
                        cur_pos.stop_loss = be_sl
                except Exception:
                    pass

        sig = self._l2_scalper_sleeve.on_l2_tick(entry.instrument, book, micro, cur_pos)
        if sig is None:
            return

        if sig.action in {SignalAction.LONG, SignalAction.SHORT}:
            if self._entries_paused:
                return
            if self._settings.l2_scalper_chop_only and self._last_market_regime != MarketRegime.MEAN_REVERTING_CHOP:
                return
            if len([p for p in self._positions.values() if not p.is_flat]) >= self._risk.config.max_open_positions:
                return

        if df_1h.empty:
            return
        mid = book.mid_price
        synth_bar = Bar(
            timestamp=micro.timestamp_utc,
            open=mid,
            high=max(mid, book.best_ask),
            low=min(mid, book.best_bid),
            close=mid,
            volume=0.0,
            instrument=entry.instrument,
            timeframe=entry.timeframe,
        )
        if sig.action in {SignalAction.LONG, SignalAction.SHORT}:
            self._symbol_pod_owner[symbol] = sig.strategy_id
            self._l2_scalper_owned_symbols.add(symbol)
        res = await self._execute_signal(
            bar=synth_bar,
            entry_df=df_1h,
            signal_obj=sig,
            t_sig_ns=time.perf_counter_ns(),
        )
        if sig.action in {SignalAction.LONG, SignalAction.SHORT} and (res is None or res.filled_qty <= 0):
            self._l2_scalper_owned_symbols.discard(symbol)
        elif sig.action in {SignalAction.FLAT, SignalAction.EXIT} and res is not None and res.filled_qty > 0:
            self._l2_scalper_owned_symbols.discard(symbol)

    async def handle_bar(self, bar: Bar, entry_df: pd.DataFrame) -> OrderResult | None:
        """Closed-candle pipeline: bar window -> Strategy -> RiskManager -> Broker -> StateDB."""
        t0_ns = time.perf_counter_ns()
        symbol = bar.instrument.symbol
        entry = self._symbol_to_entry.get(symbol)
        if entry is None:
            logger.warning("Received bar for unregistered symbol %s; ignoring.", symbol)
            return None

        broker = self._brokers[entry.broker]
        stream_mgr = self._streams[entry.broker]

        # Pause new entries if L2 order-book feed is marked stale (sequence gap / resync pending)
        if stream_mgr.is_feed_stale(symbol):
            logger.warning("Skipping signal evaluation for %s: L2 feed is stale pending resync.", symbol)
            return None
        bars_by_tf: dict[str, pd.DataFrame] = {bar.timeframe: entry_df}
        for tf in self._strategy.timeframes:
            if tf != bar.timeframe:
                tf_df = stream_mgr.get_dataframe(entry.instrument, tf)
                if not tf_df.empty:
                    bars_by_tf[tf] = tf_df

        current_pos = self._positions.get(symbol)

        # 0. Dynamic server-side trailing stop & breakeven ratchet for open positions
        if current_pos is not None and not current_pos.is_flat and hasattr(broker, "modify_position_sl"):
            new_sl, sl_reason = self._trailing_stop.compute_new_stop(current_pos, entry_df)
            if new_sl is not None:
                try:
                    updated = await broker.modify_position_sl(entry.instrument, new_sl)
                    if updated:
                        prev_sl = current_pos.stop_loss
                        current_pos.stop_loss = new_sl
                        logger.info(
                            "Ratcheted server-side SL for %s: %s -> %s (%s)",
                            symbol,
                            prev_sl,
                            new_sl,
                            sl_reason,
                        )
                        await self._alerter.send(
                            "TRAILING_SL",
                            f"{broker.name.upper()} {symbol} SL tightened: {prev_sl} -> {new_sl} ({sl_reason})",
                        )
                        self._recent_events.appendleft(
                            {
                                "ts": utc_now().strftime("%Y-%m-%d %H:%M"),
                                "type": "TRAILING_SL",
                                "symbol": symbol,
                                "detail": f"{prev_sl} -> {new_sl} ({sl_reason})",
                            }
                        )
                except Exception as exc:
                    logger.warning("Failed to update trailing SL for %s: %s", symbol, exc)

        # Feed zero-capital Live Shadow Arena challengers on identical live bar & L2 spread
        micro_bar = stream_mgr.get_microstructure(symbol)
        if micro_bar is not None and hasattr(self._strategy, "update_microstructure"):
            self._strategy.update_microstructure(symbol, micro_bar, bar.close)
        if self._running and self._shadow_arena is not None:
            self._shadow_arena.on_bar(
                bar=bar,
                bars_by_tf=bars_by_tf,
                book=stream_mgr.get_orderbook(symbol),
                microstructure=micro_bar,
            )
        self._l2_scalper_sleeve.seed_symbol_bars(symbol, entry_df)
        if symbol in self._l2_scalper_owned_symbols and current_pos is not None and not current_pos.is_flat:
            return None

        signal_obj = self._strategy.on_bars(
            instrument=entry.instrument,
            bars_by_tf=bars_by_tf,
            current_position=current_pos,
        )
        if signal_obj is None:
            return None
        self._last_symbol_note[symbol] = signal_obj.action.value
        if signal_obj.action in {SignalAction.LONG, SignalAction.SHORT}:
            self._symbol_pod_owner[symbol] = str(signal_obj.metadata.get("pod_id") or self._strategy.strategy_id)
        if self._entries_paused and signal_obj.action in {SignalAction.LONG, SignalAction.SHORT}:
            self._last_symbol_note[symbol] = "PAUSED"
            logger.info("Entries PAUSED: skipping %s %s signal.", signal_obj.action.value, symbol)
            return None
        if signal_obj.action in {SignalAction.LONG, SignalAction.SHORT}:
            macro_blocked, macro_reason = self._macro_shield.is_blackout(utc_now())
            if macro_blocked:
                self._last_symbol_note[symbol] = "MACRO"
                logger.info("%s: skipping %s %s signal.", macro_reason, signal_obj.action.value, symbol)
                return None
            cat_vetoed, cat_reason = self._catalyst_guard.is_entry_vetoed(symbol, utc_now())
            if cat_vetoed:
                self._last_symbol_note[symbol] = "CATALYST"
                logger.warning("%s: vetoing %s %s entry.", cat_reason, signal_obj.action.value, symbol)
                return None
            cand_side_h = Side.BUY if signal_obj.action == SignalAction.LONG else Side.SELL
            ul_blocked, ul_reason = self._token_unlock_shield.check_entry(symbol, cand_side_h, utc_now())
            if ul_blocked:
                self._last_symbol_note[symbol] = "UNLOCK"
                logger.info("%s: skipping LONG %s entry.", ul_reason, symbol)
                return None
        t_sig_ns = time.perf_counter_ns()
        self._metrics.record_tick_to_signal((t_sig_ns - t0_ns) / 1_000_000.0)

        # Cross-sectional top-of-hour batch ranking when multiple watchlist pairs compete for slots
        should_batch = (
            self._running
            and self._settings.signal_batch_window_seconds > 0
            and signal_obj.action in {SignalAction.LONG, SignalAction.SHORT}
            and len(self._entries) > self._risk.config.max_open_positions
        )
        if should_batch:
            micro_now = stream_mgr.get_microstructure(symbol)
            pod_arm = str(signal_obj.metadata.get("pod_id") or signal_obj.strategy_id)
            b_mult = self._bandit.deterministic_multiplier(pod_arm)
            return await self._batch_ranker.submit(
                symbol=symbol,
                bar=bar,
                entry_df=entry_df,
                signal_obj=signal_obj,
                t_sig_ns=t_sig_ns,
                score=score_entry_signal(signal_obj, micro_now, bandit_mult=b_mult),
                execute_fn=self._execute_signal,
            )

        return await self._execute_signal(
            bar=bar,
            entry_df=entry_df,
            signal_obj=signal_obj,
            t_sig_ns=t_sig_ns,
        )

    async def _execute_signal(
        self,
        *,
        bar: Bar,
        entry_df: pd.DataFrame,
        signal_obj: Signal,
        t_sig_ns: int,
        slot_reserved_event: asyncio.Event | None = None,
    ) -> OrderResult | None:
        symbol = bar.instrument.symbol
        entry = self._symbol_to_entry[symbol]
        broker = self._brokers[entry.broker]
        stream_mgr = self._streams[entry.broker]

        try:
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
                for _b_name, brk in self._brokers.items():
                    await self._risk.enforce_kill_switch(brk, now=bar.timestamp)
                await self._alerter.send("KILL_SWITCH", self._risk.kill_switch_reason)

            # Pre-trade microstructure gate (spread & 8h funding rate) for new entries
            if signal_obj.action in {SignalAction.LONG, SignalAction.SHORT} and hasattr(
                broker, "get_market_snapshot"
            ):
                try:
                    snap = await broker.get_market_snapshot(entry.instrument)
                    cand_side = Side.BUY if signal_obj.action == SignalAction.LONG else Side.SELL
                    micro_ok, micro_reason = self._risk.check_microstructure(
                        side=cand_side,
                        spread_bps=snap.get("spread_bps"),
                        funding_rate=snap.get("funding_rate"),
                    )
                    if micro_ok and self._running:
                        sess_pre = self._session_timing.evaluate(
                            utc_now(),
                            side=cand_side,
                            funding_rate_8h=snap.get("funding_rate"),
                        )
                        if sess_pre.defer_pre_funding_entry:
                            micro_ok = False
                            micro_reason = sess_pre.reason
                    if not micro_ok:
                        self._last_symbol_note[symbol] = micro_reason.split(":", 1)[0].strip()[:14]
                        logger.warning("Microstructure gate blocked %s: %s", symbol, micro_reason)
                        dummy_order = self._risk.build_order_from_signal(
                            signal_obj,
                            equity=broker_equity,
                            mark_price=bar.close,
                            current_position=self._positions.get(symbol),
                        )
                        if dummy_order is not None and hasattr(self._db, "log_risk_decision"):
                            await self._db.log_risk_decision(
                                order=dummy_order,
                                decision=RiskDecision(approved=False, reason=micro_reason),
                                equity=total_equity,
                                timestamp=bar.timestamp,
                            )
                        return None
                except Exception as exc:
                    logger.debug("Market snapshot check skipped for %s: %s", symbol, exc)

            # Serialize RiskManager gating + optimistic position & inflight reservation across concurrent
            # top-of-the-hour bar closes so max_open_positions and leverage caps are never exceeded.
            async with self._order_lock:
                current_pos = self._positions.get(symbol)
                cand_rets: pd.Series | None = None
                open_rets: dict[str, pd.Series] = {}
                sentiment_scale = 1.0
                if signal_obj.action in {SignalAction.LONG, SignalAction.SHORT}:
                    cand_side = Side.BUY if signal_obj.action == SignalAction.LONG else Side.SELL
                    cand_rets = entry_df["close"].astype(float).pct_change().dropna().tail(72)

                    if (
                        self._sentiment_client is not None
                        and entry.broker == "bybit"
                        and entry.instrument.asset_class == AssetClass.CRYPTO_PERP
                        and hasattr(broker, "_ensure_http")
                    ):
                        try:
                            now_m = time.monotonic()
                            cached = self._sentiment_cache.get(symbol)
                            if cached is not None and (now_m - cached[0]) < 300.0:
                                snap_sent = cached[1]
                            else:
                                snap_sent = await self._sentiment_client.fetch_sentiment(entry.instrument)
                                self._sentiment_cache[symbol] = (now_m, snap_sent)
                            sentiment_scale = snap_sent.size_multiplier(cand_side)
                        except Exception as exc:
                            logger.debug("Sentiment scaling skipped for %s: %s", symbol, exc)

                    for open_sym, open_pos in self._positions.items():
                        if open_pos.is_flat or open_sym == symbol:
                            continue
                        open_entry = self._symbol_to_entry.get(open_sym)
                        if open_entry is not None:
                            odf = self._streams[open_entry.broker].get_dataframe(
                                open_entry.instrument, open_entry.timeframe
                            )
                            if not odf.empty:
                                open_rets[open_sym] = odf["close"].astype(float).pct_change().dropna().tail(48)

                is_entry = signal_obj.action in {SignalAction.LONG, SignalAction.SHORT}
                cand_side_e = Side.BUY if signal_obj.action == SignalAction.LONG else Side.SELL
                decay_scale = self._alpha_decay.size_multiplier(symbol) if is_entry else 1.0
                breadth_scale = (
                    self._market_breadth.size_multiplier(cand_side_e)
                    if (is_entry and self._market_breadth is not None and self._market_breadth.total_pairs >= 5)
                    else 1.0
                )
                dvol_snap = self._dvol_client.latest
                dvol_scale = dvol_snap.size_multiplier if (is_entry and dvol_snap is not None) else 1.0
                cx_snap = self._cross_intel_client.latest
                if is_entry and cx_snap is not None:
                    dvol_scale *= cx_snap.alt_long_size_multiplier(symbol, cand_side_e)
                    dvol_scale *= cx_snap.options_stress_size_multiplier()

                if is_entry:
                    # 1. 3-year-validated 0.85x Weekend Thin-Liquidity sizing (+405.1% 3Y, Sharpe 1.55)
                    sess_eval = self._session_timing.evaluate(bar.timestamp, side=cand_side_e)
                    dvol_scale *= sess_eval.size_multiplier

                    # 2. Per-altcoin Spot-vs-Perp basis & Hyperliquid whale crowding verification
                    alt_v = self._alt_venue_client.latest
                    if alt_v is not None:
                        coin_m = alt_v.for_symbol(symbol)
                        if coin_m is not None:
                            dvol_scale *= coin_m.entry_size_multiplier(cand_side_e)

                    # 3. Global USDT+USDC 7-day mint/burn liquidity drain guard
                    stbl_snap = self._stablecoin_client.latest
                    if stbl_snap is not None:
                        dvol_scale *= stbl_snap.size_multiplier(cand_side_e)

                    # 4. Pre-trade Liquidation Cluster Magnet diagnostic (& optional SL nudge if enabled)
                    cl_assess = self._liq_cluster_mapper.assess(
                        symbol=symbol,
                        df=entry_df,
                        side=cand_side_e,
                        entry_price=bar.close,
                        proposed_sl=signal_obj.stop_loss_price,
                    )
                    if cl_assess is not None:
                        new_meta = dict(signal_obj.metadata)
                        new_meta["liq_magnet_ratio"] = cl_assess.magnet_fuel_ratio
                        upd: dict[str, Any] = {"metadata": new_meta}
                        if cl_assess.nudged:
                            upd["stop_loss_price"] = entry.instrument.round_price(cl_assess.adjusted_sl)
                        signal_obj = signal_obj.model_copy(update=upd)

                order, decision, _sizing = self._sizing_pipeline.size_and_evaluate(
                    signal_obj,
                    broker_equity=broker_equity,
                    total_equity=total_equity,
                    mark_price=bar.close,
                    current_position=current_pos,
                    open_positions=list(self._positions.values()),
                    now=bar.timestamp,
                    candidate_returns_72h=cand_rets,
                    open_returns_48h=open_rets,
                    sentiment_scale=sentiment_scale,
                    decay_scale=decay_scale,
                    is_symbol_decaying=self._alpha_decay.is_decaying(symbol),
                    breadth_scale=breadth_scale,
                    dvol_scale=dvol_scale,
                )
                if order is None or decision is None:
                    return None
                if hasattr(self._db, "log_risk_decision"):
                    await self._db.log_risk_decision(
                        order=order,
                        decision=decision,
                        equity=total_equity,
                        timestamp=bar.timestamp,
                    )

                if not decision.approved or decision.order is None:
                    self._last_symbol_note[symbol] = str(decision.reason).split(":", 1)[0].strip()[:14]
                    logger.warning("Order rejected by RiskManager: %s", decision.reason)
                    await self._log_order(
                        broker_name=broker.name,
                        order=order,
                        status=OrderStatus.REJECTED,
                        risk_reason=decision.reason,
                    )
                    return None

                # Optimistically reserve slot + mark symbol in-flight so 5s reconcile never clobbers a resting maker quote
                prev_pos = self._positions.get(symbol)
                self._inflight_orders[symbol] = decision.order
                if decision.order.reduce_only:
                    self._positions.pop(symbol, None)
                    self._optimistic_reservations.discard(symbol)
                else:
                    if prev_pos is None or prev_pos.is_flat:
                        self._optimistic_reservations.add(symbol)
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
                        stop_loss=decision.order.stop_loss,
                        updated_at=bar.timestamp,
                    )
        finally:
            if slot_reserved_event is not None:
                slot_reserved_event.set()

        try:
            if self._maker_executor is not None:
                try:
                    result = await self._maker_executor.execute(broker, decision.order, equity=total_equity)
                except TypeError:
                    result = await self._maker_executor.execute(broker, decision.order)
            else:
                result = await broker.place_order(decision.order)
        except Exception as exc:
            logger.error("Order execution failed for %s: %s", symbol, exc)
            async with self._order_lock:
                self._inflight_orders.pop(symbol, None)
                self._optimistic_reservations.discard(symbol)
                if prev_pos is not None:
                    self._positions[symbol] = prev_pos
                else:
                    self._positions.pop(symbol, None)
            self._last_symbol_note[symbol] = "EXEC_ERR"
            await self._log_order(
                broker_name=broker.name,
                order=decision.order,
                status=OrderStatus.REJECTED,
                risk_reason=f"BROKER_ERROR: {str(exc)[:120]}",
            )
            return None

        t_ack_ns = time.perf_counter_ns()
        self._metrics.record_signal_to_ack((t_ack_ns - t_sig_ns) / 1_000_000.0)
        if result.filled_qty > 0:
            self._metrics.record_fill_type(
                is_maker=(self._maker_executor is not None and result.order_type == OrderType.LIMIT)
            )

        # Atomically clear in-flight flag AND roll back or commit position under one lock
        # so 5s reconcile_once() can never mistake a cancelled/unfilled reservation for an exchange close.
        async with self._order_lock:
            self._inflight_orders.pop(symbol, None)
            if result.filled_qty <= 0 and result.status in {OrderStatus.REJECTED, OrderStatus.CANCELLED}:
                self._optimistic_reservations.discard(symbol)
                if prev_pos is not None:
                    self._positions[symbol] = prev_pos
                else:
                    self._positions.pop(symbol, None)
            elif result.filled_qty > 0 and not decision.order.reduce_only:
                self._optimistic_reservations.discard(symbol)
                signed_fill = (
                    result.filled_qty if result.side.value == "BUY" else -result.filled_qty
                )
                self._positions[symbol] = Position(
                    instrument=entry.instrument,
                    quantity=signed_fill,
                    avg_entry_price=result.avg_fill_price or bar.close,
                    market_price=result.avg_fill_price or bar.close,
                    stop_loss=decision.order.stop_loss,
                    updated_at=result.timestamp,
                )
        pull_note = str((result.raw or {}).get("pull_reason") or "").strip() if isinstance(result.raw, dict) else ""
        eff_reason = (
            f"SHIELD: {pull_note}"
            if (pull_note and result.status == OrderStatus.CANCELLED and result.filled_qty <= 0)
            else decision.reason
        )
        await self._log_order(
            broker_name=broker.name,
            order=decision.order,
            result=result,
            risk_reason=eff_reason,
        )

        if result.filled_qty > 0:
            if decision.order.reduce_only:
                self._trailing_stop.clear_symbol(symbol)
            if hasattr(self._db, "log_fill"):
                await self._db.log_fill(broker=broker.name, result=result)
            if result.avg_fill_price > 0 and self._running:
                asyncio.create_task(
                    self._capture_post_fill_markout(
                        stream_mgr=stream_mgr,
                        symbol=symbol,
                        side=result.side.value,
                        fill_price=result.avg_fill_price,
                    ),
                    name=f"markout_{symbol}",
                )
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
        """Reconcile actual broker positions against internal state across all brokers.

        Protects active in-flight orders (e.g. resting 30s PostOnly maker quotes) from being
        overwritten or flagged as false STATE_DRIFT mid-execution.
        """
        broker_maps: dict[str, dict[str, Position]] = {}
        for name, brk in self._brokers.items():
            broker_positions = await brk.get_positions()
            broker_maps[name] = {p.instrument.symbol: p for p in broker_positions if not p.is_flat}

        all_discrepancies: list[dict[str, Any]] = []
        per_broker_discs: dict[str, list[dict[str, Any]]] = {}
        closed_by_exchange: list[tuple[str, Position]] = []

        async with self._order_lock:
            new_positions: dict[str, Position] = {}
            for name, broker_map in broker_maps.items():
                local_symbols = {
                    sym for sym, e in self._symbol_to_entry.items() if e.broker == name
                } | set(broker_map.keys())

                broker_discrepancies: list[dict[str, Any]] = []
                for symbol in sorted(local_symbols):
                    if symbol in self._inflight_orders:
                        # Preserve optimistic reservation while order is actively working
                        if symbol in broker_map:
                            new_positions[symbol] = broker_map[symbol]
                        elif symbol in self._positions:
                            new_positions[symbol] = self._positions[symbol]
                        continue

                    b_qty = broker_map[symbol].quantity if symbol in broker_map else 0.0
                    l_pos = self._positions.get(symbol)
                    l_qty = l_pos.quantity if (l_pos is not None and not l_pos.is_flat) else 0.0
                    if abs(b_qty - l_qty) > 1e-8:
                        was_unfilled_res = symbol in self._optimistic_reservations and abs(b_qty) <= 1e-8
                        self._optimistic_reservations.discard(symbol)
                        if not was_unfilled_res:
                            broker_discrepancies.append(
                                {"broker": name, "symbol": symbol, "local_qty": l_qty, "broker_qty": b_qty}
                            )
                            if self._running and l_pos is not None and abs(b_qty) <= 1e-8 and abs(l_qty) > 1e-8:
                                self._trailing_stop.clear_symbol(symbol)
                                self._partial_tp.clear_symbol(symbol)
                                self._l2_scalper_owned_symbols.discard(symbol)
                                closed_by_exchange.append((name, l_pos))
                    if symbol in broker_map:
                        self._optimistic_reservations.discard(symbol)
                        bp = broker_map[symbol]
                        entry_cfg = self._symbol_to_entry.get(symbol)
                        upd: dict[str, Any] = {}
                        if entry_cfg is not None:
                            upd["instrument"] = entry_cfg.instrument
                        if l_pos is not None and not l_pos.is_flat and (l_pos.quantity * bp.quantity > 0):
                            upd["updated_at"] = l_pos.updated_at
                        if upd:
                            bp = bp.model_copy(update=upd)
                        new_positions[symbol] = bp

                per_broker_discs[name] = broker_discrepancies
                all_discrepancies.extend(broker_discrepancies)

            self._positions = new_positions
            self._active_drift = list(all_discrepancies) if self._running else []

        for brk_name, c_pos in closed_by_exchange:
            asyncio.create_task(
                self._emit_trade_closed_receipt(brk_name, c_pos, settle_delay_seconds=0.3),
                name=f"close_receipt_rec_{c_pos.instrument.symbol}",
            )

        for name, broker_discrepancies in per_broker_discs.items():
            brk = self._brokers[name]
            await self._db.log_reconciliation(broker=brk.name, discrepancies=broker_discrepancies)
            if broker_discrepancies:
                logger.warning("Reconciliation discrepancies on %s: %s", name, broker_discrepancies)
                # Suppress noisy startup sync alerts; only alert on runtime position drift
                if self._running:
                    summary_lines = [
                        f"{d.get('symbol')}: local={d.get('local_qty')} vs broker={d.get('broker_qty')}"
                        for d in broker_discrepancies[:5]
                    ]
                    await self._alerter.send(
                        "STATE_DRIFT",
                        f"{name.upper()} position sync drift:\n" + "\n".join(summary_lines),
                    )
                    for disc in broker_discrepancies[:4]:
                        self._recent_events.appendleft(
                            {
                                "ts": utc_now().strftime("%Y-%m-%d %H:%M"),
                                "type": "STATE_DRIFT",
                                "symbol": str(disc.get("symbol", "")),
                                "detail": f"local={disc.get('local_qty')} vs broker={disc.get('broker_qty')}",
                            }
                        )

        return all_discrepancies

    async def _evaluate_stat_arb_pod(self) -> list[OrderResult]:
        """Run Beta-Neutral Cross-Sectional Stat-Arb Pod B rebalance on schedule, gated by RiskManager."""
        if self._stat_arb_pod is None or not self._stat_arb_pod.should_rebalance(utc_now()):
            return []
        instruments: dict[str, Instrument] = {}
        bars_by_sym: dict[str, pd.DataFrame] = {}
        for e in self._entries:
            sm = self._streams.get(e.broker)
            if sm is None:
                continue
            df = sm.get_dataframe(e.instrument, e.timeframe)
            if not df.empty:
                instruments[e.instrument.symbol] = e.instrument
                bars_by_sym[e.instrument.symbol] = df
        if not bars_by_sym:
            return []

        now = utc_now()
        signals = self._stat_arb_pod.generate_rebalance_signals(
            instruments=instruments,
            bars_by_symbol=bars_by_sym,
            open_positions=self.positions,
            timestamp=now,
        )
        results: list[OrderResult] = []
        for sig in signals:
            sym = sig.instrument.symbol
            df = bars_by_sym.get(sym)
            if df is None or df.empty:
                continue
            last_row = df.iloc[-1]
            bar = Bar(
                timestamp=last_row["timestamp"].to_pydatetime(),
                open=float(last_row["open"]),
                high=float(last_row["high"]),
                low=float(last_row["low"]),
                close=float(last_row["close"]),
                volume=float(last_row["volume"]),
                instrument=sig.instrument,
                timeframe=self._symbol_to_entry[sym].timeframe,
            )
            res = await self._execute_signal(
                bar=bar,
                entry_df=df,
                signal_obj=sig,
                t_sig_ns=time.perf_counter_ns(),
            )
            if res is not None:
                results.append(res)
        return results

    async def _apply_macro_breakeven_locks(self) -> None:
        """Ahead of a Tier-1 macro print, ratchet green trades (>= min R) to breakeven once per event."""
        ev = self._macro_shield.should_lock_breakeven(utc_now())
        if ev is None:
            return
        ev_key = f"{ev.name}@{ev.time_utc.isoformat()}"
        if ev_key in self._macro_locked_events:
            return
        for symbol, pos in list(self._positions.items()):
            if pos.is_flat or symbol in self._inflight_orders:
                continue
            entry = self._symbol_to_entry.get(symbol)
            if entry is None:
                continue
            broker = self._brokers.get(entry.broker)
            sm = self._streams.get(entry.broker)
            if broker is None or sm is None or not hasattr(broker, "modify_position_sl"):
                continue
            book = sm.get_orderbook(symbol)
            mark = book.mid_price if (book is not None and book.mid_price > 0) else pos.market_price
            new_sl = self._macro_shield.breakeven_stop_for(pos, mark)
            if new_sl is None:
                continue
            if await broker.modify_position_sl(entry.instrument, new_sl):
                prev = pos.stop_loss
                pos.stop_loss = new_sl
                detail = f"{prev} -> {new_sl} (BE lock before {ev.name})"
                logger.info("Macro breakeven lock %s: %s", symbol, detail)
                self._recent_events.appendleft(
                    {"ts": utc_now().strftime("%Y-%m-%d %H:%M"), "type": "MACRO_BE_LOCK", "symbol": symbol, "detail": detail}
                )
                await self._alerter.send("TRAILING_SL", f"{symbol} {detail}")
        self._macro_locked_events.add(ev_key)

    async def _refresh_and_apply_catalyst_guard(self) -> None:
        """Poll exchange announcements (5m cached TTL) and tighten profitable SLs to breakeven on risk alerts."""
        new_alerts = await self._catalyst_guard.refresh()
        for alert in new_alerts:
            msg = (
                f"CatalystGuard [{alert.category} sev={alert.severity} -> {alert.recommended_action}] "
                f"syms={alert.affected_symbols}: {alert.rationale}"
            )
            logger.warning(msg)
            self._recent_events.appendleft(
                {
                    "ts": utc_now().strftime("%Y-%m-%d %H:%M"),
                    "type": "CATALYST_GUARD",
                    "symbol": ",".join(alert.affected_symbols)[:12] or "ALL",
                    "detail": f"{alert.category}->{alert.recommended_action}",
                }
            )
            await self._alerter.send("CATALYST_GUARD", msg)

        if not self._positions:
            return
        for symbol, pos in list(self._positions.items()):
            if pos.is_flat or symbol in self._inflight_orders:
                continue
            entry = self._symbol_to_entry.get(symbol)
            if entry is None:
                continue
            broker = self._brokers.get(entry.broker)
            stream_mgr = self._streams.get(entry.broker)
            if broker is None or not hasattr(broker, "modify_position_sl"):
                continue
            book = stream_mgr.get_orderbook(symbol) if stream_mgr is not None else None
            mark = book.mid_price if (book is not None and book.mid_price > 0) else pos.market_price
            new_sl, reason = self._catalyst_guard.breakeven_stop_for(pos, mark)
            if new_sl is not None and await broker.modify_position_sl(entry.instrument, new_sl):
                prev = pos.stop_loss
                pos.stop_loss = new_sl
                detail = f"{prev} -> {new_sl} ({reason})"
                self._recent_events.appendleft(
                    {"ts": utc_now().strftime("%Y-%m-%d %H:%M"), "type": "CATALYST_BE_LOCK", "symbol": symbol, "detail": detail}
                )
                await self._alerter.send("TRAILING_SL", f"{symbol} {detail}")

    async def _evaluate_beta_hedge(self) -> OrderResult | None:
        """Evaluate BTCUSDT crash-beta overlay hedge; every order is gated by RiskManager inside the hedger."""
        broker = self._brokers.get("bybit")
        if broker is None or not hasattr(broker, "get_market_snapshot"):
            return None
        hedge_inst = self._beta_hedger.hedge_instrument
        hedge_sym = hedge_inst.symbol
        if hedge_sym in self._inflight_orders:
            return None
        dvol = self._dvol_client.latest
        regime = dvol.regime if dvol is not None else "UNKNOWN"

        snap = await broker.get_market_snapshot(hedge_inst)
        mark = float(snap.get("last") or 0.0)
        bars_by_sym: dict[str, pd.DataFrame] = {}
        for e in self._entries:
            sm = self._streams.get(e.broker)
            if sm is not None:
                df = sm.get_dataframe(e.instrument, e.timeframe)
                if not df.empty:
                    bars_by_sym[e.instrument.symbol] = df
        equity = sum(self._broker_equities.values())

        order, decision, _snap = self._beta_hedger.evaluate_hedge(
            equity=equity,
            open_positions=list(self._positions.values()),
            hedge_mark_price=mark,
            dvol_regime=regime,
            bars_by_symbol=bars_by_sym,
        )
        if decision is not None and not decision.approved:
            logger.info("Beta hedge order rejected by RiskManager: %s", decision.reason)
            return None
        if order is None:
            return None

        async with self._order_lock:
            self._inflight_orders[hedge_sym] = order
        try:
            result = await broker.place_order(order)
        except Exception as exc:
            logger.error("Beta hedge execution failed: %s", exc)
            await self._log_order(
                broker_name=broker.name,
                order=order,
                status=OrderStatus.REJECTED,
                risk_reason=f"BROKER_ERROR: {str(exc)[:120]}",
            )
            return None
        finally:
            async with self._order_lock:
                self._inflight_orders.pop(hedge_sym, None)

        await self._log_order(broker_name=broker.name, order=order, result=result, risk_reason="APPROVED")
        if result.filled_qty > 0 and hasattr(self._db, "log_fill"):
            await self._db.log_fill(broker=broker.name, result=result)
        tag = "UNWIND" if order.reduce_only else "HEDGE"
        detail = f"{tag} {order.side.value} {order.quantity} BTCUSDT @ ~{mark:.1f} (DVOL {regime})"
        self._recent_events.appendleft(
            {"ts": utc_now().strftime("%Y-%m-%d %H:%M"), "type": "BETA_HEDGE", "symbol": hedge_sym, "detail": detail}
        )
        await self._alerter.send("BETA_HEDGE", detail)
        return result

    async def _ratchet_open_stops_intrabar(self) -> None:
        """Evaluate intra-hour +1.5R breakeven & ATR trailing stops every heartbeat using live L2 mid-price."""
        if not self._trailing_stop.config.enabled or not self._positions:
            return
        for symbol, current_pos in list(self._positions.items()):
            if current_pos.is_flat or symbol in self._inflight_orders:
                continue
            entry = self._symbol_to_entry.get(symbol)
            if entry is None:
                continue
            broker = self._brokers.get(entry.broker)
            stream_mgr = self._streams.get(entry.broker)
            if broker is None or stream_mgr is None or not hasattr(broker, "modify_position_sl"):
                continue
            entry_df = stream_mgr.get_dataframe(entry.instrument, entry.timeframe)
            if entry_df.empty:
                continue
            book = stream_mgr.get_orderbook(symbol)
            live_px = (
                book.mid_price
                if (book is not None and book.mid_price > 0)
                else (current_pos.market_price if current_pos.market_price > 0 else None)
            )
            if live_px is None or live_px <= 0:
                continue
            self._partial_tp.anchor_initial_r(
                current_pos,
                fallback_r=self._trailing_stop.export_state().get(symbol),
            )
            new_sl, sl_reason = self._trailing_stop.compute_new_stop(
                current_pos,
                entry_df,
                live_mark_price=live_px,
            )
            if new_sl is not None:
                try:
                    updated = await broker.modify_position_sl(entry.instrument, new_sl)
                    if updated:
                        prev_sl = current_pos.stop_loss
                        current_pos.stop_loss = new_sl
                        logger.info(
                            "Intra-bar ratcheted server-side SL for %s: %s -> %s (%s @ %.5f)",
                            symbol,
                            prev_sl,
                            new_sl,
                            sl_reason,
                            live_px,
                        )
                        await self._alerter.send(
                            "TRAILING_SL",
                            f"{broker.name.upper()} {symbol} intra-bar SL tightened: {prev_sl} -> {new_sl} ({sl_reason})",
                        )
                        self._recent_events.appendleft(
                            {
                                "ts": utc_now().strftime("%Y-%m-%d %H:%M"),
                                "type": "TRAILING_SL",
                                "symbol": symbol,
                                "detail": f"{prev_sl} -> {new_sl} ({sl_reason})",
                            }
                        )
                except Exception as exc:
                    logger.debug("Intra-bar trailing SL check skipped for %s: %s", symbol, exc)

    async def _evaluate_partial_tp_intrabar(self) -> None:
        """Bank 20% climax slice at +4.0R via RiskManager-gated reduce-only order while keeping 80% runner."""
        if not self._partial_tp.config.enabled or not self._positions:
            return
        equity = max(sum(self._broker_equities.values()), 1.0)
        for symbol, current_pos in list(self._positions.items()):
            if current_pos.is_flat or symbol in self._inflight_orders or self._partial_tp.is_fully_scaled(symbol):
                continue
            entry = self._symbol_to_entry.get(symbol)
            if entry is None:
                continue
            broker = self._brokers.get(entry.broker)
            stream_mgr = self._streams.get(entry.broker)
            if broker is None:
                continue
            book = stream_mgr.get_orderbook(symbol) if stream_mgr is not None else None
            live_px = (
                book.mid_price
                if (book is not None and book.mid_price > 0)
                else (current_pos.market_price if current_pos.market_price > 0 else 0.0)
            )
            if live_px <= 0.0:
                continue

            self._partial_tp.anchor_initial_r(
                current_pos,
                fallback_r=self._trailing_stop.export_state().get(symbol),
            )
            order, be_sl, ptp_reason = self._partial_tp.evaluate(
                current_pos,
                mark_price=live_px,
                strategy_id=self._strategy.strategy_id,
            )
            if be_sl is not None and hasattr(broker, "modify_position_sl"):
                try:
                    if await broker.modify_position_sl(entry.instrument, be_sl):
                        current_pos.stop_loss = be_sl
                except Exception:
                    pass
            if order is None:
                if ptp_reason:
                    self._partial_tp.mark_scaled(symbol)
                continue

            decision = self._risk.evaluate(
                order,
                equity=equity,
                open_positions=list(self._positions.values()),
                mark_price=live_px,
            )
            if not decision.approved or decision.order is None:
                continue

            async with self._order_lock:
                self._inflight_orders[symbol] = decision.order
            try:
                if self._maker_executor is not None and entry.broker == "bybit":
                    res = await self._maker_executor.execute(broker, decision.order)
                else:
                    res = await broker.place_order(decision.order)
                did_fill = (
                    res.filled_qty > 0
                    or res.status in {OrderStatus.FILLED, OrderStatus.PARTIALLY_FILLED}
                    or (res.status == OrderStatus.SUBMITTED and self._maker_executor is None)
                )
                if did_fill:
                    target_st = int((decision.order.metadata or {}).get("partial_tp_stage") or 0) or None
                    self._partial_tp.mark_scaled(symbol, stage=target_st)
                    await self._log_order(broker_name=broker.name, order=decision.order, result=res, risk_reason="APPROVED")
                    self._recent_events.appendleft(
                        {"ts": utc_now().strftime("%Y-%m-%d %H:%M"), "type": "PARTIAL_TP", "symbol": symbol, "detail": ptp_reason}
                    )
                    await self._alerter.send("FILL", f"[PARTIAL_TP] {symbol} {ptp_reason} @ ~{live_px:.5g}")
            except Exception as exc:
                logger.debug("Partial TP order skipped on %s: %s", symbol, exc)
            finally:
                async with self._order_lock:
                    self._inflight_orders.pop(symbol, None)

    async def _capture_post_fill_markout(
        self,
        *,
        stream_mgr: LiveStreamManager,
        symbol: str,
        side: str,
        fill_price: float,
    ) -> None:
        """Sample live L2 mid-price at 1s, 5s, and 30s post-fill to track adverse selection."""
        try:
            prices: dict[int, float | None] = {}
            elapsed = 0.0
            for target_s in (1, 5, 30):
                await asyncio.sleep(max(0.0, target_s - elapsed))
                elapsed = float(target_s)
                book = stream_mgr.get_orderbook(symbol)
                prices[target_s] = book.mid_price if book is not None and book.mid_price > 0 else None
            self._metrics.record_adverse_selection_markout(
                side=side,
                fill_price=fill_price,
                price_1s=prices.get(1),
                price_5s=prices.get(5),
                price_30s=prices.get(30),
            )
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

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

        if self._running and status == "OK":
            await self._ratchet_open_stops_intrabar()
            try:
                await self._evaluate_partial_tp_intrabar()
            except Exception as exc:
                logger.debug("Partial TP evaluation skipped: %s", exc)
            try:
                await self._apply_macro_breakeven_locks()
            except Exception as exc:
                logger.debug("Macro breakeven lock skipped: %s", exc)
            try:
                await self._refresh_and_apply_catalyst_guard()
            except Exception as exc:
                logger.debug("Catalyst guard refresh skipped: %s", exc)
            if self._stat_arb_pod is not None and not self._entries_paused:
                await self._evaluate_stat_arb_pod()
            if self._beta_hedger.config.enabled:
                try:
                    await self._evaluate_beta_hedge()
                except Exception as exc:
                    logger.warning("Beta hedge evaluation failed: %s", exc)

        batch_fn = getattr(self._db, "save_states_batch", None)
        save_fn = getattr(self._db, "save_state", None) or getattr(self._db, "set_state", None)
        if batch_fn is not None or save_fn is not None:
            try:
                throttle_model = RiskThrottleState(
                    mode="PAUSED" if self._entries_paused else ("THROTTLED" if self._risk.throttle_active else "FULL"),
                    scale=self._risk.current_risk_scale,
                    peak_drawdown=self._risk.current_peak_drawdown,
                )
                state_batch: dict[str, Any] = {
                    "risk_throttle": throttle_model.to_wire_string(),
                    "risk_runtime_state": self._risk.export_runtime_state(),
                    "trailing_stop_state": self._trailing_stop.export_state(),
                    "partial_tp_state": self._partial_tp.export_state(),
                }
                # Persist L2 microstructure, lead-lag & feed health snapshot
                live_l2 = 0
                stale_l2 = 0
                obis: list[float] = []
                ofis: list[float] = []
                hawkes_vals: list[float] = []
                toxs: list[float] = []
                lls: list[float] = []
                per_sym_obi: dict[str, float] = {}
                per_sym_matrix: dict[str, dict[str, Any]] = {}
                is_v2_strat = any(tag in self._strategy.strategy_id.lower() for tag in ("v2", "multipod"))
                scan_st_mult = 3.5 if is_v2_strat else 2.5
                scan_adx_thr = 28.0 if is_v2_strat else 20.0
                for e in self._entries:
                    sm = self._streams.get(e.broker)
                    if sm is None:
                        continue
                    sym = e.instrument.symbol
                    micro = sm.get_microstructure(sym)
                    book_now = sm.get_orderbook(sym)
                    live_mid = book_now.mid_price if (book_now is not None and book_now.mid_price > 0) else None
                    df_1h = sm.get_dataframe(e.instrument, e.timeframe)
                    df_4h = sm.get_dataframe(e.instrument, "4h") if e.timeframe != "4h" else None
                    pos_obj = self._positions.get(sym)
                    pos_qty = pos_obj.quantity if (pos_obj is not None and not pos_obj.is_flat) else 0.0
                    scan_info = compute_pair_scanner_snapshot(
                        df_1h,
                        df_4h,
                        live_price=live_mid,
                        in_position_qty=pos_qty,
                        st_multiplier=scan_st_mult,
                        adx_threshold=scan_adx_thr,
                    )

                    cat_veto, _ = self._catalyst_guard.is_entry_vetoed(sym)
                    dyn_cand = self._dynamic_movers.get(sym)
                    row_info: dict[str, Any] = {
                        "note": "CATALYST" if cat_veto else self._last_symbol_note.get(sym, ""),
                        "adx_thr": scan_adx_thr,
                    }
                    if dyn_cand is not None:
                        row_info["hot_tag"] = dyn_cand.category_tag
                        row_info["vol_24h_m"] = round(dyn_cand.turnover_24h_usd / 1_000_000.0, 1)
                        row_info["chg_24h_pct"] = round(dyn_cand.price_change_24h_pct, 1)
                    if scan_info is not None:
                        row_info.update(scan_info)
                    if micro is not None:
                        if micro.is_feed_stale:
                            stale_l2 += 1
                        else:
                            live_l2 += 1
                        obis.append(micro.obi)
                        ofis.append(micro.ofi)
                        hawkes_vals.append(micro.hawkes_intensity)
                        toxs.append(micro.toxicity_score)
                        lls.append(micro.lead_lag_dislocation_bps)
                        per_sym_obi[sym] = round(micro.obi, 3)
                        row_info.update(
                            {
                                "sprd": round(micro.spread_bps, 2),
                                "obi": round(micro.obi, 2),
                                "ofi": round(micro.ofi, 2),
                                "hawkes": round(micro.hawkes_intensity, 2),
                                "hawkes_exh": bool(micro.hawkes_exhaustion),
                                "cvd": round(micro.cvd, 1),
                                "tox": round(micro.toxicity_score, 2),
                                "ll": round(micro.lead_lag_dislocation_bps, 1),
                                "stale": bool(micro.is_feed_stale),
                            }
                        )
                    if len(row_info) > 2 or row_info.get("note"):
                        per_sym_matrix[sym] = row_info

                state_batch["l2_telemetry"] = {
                    "live": live_l2,
                    "total": len(self._entries),
                    "stale": stale_l2,
                    "avg_obi": round(sum(obis) / len(obis), 3) if obis else 0.0,
                    "avg_ofi": round(sum(ofis) / len(ofis), 3) if ofis else 0.0,
                    "max_hawkes": round(max(hawkes_vals), 2) if hawkes_vals else 0.0,
                    "avg_tox": round(sum(toxs) / len(toxs), 3) if toxs else 0.0,
                    "max_ll_bps": round(max(lls, key=abs), 2) if lls else 0.0,
                    "per_sym_obi": per_sym_obi,
                    "per_sym": per_sym_matrix,
                }
                state_batch["active_drift"] = self._active_drift

                # Persist execution latency, maker fill ratio, amends, pulls & markouts
                m_sum = dict(self._metrics.summary())
                if self._maker_executor is not None:
                    m_sum["amends"] = getattr(self._maker_executor, "_total_amends", 0)
                    m_sum["pulls"] = getattr(self._maker_executor, "_total_toxicity_pulls", 0)
                    if getattr(self._maker_executor, "_total_maker_attempts", 0) > 0:
                        m_sum["maker_fill_ratio"] = round(self._maker_executor.maker_fill_ratio, 4)
                else:
                    m_sum["amends"] = 0
                    m_sum["pulls"] = 0
                state_batch["exec_metrics"] = m_sum

                # Classify universe-wide market regime from median 24h vol & median spread across all watchlist pairs
                if self._entries:
                    univ_bars: dict[str, pd.DataFrame] = {}
                    univ_spreads: dict[str, float] = {}
                    for e in self._entries:
                        sm = self._streams.get(e.broker)
                        if sm is None:
                            continue
                        sym = e.instrument.symbol
                        df = sm.get_dataframe(e.instrument, e.timeframe)
                        if not df.empty:
                            univ_bars[sym] = df
                        micro = sm.get_microstructure(sym)
                        if micro is not None and not micro.is_feed_stale and micro.spread_bps > 0:
                            univ_spreads[sym] = micro.spread_bps
                    if univ_bars:
                        reg = self._regime_allocator.classify_universe(
                            bars_by_symbol=univ_bars,
                            spreads_by_symbol=univ_spreads,
                        )
                        self._last_market_regime = reg.regime
                        state_batch["market_regime"] = reg.regime.value
                        state_batch["regime_posterior"] = reg.posterior
                        state_batch["hmm_regime_state"] = self._regime_allocator.hmm.export_state()
                        ranked_univ = self._universe_rotator.rank_universe(univ_bars)
                        state_batch["universe_rotation"] = {
                            "leaders": [s.symbol.replace("USDT", "") for s in ranked_univ if s.tier == "LEADER"][:6],
                            "coiled": [s.symbol.replace("USDT", "") for s in ranked_univ if s.tier == "COILED"][:6],
                            "benched": [
                                f"{s.symbol.replace('USDT', '')}(ER:{s.efficiency_ratio:.2f})"
                                for s in ranked_univ
                                if s.tier in {"BENCHED_CHOP", "BENCHED_EXHAUSTED"}
                            ][:6],
                        }

                if self._recent_events:
                    state_batch["recent_events"] = list(self._recent_events)

                state_batch["meta_filter"] = {
                    "enabled": hasattr(self._strategy, "signals_filtered"),
                    "evaluated": int(getattr(self._strategy, "signals_evaluated", 0)),
                    "filtered": int(getattr(self._strategy, "signals_filtered", 0)),
                    "tg_enabled": bool(self._telegram_controller.enabled),
                    "entries_paused": bool(self._entries_paused),
                }
                state_batch["macro_shield"] = self._macro_shield.status()
                state_batch["catalyst_guard"] = self._catalyst_guard.status()
                state_batch["dynamic_universe"] = {
                    **self._universe_scanner.last_scan_summary,
                    "enabled": self._universe_scanner.config.enabled,
                    "core_count": len(self._core_symbols),
                    "dynamic_count": len(self._dynamic_movers),
                    "dynamic_active": [c.to_dict() for c in self._dynamic_movers.values()],
                }
                state_batch["active_strategy"] = self._strategy.strategy_id
                if hasattr(self._strategy, "export_state"):
                    state_batch["strategy_owner_state"] = self._strategy.export_state()
                state_batch["beta_hedge"] = {
                    "enabled": self._beta_hedger.config.enabled,
                    **self._beta_hedger.latest_snapshot.to_dict(),
                }
                state_batch["shadow_leaderboard"] = self._shadow_arena.leaderboard()
                state_batch["shadow_arena_state"] = self._shadow_arena.export_state()
                state_batch["bandit_state"] = self._bandit.export_state()
                state_batch["bandit_summary"] = self._bandit.summary()
                state_batch["alpha_decay_state"] = self._alpha_decay.export_state()

                # 33-pair Cross-Market Breadth + Deribit DVOL + Cross-Exchange + Per-Alt Spot/Hyperliquid + Stablecoin Fuel
                self._market_breadth = compute_market_breadth(per_sym_matrix)
                dvol_now = await self._dvol_client.fetch_dvol() if self._running else self._dvol_client.latest
                cx_now = await self._cross_intel_client.fetch() if self._running else self._cross_intel_client.latest
                alt_v_now = await self._alt_venue_client.fetch() if self._running else self._alt_venue_client.latest
                stbl_now = await self._stablecoin_client.fetch() if self._running else self._stablecoin_client.latest
                sess_hb = self._session_timing.evaluate(utc_now())
                state_batch["market_intel"] = {
                    "breadth": self._market_breadth.to_dict(),
                    "dvol": dvol_now.to_dict() if dvol_now is not None else None,
                    "cross_exchange": cx_now.to_dict() if cx_now is not None else None,
                    "alt_venues": alt_v_now.summary_dict() if alt_v_now is not None else None,
                    "stablecoins": stbl_now.to_dict() if stbl_now is not None else None,
                    "token_unlocks": self._token_unlock_shield.status(),
                    "session": {
                        "name": sess_hb.session,
                        "mins_to_funding": sess_hb.minutes_to_funding,
                        "mult": sess_hb.size_multiplier,
                    },
                }

                if batch_fn is not None:
                    await batch_fn(state_batch)
                elif save_fn is not None:
                    for k, v in state_batch.items():
                        await save_fn(k, v)
            except Exception as exc:
                logger.debug("Failed to persist bot_state telemetry: %s", exc)

        if (
            self._heartbeat_ping_url
            and status == "OK"
            and all(self._last_health.values())
        ):
            try:
                await asyncio.to_thread(requests.get, self._heartbeat_ping_url, timeout=5)
            except Exception as exc:
                logger.debug("External heartbeat ping failed: %s", exc)

    async def _reconciliation_loop(self) -> None:
        while self._running:
            await asyncio.sleep(self._settings.reconciliation_interval_seconds)
            try:
                await self.reconcile_once()
            except Exception:
                logger.exception("Error during broker reconciliation")

    async def process_pending_operator_commands_once(self) -> list[dict[str, Any]]:
        """Execute pending desktop Web Cockpit operator commands via ``TelegramController`` + ``RiskManager``."""
        claim_fn = getattr(self._db, "claim_pending_operator_commands", None)
        complete_fn = getattr(self._db, "complete_operator_command", None)
        if claim_fn is None or complete_fn is None:
            return []
        claimed = await claim_fn(limit=8)
        processed: list[dict[str, Any]] = []
        for item in claimed:
            cid = int(item["id"])
            cmd_raw = str(item.get("command") or "").strip()
            try:
                html_reply = await self._telegram_controller.handle_command(cmd_raw)
                plain_reply = html.unescape(re.sub(r"<[^>]+>", "", html_reply or "")).strip()
                await complete_fn(cid, status="DONE", result_text=plain_reply)
                self._recent_events.appendleft(
                    {
                        "ts": utc_now().strftime("%Y-%m-%d %H:%M"),
                        "type": "OPERATOR",
                        "symbol": (cmd_raw.split()[1] if len(cmd_raw.split()) > 1 else "BOT")[:10],
                        "detail": f"{cmd_raw} -> {plain_reply[:80]}",
                    }
                )
                await self.reconcile_once()
                processed.append({"id": cid, "command": cmd_raw, "status": "DONE", "result": plain_reply})
            except Exception as exc:
                err_msg = f"Command failed: {exc}"
                logger.warning("Operator command %r failed: %s", cmd_raw, exc)
                await complete_fn(cid, status="ERROR", result_text=err_msg)
                processed.append({"id": cid, "command": cmd_raw, "status": "ERROR", "result": err_msg})
        return processed

    async def _operator_command_loop(self) -> None:
        while self._running:
            await asyncio.sleep(1.0)
            try:
                await self.process_pending_operator_commands_once()
            except Exception as exc:
                logger.debug("Operator command loop error: %s", exc)

    async def refresh_dynamic_watchlist_once(self) -> dict[str, list[str]]:
        """Scan all Bybit USDT perps, hot-plug surging/dumping/new movers, and evict flat cooled-off pairs."""
        if not self._universe_scanner.config.enabled or "bybit" not in self._brokers:
            return {"added": [], "evicted": [], "retained": []}
        brk = self._brokers["bybit"]
        if not hasattr(brk, "_ensure_http") or "bybit" not in self._streams:
            return {"added": [], "evicted": [], "retained": []}

        vetoes = set((self._catalyst_guard.status() or {}).get("vetoed_symbols") or [])
        candidates = await self._universe_scanner.scan_bybit(
            brk._ensure_http(),
            core_symbols=self._core_symbols,
            active_dynamic_symbols=set(self._dynamic_movers.keys()),
            vetoed_symbols=vetoes,
            account_equity_usd=self._broker_equities.get("bybit") or None,
        )
        desired_by_sym = {c.symbol: c for c in candidates}
        # Always adopt any pre-existing open Bybit perp/spot position not in Core 40 so restarts never orphan exits/SLs
        adopted_open_syms: set[str] = set()
        for pos_sym, pos_obj in list(self._positions.items()):
            if (
                not pos_obj.is_flat
                and pos_sym not in self._symbol_to_entry
                and pos_sym not in desired_by_sym
                and pos_obj.instrument.asset_class in {AssetClass.CRYPTO_PERP, AssetClass.CRYPTO_SPOT}
            ):
                adopted_open_syms.add(pos_sym)
                desired_by_sym[pos_sym] = DynamicMoverCandidate(
                    symbol=pos_sym,
                    instrument=pos_obj.instrument,
                    category_tag="OPEN_POS",
                    turnover_24h_usd=0.0,
                    open_interest_usd=0.0,
                    price_change_24h_pct=0.0,
                    spread_bps=0.0,
                    funding_rate=0.0,
                    listing_age_days=99.0,
                    min_order_notional_usd=5.0,
                    activity_score=999.0,
                )

        primary_tf = (
            next((e.timeframe for e in self._entries if e.broker == "bybit"), None)
            or self._strategy.timeframes[0]
        )
        all_tfs = tuple([primary_tf] + [tf for tf in self._strategy.timeframes if tf != primary_tf])
        stream_mgr = self._streams["bybit"]

        evicted: list[str] = []
        retained: list[str] = []

        # 1. Evict cooled-off dynamic pairs ONLY when completely flat and with zero working/reserved orders
        for sym in list(self._dynamic_movers.keys()):
            if sym in desired_by_sym:
                self._dynamic_movers[sym] = desired_by_sym[sym]
                retained.append(sym)
                continue
            pos = self._positions.get(sym)
            has_open_pos = pos is not None and not pos.is_flat
            if has_open_pos or sym in self._inflight_orders or sym in self._optimistic_reservations:
                retained.append(sym)
                continue
            entry_old = self._symbol_to_entry.pop(sym, None)
            self._dynamic_movers.pop(sym, None)
            self._last_symbol_note.pop(sym, None)
            self._entries = [e for e in self._entries if e.instrument.symbol != sym]
            if entry_old is not None:
                await stream_mgr.unsubscribe_symbol(entry_old.instrument, all_tfs)
            evicted.append(sym)

        # 2. Seed warmup bars and hot-plug newly discovered movers up to max_dynamic_pairs (always allowing adopted open positions)
        added: list[str] = []
        warmup_bars = max(self._strategy.lookback_bars + 10, 250)
        end_utc = utc_now()
        for sym, cand in desired_by_sym.items():
            if sym in self._symbol_to_entry:
                continue
            if (
                sym not in adopted_open_syms
                and len(self._dynamic_movers) >= self._universe_scanner.config.max_dynamic_pairs
            ):
                break
            entry_new = WatchlistEntry(broker="bybit", instrument=cand.instrument, timeframe=primary_tf)
            for tf in all_tfs:
                tf_delta = TIMEFRAME_TO_TIMEDELTA.get(tf)
                if tf_delta is None:
                    continue
                tf_bars = warmup_bars if tf == primary_tf else max(45, warmup_bars // 2)
                start_utc = end_utc - tf_delta * int(tf_bars * 1.5)
                try:
                    hist_bars = await brk.fetch_historical_bars(cand.instrument, tf, start_utc, end_utc)
                    if hist_bars:
                        hist_df = bars_to_dataframe(hist_bars)
                        stream_mgr.seed_bars(cand.instrument, tf, hist_df)
                        if tf == primary_tf:
                            self._l2_scalper_sleeve.seed_symbol_bars(sym, hist_df)
                            for s_acc in self._shadow_arena._accounts.values():
                                if hasattr(s_acc.strategy, "seed_symbol_bars"):
                                    s_acc.strategy.seed_symbol_bars(sym, hist_df)
                except Exception as exc:
                    logger.debug("Dynamic warmup seed skipped for %s (%s): %s", sym, tf, exc)

            await self._subscribe_entry_streams(entry_new, resync_l2=True)
            self._entries.append(entry_new)
            self._symbol_to_entry[sym] = entry_new
            self._dynamic_movers[sym] = cand
            self._catalyst_guard.register_symbols([sym])
            added.append(sym)
            await asyncio.sleep(0.05)

        if added or evicted:
            add_preview = ", ".join(
                f"{s.replace('USDT', '')}({self._dynamic_movers[s].category_tag} {self._dynamic_movers[s].price_change_24h_pct:+.0f}%)"
                for s in added[:5]
            )
            logger.info(
                "Dynamic Hot-Mover Radar rotated: +%d added (%s), -%d evicted | Active: %d Core + %d Hot",
                len(added),
                add_preview or "none",
                len(evicted),
                len(self._core_symbols),
                len(self._dynamic_movers),
            )
            if added:
                self._recent_events.appendleft(
                    {
                        "ts": utc_now().strftime("%Y-%m-%d %H:%M"),
                        "type": "HOT_RADAR",
                        "symbol": "BYBIT",
                        "detail": f"+{len(added)} movers ({add_preview})",
                    }
                )

        return {"added": added, "evicted": evicted, "retained": retained}

    async def _dynamic_watchlist_loop(self) -> None:
        interval = max(60, int(self._universe_scanner.config.scan_interval_seconds))
        while self._running:
            await asyncio.sleep(interval)
            if not self._running:
                break
            try:
                await self.refresh_dynamic_watchlist_once()
            except Exception as exc:
                logger.warning("Dynamic watchlist scan iteration failed: %s", exc)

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
                        # Confirm with a second probe 2s later to ignore single transient REST hiccups
                        await asyncio.sleep(2.0)
                        if await brk.health_check():
                            continue
                        logger.warning("Watchdog detected unhealthy broker '%s'; reconnecting...", name)
                        await self._alerter.send("DISCONNECT", f"Watchdog reconnecting broker '{name}'...")
                        try:
                            await brk.disconnect()
                        except Exception:
                            pass
                        sm = self._streams.get(name)
                        if sm is not None:
                            sm.reset_subscriptions()
                        await brk.connect()
                        try:
                            await brk.subscribe_private_executions(self._on_private_execution)
                        except Exception as exc:
                            logger.warning("Watchdog private WS re-subscribe failed on '%s': %s", name, exc)
                        for entry in self._entries:
                            if entry.broker == name:
                                await self._subscribe_entry_streams(entry, resync_l2=True)
                                await asyncio.sleep(0.06)
                        await self.reconcile_once()
                        logger.info("Watchdog successfully restored broker '%s' (bars + L2 + private WS).", name)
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
                if hasattr(self._db, "prune_old_records"):
                    pruned = await self._db.prune_old_records(keep_days=7)
                    logger.info("Daily StateDB maintenance pruned: %s", pruned)
                db_path = getattr(self._db, "db_path", self._settings.execution_sqlite_path)
                report = await TelemetryAnalyzer(db_path).generate_report(window_hours=24)
                digest = report.format_text()
                logger.info("\n%s", digest)
                await self._alerter.send("DAILY_DIGEST", digest)
            except Exception:
                logger.exception("Error generating scheduled daily digest")
