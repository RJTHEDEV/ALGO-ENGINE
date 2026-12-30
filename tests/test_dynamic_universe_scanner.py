"""Unit & integration tests for DynamicUniverseScanner and LiveRunner hot-plug rotation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from brokers.base import BarCallback, BaseBroker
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
    Side,
    Signal,
    SignalAction,
    standardize_ohlcv_df,
)
from data.universe_scanner import DynamicUniverseConfig, DynamicUniverseScanner
from execution.runner import LiveRunner, WatchlistEntry
from execution.state_db import StateDB
from execution.telegram_control import TelegramController
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
from strategy.registry import build_strategy


def _spec(
    symbol: str,
    *,
    launch_age_hours: float = 400.0,
    server_ms: int = 1_800_000_000_000,
    symbol_type: str = "",
    min_qty: str = "1",
    qty_step: str = "1",
    tick_size: str = "0.001",
    status: str = "Trading",
    is_pre_listing: bool = False,
) -> dict[str, Any]:
    launch_ms = int(server_ms - launch_age_hours * 3_600_000)
    return {
        "symbol": symbol,
        "status": status,
        "contractType": "LinearPerpetual",
        "symbolType": symbol_type,
        "isPreListing": is_pre_listing,
        "launchTime": str(launch_ms),
        "priceFilter": {"tickSize": tick_size},
        "lotSizeFilter": {"qtyStep": qty_step, "minOrderQty": min_qty, "minNotionalValue": "5"},
    }


def _tkr(
    symbol: str,
    *,
    price: float = 2.0,
    spread_bps: float = 3.0,
    turnover_m: float = 40.0,
    oi_m: float = 8.0,
    chg_pct: float = 15.0,
    funding: float = 0.0001,
) -> dict[str, Any]:
    half_sp = price * (spread_bps / 20_000.0)
    return {
        "symbol": symbol,
        "lastPrice": f"{price:.6f}",
        "bid1Price": f"{price - half_sp:.6f}",
        "ask1Price": f"{price + half_sp:.6f}",
        "turnover24h": f"{turnover_m * 1_000_000.0:.2f}",
        "openInterestValue": f"{oi_m * 1_000_000.0:.2f}",
        "price24hPcnt": f"{chg_pct / 100.0:.6f}",
        "fundingRate": f"{funding:.6f}",
    }


def test_dynamic_universe_scanner_ranks_surgers_dumpers_new_pairs_and_enforces_safety_filters() -> None:
    srv_ms = 1_800_000_000_000
    scanner = DynamicUniverseScanner(DynamicUniverseConfig(max_dynamic_pairs=10))

    specs = {
        "SOLUSDT": _spec("SOLUSDT", server_ms=srv_ms),
        "MAGMAUSDT": _spec("MAGMAUSDT", launch_age_hours=300.0, symbol_type="innovation", server_ms=srv_ms),
        "BANKUSDT": _spec("BANKUSDT", launch_age_hours=800.0, server_ms=srv_ms),
        "HYPEUSDT": _spec("HYPEUSDT", launch_age_hours=1200.0, min_qty="0.1", qty_step="0.1", server_ms=srv_ms),
        # Filtered out:
        "NVDAUSDT": _spec("NVDAUSDT", symbol_type="stock", server_ms=srv_ms),
        "SOXLUSDT": _spec("SOXLUSDT", symbol_type="ETF", server_ms=srv_ms),
        "XAUUSDT": _spec("XAUUSDT", symbol_type="commodity", server_ms=srv_ms),
        "USDCUSDT": _spec("USDCUSDT", server_ms=srv_ms),
        "HOUR1USDT": _spec("HOUR1USDT", launch_age_hours=12.0, symbol_type="innovation", server_ms=srv_ms),
        "BIGLOTUSDT": _spec("BIGLOTUSDT", min_qty="1.0", server_ms=srv_ms),  # 1.0 * $85 = $85 min lot > $12
        "WIDESPRDUSDT": _spec("WIDESPRDUSDT", server_ms=srv_ms),
        "TOXFUNDUSDT": _spec("TOXFUNDUSDT", server_ms=srv_ms),
        "VETOEDUSDT": _spec("VETOEDUSDT", server_ms=srv_ms),
    }
    tickers = [
        _tkr("SOLUSDT", turnover_m=500.0, chg_pct=12.0),  # Core pair -> skipped
        _tkr("MAGMAUSDT", turnover_m=180.0, chg_pct=48.0, spread_bps=3.5),  # NEW+SURGE (innovation, 12.5d old)
        _tkr("BANKUSDT", turnover_m=60.0, chg_pct=-22.5, spread_bps=4.0),  # DUMP
        _tkr("HYPEUSDT", price=25.0, turnover_m=240.0, oi_m=150.0, chg_pct=-3.2, spread_bps=1.0),  # HIGH_VOL ($2.50 min lot)
        _tkr("NVDAUSDT", turnover_m=90.0, chg_pct=14.0),  # TradFi stock -> blocked
        _tkr("SOXLUSDT", turnover_m=300.0, chg_pct=9.0),  # TradFi ETF -> blocked
        _tkr("XAUUSDT", turnover_m=180.0, chg_pct=2.0),  # Commodity -> blocked
        _tkr("USDCUSDT", price=1.0, turnover_m=900.0, chg_pct=0.02),  # Stablecoin -> blocked
        _tkr("HOUR1USDT", turnover_m=75.0, chg_pct=95.0),  # <96h age -> blocked
        _tkr("BIGLOTUSDT", price=85.0, turnover_m=90.0, chg_pct=18.0),  # $85 min lot -> blocked on $65 account
        _tkr("WIDESPRDUSDT", turnover_m=40.0, chg_pct=20.0, spread_bps=28.0),  # >12bp spread -> blocked
        _tkr("TOXFUNDUSDT", turnover_m=45.0, chg_pct=-19.0, funding=-0.015),  # -1.5% funding -> blocked
        _tkr("VETOEDUSDT", turnover_m=80.0, chg_pct=-30.0),  # CatalystGuard vetoed -> blocked
    ]

    selected = scanner.evaluate_universe(
        instrument_specs=specs,
        ticker_rows=tickers,
        server_time_ms=srv_ms,
        core_symbols={"SOLUSDT"},
        vetoed_symbols={"VETOEDUSDT"},
        account_equity_usd=65.0,
    )
    by_sym = {c.symbol: c for c in selected}
    assert set(by_sym.keys()) == {"MAGMAUSDT", "BANKUSDT", "HYPEUSDT"}
    assert by_sym["MAGMAUSDT"].category_tag == "NEW+SURGE"
    assert by_sym["BANKUSDT"].category_tag == "DUMP"
    assert by_sym["HYPEUSDT"].category_tag == "HIGH_VOL"
    # MAGMA (NEW+SURGE, $180M, +48%) ranks #1
    assert selected[0].symbol == "MAGMAUSDT"


def test_graduated_4_day_new_listing_evaluates_cleanly_in_multipod_v2() -> None:
    """Verify a 4.5-day-old (108 x 1h bars = 27 x 4h bars) graduated listing fires MultiPod v2 signals."""
    mp = build_strategy(
        "multipod",
        timeframe="1h",
        target_risk_pct=0.03,
        overrides={"max_exhaustion_er": 0.95},
    )
    inst = Instrument(symbol="NEWCOINUSDT", asset_class=AssetClass.CRYPTO_PERP)
    base = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)
    rows = []
    px = 1.00
    for i in range(108):  # 4.5 days of 1h bars (27 resampled 4h bars < 31 old threshold, >= 20 new threshold)
        step = 0.003 if i < 80 else 0.012
        px += step if (i % 3 != 0 or i >= 80) else -0.004
        rows.append(
            {
                "timestamp": base + timedelta(hours=i),
                "open": px - 0.005,
                "high": px + 0.012,
                "low": px - 0.008,
                "close": px + (0.045 if i == 107 else 0.0),
                "volume": 50_000.0,
            }
        )
    df_1h = standardize_ohlcv_df(pd.DataFrame(rows))
    sig = mp.on_bars(inst, {"1h": df_1h})
    assert sig is not None and sig.action == SignalAction.LONG
    assert float(sig.metadata.get("htf_adx", 0.0)) >= 28.0


@pytest.mark.asyncio
async def test_live_runner_hot_plug_rotation_open_position_protection_and_telegram_hot_cmd(tmp_path: Path) -> None:
    srv_ms = 1_800_000_000_000

    class _DynamicMockHTTP:
        def __init__(self) -> None:
            self.specs = {
                "COREUSDT": _spec("COREUSDT", server_ms=srv_ms),
                "SURGEUSDT": _spec("SURGEUSDT", launch_age_hours=200.0, symbol_type="innovation", server_ms=srv_ms),
                "DUMPUSDT": _spec("DUMPUSDT", launch_age_hours=600.0, server_ms=srv_ms),
            }
            self.tickers = [
                _tkr("COREUSDT", turnover_m=50.0, chg_pct=5.0),
                _tkr("SURGEUSDT", turnover_m=120.0, chg_pct=35.0),
                _tkr("DUMPUSDT", turnover_m=70.0, chg_pct=-20.0),
            ]

        def get_instruments_info(self, **kwargs: Any) -> dict[str, Any]:
            return {"time": srv_ms, "result": {"list": list(self.specs.values()), "nextPageCursor": ""}}

        def get_tickers(self, **kwargs: Any) -> dict[str, Any]:
            return {"time": srv_ms, "result": {"list": list(self.tickers)}}

    class _DynamicMockBroker(BaseBroker):
        def __init__(self) -> None:
            self.http = _DynamicMockHTTP()
            self.subscribed_bars: set[tuple[str, str]] = set()
            self.subscribed_ob: set[str] = set()
            self.unsubscribed: list[str] = []

        @property
        def name(self) -> str:
            return "bybit"

        @property
        def supported_asset_classes(self) -> frozenset[AssetClass]:
            return frozenset({AssetClass.CRYPTO_PERP})

        def _ensure_http(self) -> Any:
            return self.http

        async def connect(self) -> None:
            return None

        async def disconnect(self) -> None:
            return None

        async def health_check(self) -> bool:
            return True

        async def fetch_historical_bars(self, instrument, timeframe, start_utc, end_utc) -> list[Bar]:
            base = datetime(2026, 12, 25, 0, 0, tzinfo=timezone.utc)
            return [
                Bar(
                    timestamp=base + timedelta(hours=i),
                    open=2.0,
                    high=2.05,
                    low=1.95,
                    close=2.01,
                    volume=1000.0,
                    instrument=instrument,
                    timeframe=timeframe,
                )
                for i in range(30)
            ]

        async def subscribe_bars(self, instrument, timeframe, callback: BarCallback) -> None:
            self.subscribed_bars.add((instrument.symbol, timeframe))

        async def subscribe_orderbook(self, instrument, callback, *, depth=50) -> None:
            self.subscribed_ob.add(instrument.symbol)

        async def subscribe_trades(self, instrument, callback) -> None:
            return None

        async def subscribe_private_executions(self, callback) -> None:
            return None

        async def unsubscribe_symbol(self, instrument, timeframes=("1h", "4h"), *, depth=50) -> None:
            self.unsubscribed.append(instrument.symbol)

        async def fetch_orderbook_snapshot(self, instrument, *, depth=50) -> OrderBookSnapshot:
            return OrderBookSnapshot(
                symbol=instrument.symbol,
                timestamp_utc=datetime.now(timezone.utc),
                update_id=10,
                bids=(OrderBookLevel(price=2.00, size=100.0),),
                asks=(OrderBookLevel(price=2.0004, size=100.0),),
            )

        async def amend_order(self, broker_order_id, instrument, *, new_price=None, new_quantity=None) -> OrderResult:
            return OrderResult(
                client_order_id=broker_order_id,
                broker_order_id=broker_order_id,
                instrument=instrument,
                side=Side.BUY,
                order_type=OrderType.LIMIT,
                quantity=new_quantity or 1.0,
                limit_price=new_price,
                status=OrderStatus.SUBMITTED,
            )

        async def place_order(self, order: OrderRequest) -> OrderResult:
            return OrderResult(
                client_order_id=order.client_order_id,
                broker_order_id="OID-1",
                instrument=order.instrument,
                side=order.side,
                order_type=order.order_type,
                quantity=order.quantity,
                status=OrderStatus.FILLED,
                filled_qty=order.quantity,
                avg_fill_price=2.0,
            )

        async def cancel_all_orders(self, instrument=None, *, include_stop_orders: bool = False) -> int:
            return 0

        async def get_positions(self) -> list[Position]:
            return []

        async def get_account_balance(self) -> dict[str, Any]:
            return {"equity": 65.0, "cash": 65.0, "buying_power": 195.0}

    class _Simple2TFStrategy(BaseStrategy):
        @property
        def strategy_id(self) -> str:
            return "multipod_st_chand"

        @property
        def timeframes(self) -> tuple[str, ...]:
            return ("1h", "4h")

        def on_bars(self, instrument, bars_by_tf, current_position=None) -> Signal | None:
            return None

    core_inst = Instrument(symbol="COREUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    brk = _DynamicMockBroker()
    settings = Settings(
        _env_file=None,
        execution_sqlite_path=tmp_path / "dyn.db",
        enable_l2_streams=True,
        dynamic_watchlist_enabled=True,
        dynamic_watchlist_max_pairs=5,
        telegram_bot_token="123:FAKE",
        telegram_chat_id="999",
    )
    db = StateDB(tmp_path / "dyn.db")
    await db.initialize()
    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": brk},
        watchlist=[WatchlistEntry(broker="bybit", instrument=core_inst, timeframe="1h")],
        strategy=_Simple2TFStrategy(),
        risk_manager=RiskManager(RiskConfig.from_settings(settings)),
        state_db=db,
    )
    runner._broker_equities["bybit"] = 65.0

    # Pass 1: Hot-plugs SURGEUSDT & DUMPUSDT alongside COREUSDT + adopts pre-existing open ORPHANUSDT position
    orphan_inst = Instrument(symbol="ORPHANUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    runner._positions["ORPHANUSDT"] = Position(instrument=orphan_inst, quantity=5.0, avg_entry_price=1.5, market_price=1.6)

    rot1 = await runner.refresh_dynamic_watchlist_once()
    assert set(rot1["added"]) == {"SURGEUSDT", "DUMPUSDT", "ORPHANUSDT"}
    assert ("SURGEUSDT", "1h") in brk.subscribed_bars and ("SURGEUSDT", "4h") in brk.subscribed_bars
    assert "SURGEUSDT" in brk.subscribed_ob and "DUMPUSDT" in brk.subscribed_ob
    # CatalystGuard immediately knows about dynamic symbols
    assert runner._catalyst_guard.extract_watchlist_symbols("Bybit will delist SURGEUSDT tomorrow") == ["SURGEUSDT"]

    # Telegram /hot and /radar render the live hot movers cleanly
    tg = TelegramController(settings, runner, post_fn=lambda *a, **kw: {"ok": True})
    hot_reply = await tg.handle_command("/hot")
    assert "SURGE" in hot_reply and "DUMP" in hot_reply
    radar_reply = await tg.handle_command("/radar")
    assert "Hot Movers" in radar_reply

    # Pass 2: Both SURGEUSDT and DUMPUSDT cool off (drop out of tickers), while SURGEUSDT holds an open position!
    runner._positions["SURGEUSDT"] = Position(
        instrument=runner._symbol_to_entry["SURGEUSDT"].instrument,
        quantity=10.0,
        avg_entry_price=2.0,
        market_price=2.3,
    )
    runner._positions.pop("ORPHANUSDT", None)  # ORPHANUSDT is now flat -> eligible to evict
    brk.http.tickers = [_tkr("COREUSDT", turnover_m=50.0, chg_pct=5.0)]

    rot2 = await runner.refresh_dynamic_watchlist_once()
    # DUMPUSDT & ORPHANUSDT are flat -> cleanly evicted & unsubscribed; SURGEUSDT is open -> protected!
    assert set(rot2["evicted"]) == {"DUMPUSDT", "ORPHANUSDT"}
    assert "SURGEUSDT" in rot2["retained"]
    assert "SURGEUSDT" in runner._symbol_to_entry
    assert "DUMPUSDT" not in runner._symbol_to_entry
    assert set(brk.unsubscribed) == {"DUMPUSDT", "ORPHANUSDT"}
    assert runner._streams["bybit"].get_orderbook("DUMPUSDT") is None

    # Pass 3: SURGEUSDT closes flat -> next scan cleanly evicts it too
    runner._positions.pop("SURGEUSDT", None)
    rot3 = await runner.refresh_dynamic_watchlist_once()
    assert rot3["evicted"] == ["SURGEUSDT"]
    assert set(runner._symbol_to_entry.keys()) == {"COREUSDT"}
    await db.close()
