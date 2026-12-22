"""Thorough tests for RiskManager (sizing, leverage caps, daily loss kill switch, idempotency) and StarterDonchianATRStrategy."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from backtest.engine import BacktestConfig, BacktestEngine
from brokers.base import BarCallback, BaseBroker
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    OrderRequest,
    OrderResult,
    OrderStatus,
    OrderType,
    Position,
    Side,
    Signal,
    SignalAction,
)
from risk.manager import RiskConfig, RiskManager
from strategy.starter_momentum import StarterDonchianATRConfig, StarterDonchianATRStrategy


class _KillSwitchMockBroker(BaseBroker):
    """Minimal mock broker recording cancel_all_orders and flatten place_order calls."""

    def __init__(self, positions: list[Position], open_order_count: int = 3) -> None:
        self._positions = list(positions)
        self._open_order_count = open_order_count
        self.cancel_all_called_with: list[Optional[Instrument]] = []
        self.placed_orders: list[OrderRequest] = []

    @property
    def name(self) -> str:
        return "mock_kill_switch"

    @property
    def supported_asset_classes(self) -> frozenset[AssetClass]:
        return frozenset({AssetClass.EQUITY, AssetClass.FUTURE, AssetClass.CRYPTO_PERP})

    async def connect(self) -> None:
        return None

    async def disconnect(self) -> None:
        return None

    async def health_check(self) -> bool:
        return True

    async def fetch_historical_bars(self, instrument, timeframe, start_utc, end_utc) -> list[Bar]:
        return []

    async def subscribe_bars(self, instrument, timeframe, callback: BarCallback) -> None:
        return None

    async def place_order(self, order: OrderRequest) -> OrderResult:
        self.placed_orders.append(order)
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=f"FLAT-{len(self.placed_orders)}",
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            status=OrderStatus.FILLED,
            filled_qty=order.quantity,
            avg_fill_price=100.0,
        )

    async def amend_order(self, broker_order_id, instrument, *, new_price=None, new_quantity=None) -> OrderResult:
        return OrderResult(
            client_order_id=broker_order_id,
            broker_order_id=broker_order_id,
            instrument=instrument,
            side=Side.BUY,
            limit_price=new_price,
            quantity=new_quantity or 0.0,
            status=OrderStatus.SUBMITTED,
        )

    async def subscribe_private_executions(self, callback) -> None:
        return None

    async def cancel_all_orders(self, instrument: Optional[Instrument] = None) -> int:
        self.cancel_all_called_with.append(instrument)
        count = self._open_order_count
        self._open_order_count = 0
        return count

    async def get_positions(self) -> list[Position]:
        return list(self._positions)

    async def get_account_balance(self) -> dict[str, Any]:
        return {"equity": 97_500.0}


def _es() -> Instrument:
    return Instrument(
        symbol="ES",
        exchange="CME",
        currency="USD",
        asset_class=AssetClass.FUTURE,
        tick_size=0.25,
        qty_step=1.0,
        contract_multiplier=50.0,
        expiry="202606",
    )


def _btc() -> Instrument:
    return Instrument(
        symbol="BTCUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.1,
        qty_step=0.001,
        min_qty=0.005,
    )


def _aapl() -> Instrument:
    return Instrument(
        symbol="AAPL",
        exchange="SMART",
        currency="USD",
        asset_class=AssetClass.EQUITY,
        tick_size=0.01,
        qty_step=1.0,
    )


# ---------------------------------------------------------------------------
# Position Sizing & Minimum Tradable Unit
# ---------------------------------------------------------------------------


def test_position_sizing_exact_for_equities_futures_and_crypto() -> None:
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.01,
            max_position_notional_usd=1_000_000.0,
        )
    )

    # Equities: $100k * 1% = $1,000 risk; $4 stop -> 250 shares
    assert rm.calculate_position_size(equity=100_000.0, entry_price=200.0, stop_loss=196.0, instrument=_aapl()) == 250.0

    # Futures (ES, 50x): $100k * 1% = $1,000 risk; 8-point stop = $400/contract -> floor(2.5) = 2 contracts
    assert rm.calculate_position_size(equity=100_000.0, entry_price=5000.0, stop_loss=4992.0, instrument=_es()) == 2.0

    # Crypto (BTC, qty_step=0.001): $10k * 1% = $100 risk; $800 stop -> 0.125 BTC
    assert rm.calculate_position_size(equity=10_000.0, entry_price=60_000.0, stop_loss=59_200.0, instrument=_btc()) == pytest.approx(0.125)

    # Below min tradable unit (ES: 30-pt stop = $1,500/contract > $1,000 risk -> 0 contracts -> rejected)
    assert rm.calculate_position_size(equity=100_000.0, entry_price=5000.0, stop_loss=4970.0, instrument=_es()) == 0.0

    sig = Signal(
        strategy_id="test",
        instrument=_es(),
        action=SignalAction.LONG,
        entry_price=5000.0,
        stop_loss_price=4970.0,
    )
    assert rm.build_order_from_signal(sig, equity=100_000.0, mark_price=5000.0) is None


def test_evaluate_rejects_order_below_min_qty() -> None:
    rm = RiskManager(RiskConfig())
    tiny_btc = OrderRequest(instrument=_btc(), side=Side.BUY, quantity=0.004)  # min_qty=0.005
    decision = rm.evaluate(tiny_btc, equity=50_000.0, open_positions=[], mark_price=60_000.0)
    assert decision.approved is False
    assert "BELOW_MIN_QTY" in decision.reason


# ---------------------------------------------------------------------------
# Exposure & Total Portfolio Leverage Caps
# ---------------------------------------------------------------------------


def test_per_symbol_notional_cap_includes_existing_position() -> None:
    rm = RiskManager(
        RiskConfig(
            max_position_notional_usd=25_000.0,
            max_portfolio_leverage=5.0,
        )
    )
    aapl = _aapl()
    existing = [Position(instrument=aapl, quantity=100.0, avg_entry_price=200.0, market_price=200.0)]  # $20k
    add_on = OrderRequest(instrument=aapl, side=Side.BUY, quantity=50.0)  # +$10k -> $30k > $25k

    decision = rm.evaluate(add_on, equity=100_000.0, open_positions=existing, mark_price=200.0)
    assert decision.approved is False
    assert "MAX_NOTIONAL_EXCEEDED" in decision.reason


def test_total_portfolio_leverage_cap_blocks_excess_leverage() -> None:
    rm = RiskManager(
        RiskConfig(
            max_position_notional_usd=150_000.0,
            max_portfolio_leverage=2.0,  # max $200k gross notional on $100k equity
            max_open_positions=5,
        )
    )
    aapl = _aapl()
    msft = Instrument(symbol="MSFT", exchange="SMART", currency="USD", asset_class=AssetClass.EQUITY)
    existing = [
        Position(instrument=msft, quantity=300.0, avg_entry_price=400.0, market_price=400.0)  # $120k
    ]
    # Proposed $100k AAPL -> total $220k / $100k = 2.2x > 2.0x limit
    order = OrderRequest(instrument=aapl, side=Side.BUY, quantity=500.0)
    decision = rm.evaluate(order, equity=100_000.0, open_positions=existing, mark_price=200.0)
    assert decision.approved is False
    assert "MAX_PORTFOLIO_LEVERAGE_EXCEEDED" in decision.reason

    # Smaller $70k AAPL -> total $190k / $100k = 1.9x <= 2.0x -> approved
    smaller = OrderRequest(instrument=aapl, side=Side.BUY, quantity=350.0)
    decision_ok = rm.evaluate(smaller, equity=100_000.0, open_positions=existing, mark_price=200.0)
    assert decision_ok.approved is True


# ---------------------------------------------------------------------------
# Daily Loss Kill Switch (Realized + Unrealized PnL, Cancel All & Flatten)
# ---------------------------------------------------------------------------


async def test_daily_loss_kill_switch_cancels_orders_and_flattens_positions() -> None:
    rm = RiskManager(RiskConfig(max_daily_loss_pct=0.02))  # 2% daily loss cap
    t0 = datetime(2026, 4, 1, 14, 0, tzinfo=timezone.utc)

    # Realized -$1,200 + Unrealized -$900 = -$2,100 on $100k -> 2.1% >= 2.0% -> trips kill switch!
    tripped = rm.update_daily_pnl(
        daily_start_equity=100_000.0,
        realized_pnl=-1_200.0,
        unrealized_pnl=-900.0,
        now=t0,
    )
    assert tripped is True
    assert rm.kill_switch_active is True
    assert rm.daily_total_pnl == pytest.approx(-2_100.0)

    # New entry must be rejected
    new_entry = OrderRequest(instrument=_aapl(), side=Side.BUY, quantity=10.0, timestamp=t0)
    dec = rm.evaluate(new_entry, equity=97_900.0, open_positions=[], mark_price=200.0, now=t0)
    assert dec.approved is False
    assert "KILL_SWITCH_ACTIVE" in dec.reason

    # Enforce kill switch on broker -> cancels all open orders and flattens both long & short positions
    open_positions = [
        Position(instrument=_aapl(), quantity=50.0, avg_entry_price=200.0),
        Position(instrument=_es(), quantity=-2.0, avg_entry_price=5000.0),
    ]
    broker = _KillSwitchMockBroker(positions=open_positions, open_order_count=4)
    outcome = await rm.enforce_kill_switch(broker, now=t0)

    assert outcome["kill_switch_active"] is True
    assert outcome["cancelled_orders"] == 4
    assert broker.cancel_all_called_with == [None]
    assert len(broker.placed_orders) == 2

    by_symbol = {o.instrument.symbol: o for o in broker.placed_orders}
    assert by_symbol["AAPL"].side == Side.SELL
    assert by_symbol["AAPL"].quantity == 50.0
    assert by_symbol["AAPL"].reduce_only is True

    assert by_symbol["ES"].side == Side.BUY
    assert by_symbol["ES"].quantity == 2.0
    assert by_symbol["ES"].reduce_only is True


# ---------------------------------------------------------------------------
# Idempotency Guard (Same Bar Timestamp & Cooldown Window)
# ---------------------------------------------------------------------------


def test_idempotency_guard_blocks_duplicate_same_bar_timestamp_even_with_zero_window() -> None:
    rm = RiskManager(RiskConfig(duplicate_order_window_seconds=0))
    bar_ts = datetime(2026, 4, 1, 15, 0, tzinfo=timezone.utc)

    o1 = OrderRequest(instrument=_aapl(), side=Side.BUY, quantity=10.0, timestamp=bar_ts)
    assert rm.evaluate(o1, equity=100_000.0, open_positions=[], mark_price=200.0).approved is True

    # Different client_order_id and even different qty, but same symbol/side/bar_ts -> BLOCKED
    o2 = OrderRequest(instrument=_aapl(), side=Side.BUY, quantity=15.0, timestamp=bar_ts)
    dec2 = rm.evaluate(o2, equity=100_000.0, open_positions=[], mark_price=200.0)
    assert dec2.approved is False
    assert "DUPLICATE_BAR_SIGNAL" in dec2.reason

    # Next bar timestamp -> ALLOWED
    o3 = OrderRequest(
        instrument=_aapl(),
        side=Side.BUY,
        quantity=10.0,
        timestamp=bar_ts + timedelta(hours=1),
    )
    assert rm.evaluate(o3, equity=100_000.0, open_positions=[], mark_price=200.0).approved is True


# ---------------------------------------------------------------------------
# StarterDonchianATRStrategy End-to-End Verification
# ---------------------------------------------------------------------------


def test_starter_donchian_atr_strategy_breakout_and_trailing_stop_exit() -> None:
    n = 90
    timestamps = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    # Flat base -> strong breakout rally -> sharp drop to trigger ATR trailing stop
    base = np.full(30, 100.0)
    rally = np.linspace(100.5, 130.0, 35)
    pullback = np.linspace(129.0, 110.0, n - 65)
    closes = np.concatenate([base, rally, pullback])
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": closes - 0.1,
            "high": closes + 0.3,
            "low": closes - 0.3,
            "close": closes,
            "volume": np.full(n, 2000.0),
        }
    )

    strat = StarterDonchianATRStrategy(
        StarterDonchianATRConfig(
            timeframe="1h",
            entry_lookback=15,
            atr_period=10,
            atr_stop_multiplier=2.0,
            target_risk_pct=0.01,
        )
    )
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.01,
            max_position_notional_usd=50_000.0,
            max_portfolio_leverage=2.0,
            max_daily_loss_pct=0.10,
            duplicate_order_window_seconds=0,
        )
    )
    engine = BacktestEngine(strat, rm, BacktestConfig(initial_capital=100_000.0))
    res = engine.run(_aapl(), df)

    assert res.trade_count >= 1
    assert res.trades[0].side == Side.BUY
    assert res.trades[0].exit_price > res.trades[0].entry_price


def test_vol_target_upscale_never_exceeds_effective_max_position_notional() -> None:
    """Regression: size_multiplier > 1.0 (low-vol TRX) must never breach 90% equity cap in evaluate()."""
    trx = Instrument(
        symbol="TRXUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.0001,
        qty_step=1.0,
        min_qty=1.0,
    )
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.045,
            max_position_equity_pct=0.90,
            max_portfolio_leverage=3.0,
            duplicate_order_window_seconds=0,
        )
    )
    qty = rm.calculate_position_size(
        equity=19.10,
        entry_price=0.2810,
        stop_loss=0.2780,
        instrument=trx,
        risk_per_trade_pct=0.03081,
        size_multiplier=1.6,
    )
    assert qty > 0
    order = OrderRequest(
        instrument=trx,
        side=Side.BUY,
        quantity=qty,
        timestamp=datetime(2026, 12, 17, 16, 0, tzinfo=timezone.utc),
    )
    dec = rm.evaluate(order, equity=19.10, open_positions=[], mark_price=0.2810)
    assert dec.approved is True, dec.reason


def test_blown_out_capitulation_stop_and_min_lot_risk_override_blocked() -> None:
    init_inst = Instrument(
        symbol="INITUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=1e-5,
        qty_step=1.0,
        min_qty=1.0,
    )
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.03,
            max_position_equity_pct=0.90,
            max_portfolio_leverage=3.0,
            duplicate_order_window_seconds=0,
        )
    )
    # Exact live INITUSDT capitulation crash case: entry=0.1294, stop=0.19983 (+54.4% stop distance > 30% cap)
    assert rm.calculate_position_size(
        equity=68.19,
        entry_price=0.1294,
        stop_loss=0.19983,
        instrument=init_inst,
    ) == 0.0

    bad_order = OrderRequest(
        instrument=init_inst,
        side=Side.SELL,
        quantity=43.0,
        stop_loss=0.19983,
        timestamp=datetime(2026, 12, 22, 6, 0, tzinfo=timezone.utc),
    )
    dec = rm.evaluate(bad_order, equity=68.19, open_positions=[], mark_price=0.12529)
    assert dec.approved is False
    assert "BLOWN_OUT_STOP" in dec.reason
