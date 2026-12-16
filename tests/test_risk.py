"""Tests for RiskManager sizing, daily drawdown kill switch, and duplicate order guard."""

from datetime import datetime, timedelta, timezone

from core.models import AssetClass, Instrument, OrderRequest, Position, Side
from risk.manager import RiskConfig, RiskManager


def _aapl() -> Instrument:
    return Instrument(
        symbol="AAPL",
        exchange="SMART",
        currency="USD",
        asset_class=AssetClass.EQUITY,
        tick_size=0.01,
        qty_step=1.0,
    )


def _btc() -> Instrument:
    return Instrument(
        symbol="BTCUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.1,
        qty_step=0.001,
    )


def test_position_sizing_uses_stop_distance_and_notional_cap() -> None:
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.01,
            max_position_notional_usd=20_000.0,
        )
    )
    aapl = _aapl()
    qty_capped = rm.calculate_position_size(
        equity=100_000.0,
        entry_price=150.0,
        stop_loss=145.0,
        instrument=aapl,
    )
    assert qty_capped == 133.0

    qty_risk = rm.calculate_position_size(
        equity=100_000.0,
        entry_price=150.0,
        stop_loss=130.0,
        instrument=aapl,
    )
    assert qty_risk == 50.0


def test_daily_drawdown_kill_switch_blocks_entries_but_allows_exits() -> None:
    rm = RiskManager(RiskConfig(max_daily_drawdown_pct=0.03))
    t0 = datetime(2026, 2, 1, 14, 0, tzinfo=timezone.utc)
    assert rm.update_equity(100_000.0, now=t0) is False
    assert rm.update_equity(96_500.0, now=t0 + timedelta(minutes=5)) is True
    assert rm.kill_switch_active is True

    btc = _btc()
    entry = OrderRequest(
        instrument=btc,
        side=Side.BUY,
        quantity=0.1,
        reduce_only=False,
        timestamp=t0 + timedelta(minutes=6),
    )
    decision_entry = rm.evaluate(entry, equity=96_500.0, open_positions=[], mark_price=50_000.0)
    assert decision_entry.approved is False
    assert "KILL_SWITCH_ACTIVE" in decision_entry.reason

    exit_order = OrderRequest(
        instrument=btc,
        side=Side.SELL,
        quantity=0.1,
        reduce_only=True,
        timestamp=t0 + timedelta(minutes=6),
    )
    decision_exit = rm.evaluate(exit_order, equity=96_500.0, open_positions=[], mark_price=50_000.0)
    assert decision_exit.approved is True

    next_day = t0 + timedelta(days=1)
    assert rm.update_equity(96_500.0, now=next_day) is False
    assert rm.kill_switch_active is False


def test_duplicate_order_guard_blocks_within_window_and_allows_after() -> None:
    rm = RiskManager(RiskConfig(duplicate_order_window_seconds=30))
    t0 = datetime(2026, 2, 1, 15, 0, tzinfo=timezone.utc)
    aapl = _aapl()

    o1 = OrderRequest(instrument=aapl, side=Side.BUY, quantity=10.0, timestamp=t0)
    assert rm.evaluate(o1, equity=100_000.0, open_positions=[], mark_price=150.0).approved is True

    o2 = OrderRequest(instrument=aapl, side=Side.BUY, quantity=10.0, timestamp=t0 + timedelta(seconds=10))
    dec2 = rm.evaluate(o2, equity=100_000.0, open_positions=[], mark_price=150.0)
    assert dec2.approved is False
    assert "DUPLICATE_ORDER_WINDOW" in dec2.reason

    o3 = OrderRequest(instrument=aapl, side=Side.BUY, quantity=10.0, timestamp=t0 + timedelta(seconds=35))
    assert rm.evaluate(o3, equity=100_000.0, open_positions=[], mark_price=150.0).approved is True


def test_max_open_positions_enforced() -> None:
    rm = RiskManager(RiskConfig(max_open_positions=1))
    msft = Instrument(symbol="MSFT", exchange="SMART", currency="USD", asset_class=AssetClass.EQUITY)
    existing = [Position(instrument=msft, quantity=10.0, avg_entry_price=400.0)]
    new_order = OrderRequest(instrument=_aapl(), side=Side.BUY, quantity=10.0)
    decision = rm.evaluate(new_order, equity=100_000.0, open_positions=existing, mark_price=150.0)
    assert decision.approved is False
    assert "MAX_OPEN_POSITIONS" in decision.reason
