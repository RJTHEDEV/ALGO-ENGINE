"""Tests for Frontier 3: Dynamic BTCUSDT Crash-Beta Overlay Hedge."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.models import AssetClass, Instrument, Position, Side
from risk.beta_hedge import BetaHedgeConfig, PortfolioBetaHedger, estimate_asset_betas
from risk.manager import RiskConfig, RiskManager

NOW = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)


def _inst(sym: str) -> Instrument:
    return Instrument(
        symbol=sym,
        exchange="BYBIT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.0001,
        qty_step=0.1,
        min_qty=0.1,
    )


def _pos(sym: str, qty: float, px: float) -> Position:
    return Position(instrument=_inst(sym), quantity=qty, avg_entry_price=px, market_price=px, updated_at=NOW)


def _rm() -> RiskManager:
    return RiskManager(
        RiskConfig(
            max_open_positions=3,
            max_position_equity_pct=0.90,
            max_portfolio_leverage=3.0,
            max_daily_drawdown_pct=0.10,
            duplicate_order_window_seconds=0,
        )
    )


def test_estimate_asset_betas_recovers_known_beta() -> None:
    rng = np.random.default_rng(3)
    n = 120
    mkt = rng.normal(0, 0.01, n)
    alt = 1.6 * mkt + rng.normal(0, 0.002, n)
    ts = [NOW - timedelta(hours=n - i) for i in range(n)]
    btc = pd.DataFrame({"timestamp": ts, "close": 40_000 * np.cumprod(1 + mkt)})
    sol = pd.DataFrame({"timestamp": ts, "close": 100 * np.cumprod(1 + alt)})
    betas = estimate_asset_betas({"BTCUSDT": btc, "SOLUSDT": sol}, lookback=100)
    assert betas["BTCUSDT"] == 1.0
    assert 1.45 < betas["SOLUSDT"] < 1.75


def test_hedge_disabled_by_default_never_emits_orders() -> None:
    hedger = PortfolioBetaHedger(_rm())
    order, decision, snap = hedger.evaluate_hedge(
        equity=100.0,
        open_positions=[_pos("SOLUSDT", 0.8, 100.0)],
        hedge_mark_price=45_000.0,
        dvol_regime="TAIL_STRESS",
        now=NOW,
    )
    assert order is None and decision is None
    assert snap.stress_active and snap.unhedged_beta_usd > 0


def test_tail_stress_opens_short_btc_hedge_then_unwinds_on_calm() -> None:
    rm = _rm()
    hedger = PortfolioBetaHedger(rm, BetaHedgeConfig(enabled=True, hedge_ratio=0.70))
    # Three full slots of net-long altcoin exposure ($300 notional on $1,000 equity)
    longs = [_pos("SOLUSDT", 1.0, 100.0), _pos("UNIUSDT", 10.0, 10.0), _pos("TRXUSDT", 400.0, 0.25)]

    # CALM regime: no hedge
    order, _, snap = hedger.evaluate_hedge(
        equity=1_000.0, open_positions=longs, hedge_mark_price=45_000.0, dvol_regime="CALM", now=NOW
    )
    assert order is None and not snap.stress_active

    # TAIL_STRESS: short BTCUSDT hedge allowed as overlay even with 3/3 slots used, gated by RiskManager
    order, decision, snap = hedger.evaluate_hedge(
        equity=1_000.0, open_positions=longs, hedge_mark_price=45_000.0, dvol_regime="TAIL_STRESS", now=NOW
    )
    assert decision is not None and decision.approved, decision
    assert order is not None
    assert order.side == Side.SELL and not order.reduce_only
    assert order.strategy_id == "risk_beta_hedge"
    assert order.stop_loss is not None and order.stop_loss > 45_000.0
    hedge_usd = order.quantity * 45_000.0
    assert 0.5 * 0.70 * 300.0 < hedge_usd <= 0.70 * 300.0 * 1.15 * 1.05
    assert snap.hedge_active

    # Simulate filled hedge, then DVOL normalizes -> reduce-only unwind BUY
    btc_inst = hedger.hedge_instrument
    hedge_pos = Position(instrument=btc_inst, quantity=-order.quantity, avg_entry_price=45_000.0, market_price=44_000.0, updated_at=NOW)
    unwind, u_dec, _ = hedger.evaluate_hedge(
        equity=1_000.0,
        open_positions=longs + [hedge_pos],
        hedge_mark_price=44_000.0,
        dvol_regime="ELEVATED",
        now=NOW + timedelta(hours=2),
    )
    assert u_dec is not None and u_dec.approved
    assert unwind is not None and unwind.reduce_only and unwind.side == Side.BUY
    assert abs(unwind.quantity - order.quantity) < 1e-9


def test_same_direction_hedge_not_granted_overlay_slot() -> None:
    """A BUY BTCUSDT 'hedge' on a net-long book is NOT a hedge and must hit MAX_OPEN_POSITIONS."""
    from core.models import OrderRequest, OrderType

    rm = _rm()
    longs = [_pos("SOLUSDT", 1.0, 100.0), _pos("UNIUSDT", 10.0, 10.0), _pos("TRXUSDT", 400.0, 0.25)]
    bad = OrderRequest(
        instrument=PortfolioBetaHedger(rm).hedge_instrument,
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=0.002,
        strategy_id="risk_beta_hedge",
        timestamp=NOW,
    )
    dec = rm.evaluate(bad, equity=1_000.0, open_positions=longs, mark_price=45_000.0, now=NOW)
    assert not dec.approved and "MAX_OPEN_POSITIONS" in dec.reason
