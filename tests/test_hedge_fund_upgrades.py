"""Unit tests for institutional hedge-fund upgrades:
1. Dynamic server-side trailing stop & breakeven ratchet (strictly monotonic, never widens).
2. Equity-curve soft drawdown throttle with hysteresis.
3. Live rolling correlation scaling & directional concentration cap.
4. Pre-trade microstructure gate (bid-ask spread & adverse 8h funding rate).
5. Live multi-sleeve SupertrendEnsembleStrategy & external dead-man's-switch heartbeat ping.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from config.settings import Settings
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
from execution.runner import LiveRunner, WatchlistEntry
from execution.state_db import StateDB
from execution.trailing_stop import TrailingStopConfig, TrailingStopManager
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
from strategy.crypto_algos import SupertrendEnsembleConfig, SupertrendEnsembleStrategy


def _perp(symbol: str = "SOLUSDT", tick: float = 0.01, step: float = 0.1) -> Instrument:
    return Instrument(
        symbol=symbol,
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=tick,
        qty_step=step,
        min_qty=step,
    )


def _bars_df(closes: list[float], spread: float = 1.0) -> pd.DataFrame:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i, c in enumerate(closes):
        rows.append(
            {
                "timestamp": base + timedelta(hours=i),
                "open": c,
                "high": c + spread,
                "low": max(0.01, c - spread),
                "close": c,
                "volume": 1000.0,
            }
        )
    return pd.DataFrame(rows)


def test_trailing_stop_long_breakeven_and_never_widens() -> None:
    inst = _perp("SOLUSDT", tick=0.01)
    mgr = TrailingStopManager(
        TrailingStopConfig(
            enabled=True,
            breakeven_r_multiple=1.5,
            breakeven_buffer_pct=0.001,
            atr_period=5,
            atr_trail_multiplier=2.0,
            min_step_improvement_pct=0.001,
        )
    )
    # Entry at 100, initial SL at 96 (R = 4). Price rises to 107 (+1.75R) -> should ratchet to >= 100.10
    pos = Position(
        instrument=inst,
        quantity=1.0,
        avg_entry_price=100.0,
        market_price=107.0,
        stop_loss=96.0,
    )
    df_up = _bars_df([100, 101, 102, 103, 104, 105, 106, 107], spread=1.0)
    new_sl, reason = mgr.compute_new_stop(pos, df_up)
    assert new_sl is not None
    assert new_sl >= 100.10
    assert "BREAKEVEN" in reason or "ATR_TRAIL" in reason

    # Now price pulls back to 104 -> SL must NEVER widen below the tightened stop
    pos.stop_loss = new_sl
    df_pullback = _bars_df([100, 101, 102, 103, 104, 105, 106, 104], spread=1.0)
    wider_sl, _ = mgr.compute_new_stop(pos, df_pullback)
    assert wider_sl is None


def test_trailing_stop_never_chokes_structural_stop_before_breakeven_r() -> None:
    inst = _perp("MNTUSDT", tick=0.0001)
    mgr = TrailingStopManager(
        TrailingStopConfig(
            enabled=True,
            breakeven_r_multiple=1.5,
            atr_trail_start_r=2.5,
            atr_trail_multiplier=2.5,
            atr_period=5,
        )
    )
    # Exact MNTUSDT SHORT scenario: Entry=0.1863, structural SL=0.1919 (1R=0.0056)
    pos = Position(instrument=inst, quantity=-54.0, avg_entry_price=0.1863, market_price=0.1865, stop_loss=0.1919)
    df_flat = _bars_df([0.1863, 0.1864, 0.1862, 0.1865, 0.1864, 0.1865], spread=0.0005)
    # At 0R / slightly underwater, must NEVER tighten SL from 0.1919 -> 0.1900!
    sl_early, _ = mgr.compute_new_stop(pos, df_flat, live_mark_price=0.1866)
    assert sl_early is None

    # At +1.6R (0.1773), locks breakeven (+fee buffer) without choking with tight ATR
    sl_be, reason_be = mgr.compute_new_stop(pos, df_flat, live_mark_price=0.1773)
    assert sl_be is not None and sl_be < 0.1863
    assert "BREAKEVEN" in reason_be


def test_trailing_stop_short_ratchets_down_only() -> None:
    inst = _perp("XRPUSDT", tick=0.0001)
    mgr = TrailingStopManager(
        TrailingStopConfig(
            enabled=True,
            breakeven_r_multiple=1.5,
            breakeven_buffer_pct=0.001,
            atr_period=5,
            atr_trail_multiplier=2.0,
            min_step_improvement_pct=0.001,
        )
    )
    # Short entry at 1.0000, initial SL at 1.0400 (R = 0.04). Price drops to 0.9200 (+2.0R)
    pos = Position(
        instrument=inst,
        quantity=-50.0,
        avg_entry_price=1.0000,
        market_price=0.9200,
        stop_loss=1.0400,
    )
    df_down = _bars_df([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.92], spread=0.005)
    new_sl, _ = mgr.compute_new_stop(pos, df_down)
    assert new_sl is not None
    assert new_sl < 1.0000
    assert new_sl > 0.9200


def test_equity_curve_soft_drawdown_throttle_and_recovery() -> None:
    inst = _perp("SOLUSDT", tick=0.01, step=0.01)
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.05,
            max_position_notional_usd=10_000.0,
            max_daily_drawdown_pct=0.20,
            soft_drawdown_throttle_pct=0.08,
            throttle_scale=0.5,
        )
    )
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    rm.update_equity(1000.0, now=t0)
    assert not rm.throttle_active
    full_qty = rm.calculate_position_size(equity=1000.0, entry_price=100.0, stop_loss=95.0, instrument=inst)

    # Drop 9% from peak (910) -> soft throttle activates (50% sizing)
    rm.update_equity(910.0, now=t0 + timedelta(days=1))
    assert rm.throttle_active
    assert rm.current_risk_scale == pytest.approx(0.5)
    throttled_qty = rm.calculate_position_size(equity=1000.0, entry_price=100.0, stop_loss=95.0, instrument=inst)
    assert throttled_qty == pytest.approx(full_qty * 0.5)

    # Recover to 970 (3% below peak <= 4% hysteresis threshold) -> throttle releases
    rm.update_equity(970.0, now=t0 + timedelta(days=2))
    assert not rm.throttle_active
    assert rm.current_risk_scale == pytest.approx(1.0)


def test_live_correlation_scaling_and_directional_cap() -> None:
    rm = RiskManager(
        RiskConfig(
            max_open_positions=3,
            max_correlation=0.75,
            correlation_scale=0.5,
            max_same_direction_positions=2,
        )
    )
    rng = np.random.default_rng(42)
    base_rets = pd.Series(rng.normal(0.0, 0.01, 40))
    corr_rets = base_rets * 0.95 + pd.Series(rng.normal(0.0, 0.001, 40))

    open_pos = [
        Position(instrument=_perp("SOLUSDT"), quantity=-1.0, avg_entry_price=100.0, market_price=100.0),
        Position(instrument=_perp("XRPUSDT"), quantity=-50.0, avg_entry_price=1.0, market_price=1.0),
    ]

    # High correlation with same-direction short -> scaled to 0.5x
    scale, max_corr = rm.compute_correlation_scale(
        candidate_returns=corr_rets,
        open_returns={"SOLUSDT": base_rets},
        candidate_side=Side.SELL,
        open_positions=open_pos,
    )
    assert max_corr > 0.90
    assert scale == pytest.approx(0.5)

    # Opposite direction (LONG against SHORT) -> no correlation penalty
    opp_scale, _ = rm.compute_correlation_scale(
        candidate_returns=corr_rets,
        open_returns={"SOLUSDT": base_rets},
        candidate_side=Side.BUY,
        open_positions=open_pos,
    )
    assert opp_scale == pytest.approx(1.0)

    # Directional concentration cap: 2 shorts already open, 3rd short rejected
    third_short = OrderRequest(
        instrument=_perp("UNIUSDT"),
        side=Side.SELL,
        order_type=OrderType.MARKET,
        quantity=1.0,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    dec = rm.evaluate(third_short, equity=1000.0, open_positions=open_pos, mark_price=5.0)
    assert not dec.approved
    assert "MAX_SAME_DIRECTION_POSITIONS" in dec.reason


def test_microstructure_gate_blocks_wide_spread_and_adverse_funding() -> None:
    rm = RiskManager(
        RiskConfig(
            max_spread_bps=25.0,
            max_adverse_funding_rate=0.0005,
        )
    )
    ok_spread, _ = rm.check_microstructure(side=Side.BUY, spread_bps=5.0, funding_rate=0.0001)
    assert ok_spread

    bad_spread, reason = rm.check_microstructure(side=Side.BUY, spread_bps=40.0, funding_rate=0.0001)
    assert not bad_spread and "WIDE_SPREAD" in reason

    # Long paying +0.08%/8h -> blocked
    bad_fund_long, reason = rm.check_microstructure(side=Side.BUY, spread_bps=5.0, funding_rate=0.0008)
    assert not bad_fund_long and "ADVERSE_FUNDING" in reason

    # Short earning +0.08%/8h -> allowed!
    good_fund_short, _ = rm.check_microstructure(side=Side.SELL, spread_bps=5.0, funding_rate=0.0008)
    assert good_fund_short

    # Short paying -0.08%/8h -> blocked
    bad_fund_short, reason = rm.check_microstructure(side=Side.SELL, spread_bps=5.0, funding_rate=-0.0008)
    assert not bad_fund_short and "ADVERSE_FUNDING" in reason


def test_supertrend_ensemble_strategy_runs_cleanly() -> None:
    strat = SupertrendEnsembleStrategy(SupertrendEnsembleConfig(entry_timeframe="1h", trend_timeframe="4h"))
    inst = _perp("SOLUSDT")
    closes = [100.0 + i * 0.5 for i in range(120)]
    df = _bars_df(closes, spread=0.5)
    # Should execute cleanly without raising
    sig = strat.on_bars(inst, {"1h": df}, None)
    assert sig is None or sig.action in {SignalAction.LONG, SignalAction.SHORT, SignalAction.FLAT}


class _HedgeMockBroker:
    name = "bybit"
    supported_asset_classes = frozenset({AssetClass.CRYPTO_PERP})

    def __init__(self) -> None:
        self.sl_updates: list[tuple[str, float]] = []
        self.placed_orders: list[OrderRequest] = []
        self.snapshot: dict[str, float] = {"bid": 100.0, "ask": 100.02, "spread_bps": 2.0, "funding_rate": 0.0001}

    async def connect(self) -> None:
        pass

    async def disconnect(self) -> None:
        pass

    async def health_check(self) -> bool:
        return True

    async def fetch_historical_bars(self, *args: Any, **kwargs: Any) -> list[Bar]:
        return []

    async def subscribe_bars(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def get_positions(self) -> list[Position]:
        return []

    async def get_account_balance(self) -> dict[str, Any]:
        return {"equity": 1000.0}

    async def cancel_all_orders(self, instrument: Any = None) -> int:
        return 0

    async def get_market_snapshot(self, instrument: Instrument) -> dict[str, float]:
        return dict(self.snapshot)

    async def modify_position_sl(self, instrument: Instrument, stop_loss: float) -> bool:
        self.sl_updates.append((instrument.symbol, stop_loss))
        return True

    async def place_order(self, order: OrderRequest) -> OrderResult:
        self.placed_orders.append(order)
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id="mock-1",
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            status=OrderStatus.FILLED,
            filled_qty=order.quantity,
            avg_fill_price=100.0,
            timestamp=order.timestamp,
        )


class _AlwaysLongStrategy(BaseStrategy):
    @property
    def strategy_id(self) -> str:
        return "always_long"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h",)

    @property
    def lookback_bars(self) -> int:
        return 5

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        if current_position is not None and not current_position.is_flat:
            return None
        df = bars_by_tf["1h"]
        return Signal(
            strategy_id=self.strategy_id,
            instrument=instrument,
            action=SignalAction.LONG,
            timestamp=df["timestamp"].iloc[-1].to_pydatetime(),
            entry_price=float(df["close"].iloc[-1]),
            stop_loss_price=float(df["close"].iloc[-1]) * 0.96,
        )


@pytest.mark.asyncio
async def test_runner_ratchets_sl_and_enforces_microstructure_gate(tmp_path: Path) -> None:
    inst = _perp("SOLUSDT", tick=0.01, step=0.1)
    broker = _HedgeMockBroker()
    settings = Settings(
        _env_file=None,
        execution_sqlite_path=tmp_path / "trades.db",
        trailing_stop_enabled=True,
        risk_max_spread_bps=25.0,
    )
    db = StateDB(tmp_path / "trades.db")
    await db.initialize()

    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": broker},
        watchlist=[WatchlistEntry(broker="bybit", instrument=inst, timeframe="1h")],
        strategy=_AlwaysLongStrategy(),
        risk_manager=RiskManager(RiskConfig.from_settings(settings)),
        state_db=db,
    )

    # 1. Wide spread blocks new entry
    broker.snapshot["spread_bps"] = 60.0
    df = _bars_df([100.0 + i * 0.4 for i in range(20)], spread=0.5)
    last_close = float(df["close"].iloc[-1])
    bar = Bar(
        timestamp=df["timestamp"].iloc[-1].to_pydatetime(),
        open=last_close,
        high=last_close + 0.5,
        low=last_close - 0.5,
        close=last_close,
        volume=1000,
        instrument=inst,
        timeframe="1h",
    )
    res = await runner.handle_bar(bar, df)
    assert res is None
    assert len(broker.placed_orders) == 0

    # 2. Existing long position in profit triggers server-side SL ratchet
    runner._positions["SOLUSDT"] = Position(
        instrument=inst,
        quantity=1.0,
        avg_entry_price=100.0,
        market_price=107.0,
        stop_loss=96.0,
    )
    await runner.handle_bar(bar, df)
    assert len(broker.sl_updates) == 1
    assert broker.sl_updates[0][0] == "SOLUSDT"
    assert broker.sl_updates[0][1] > 96.0
