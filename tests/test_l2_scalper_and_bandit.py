"""Unit tests for L2MakerScalperStrategy (5m maker-only scalper) and AdaptiveBanditAllocator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from backtest.engine import BacktestConfig, BacktestEngine
from core.models import (
    AssetClass,
    Instrument,
    MicrostructureState,
    OrderBookLevel,
    OrderBookSnapshot,
    Position,
    Side,
    SignalAction,
    TradeTick,
)
from risk.manager import RiskConfig, RiskManager
from strategy.adaptive_bandit import AdaptiveBanditAllocator, AdaptiveBanditConfig
from strategy.l2_scalper import L2MakerScalperConfig, L2MakerScalperStrategy
from strategy.regime_allocator import MarketRegime


def _uptrend_df(n: int = 40) -> pd.DataFrame:
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return pd.DataFrame(
        [
            {
                "timestamp": t0 + timedelta(minutes=5 * i),
                "open": 100.0 + i * 0.1,
                "high": 100.2 + i * 0.1,
                "low": 99.9 + i * 0.1,
                "close": 100.1 + i * 0.1,
                "volume": 500.0,
            }
            for i in range(n)
        ]
    )


def test_l2_maker_scalper_respects_lead_lag_toxicity_and_emits_asymmetric_tp_sl() -> None:
    inst = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
    strat = L2MakerScalperStrategy(L2MakerScalperConfig(entry_timeframe="5m", trend_timeframe="15m", obi_threshold=0.30, min_lead_lag_bps=3.0, tp_pct=0.007, sl_pct=0.0035))
    df = _uptrend_df(40)
    ts = df["timestamp"].iloc[-1].to_pydatetime()

    # 1. Blocked if toxicity >= max_entry_toxicity
    toxic_state = MicrostructureState(symbol="SOLUSDT", timestamp_utc=ts, obi=0.55, cvd=100.0, toxicity_score=0.80, lead_lag_dislocation_bps=5.0)
    assert strat.on_microstructure(inst, toxic_state, {"5m": df}, None) is None

    # 2. Blocked if Binance lead-lag disagrees (external venue moving down while trying to long)
    bad_ll = MicrostructureState(symbol="SOLUSDT", timestamp_utc=ts, obi=0.55, cvd=100.0, toxicity_score=0.30, lead_lag_dislocation_bps=-4.0)
    assert strat.on_microstructure(inst, bad_ll, {"5m": df}, None) is None

    # 3. Approved when HTF uptrend + strong OBI + positive CVD + positive Binance lead-lag
    good_state = MicrostructureState(symbol="SOLUSDT", timestamp_utc=ts, obi=0.55, cvd=100.0, toxicity_score=0.35, lead_lag_dislocation_bps=4.5)
    sig = strat.on_microstructure(inst, good_state, {"5m": df}, None)
    assert sig is not None
    assert sig.action == SignalAction.LONG
    assert sig.metadata.get("maker_only") is True
    assert sig.take_profit == pytest.approx(sig.entry_price * 1.007)
    assert sig.stop_loss_price == pytest.approx(sig.entry_price * (1.0 - 0.0035))

    # 4. Open long holds against weak/early OBI noise, then exits on strong flip after min_hold_seconds
    open_pos = Position(
        instrument=inst,
        quantity=1.0,
        avg_entry_price=sig.entry_price,
        market_price=sig.entry_price,
        updated_at=ts - timedelta(seconds=180),
    )
    weak_flip = MicrostructureState(symbol="SOLUSDT", timestamp_utc=ts, obi=-0.40, cvd=-50.0, toxicity_score=0.40)
    assert strat.on_microstructure(inst, weak_flip, {"5m": df}, open_pos) is None
    flip_state = MicrostructureState(symbol="SOLUSDT", timestamp_utc=ts, obi=-0.50, cvd=-50.0, toxicity_score=0.40)
    exit_sig = strat.on_microstructure(inst, flip_state, {"5m": df}, open_pos)
    assert exit_sig is not None and exit_sig.action == SignalAction.FLAT


def test_l2_maker_scalper_runs_in_l2_replay_engine() -> None:
    inst = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
    strat = L2MakerScalperStrategy(L2MakerScalperConfig(entry_timeframe="5m", trend_timeframe="15m", obi_threshold=0.25))
    rm = RiskManager(RiskConfig(max_risk_per_trade_pct=0.02, max_position_notional_usd=20_000.0))
    engine = BacktestEngine(strat, rm, BacktestConfig(initial_capital=10_000.0))
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    snaps = [
        OrderBookSnapshot(
            symbol="SOLUSDT",
            timestamp_utc=t0 + timedelta(minutes=5 * i),
            update_id=i + 1,
            bids=(OrderBookLevel(100.0 + i * 0.05, 30.0 if i < 28 else 5.0),),
            asks=(OrderBookLevel(100.05 + i * 0.05, 5.0 if i < 28 else 30.0),),
        )
        for i in range(40)
    ]
    ticks = [
        TradeTick(symbol="SOLUSDT", timestamp_utc=t0 + timedelta(minutes=5 * i), price=100.02 + i * 0.05, size=3.0, side=Side.BUY if i < 28 else Side.SELL)
        for i in range(40)
    ]
    res = engine.run_l2_replay(inst, snaps, ticks=ticks)
    assert res.final_equity > 0.0
    assert len(res.equity_curve) == 40


def test_adaptive_bandit_shifts_weights_toward_winners_within_bounds() -> None:
    bandit = AdaptiveBanditAllocator(AdaptiveBanditConfig(min_weight=0.05, max_weight=0.70))
    init_w = bandit.get_weights(MarketRegime.MEAN_REVERTING_CHOP)
    assert sum(init_w.values()) == pytest.approx(1.0, abs=1e-3)

    # Simulate l2_scalper winning repeatedly while trend takes small losses
    for _ in range(8):
        bandit.record_trade_outcome("l2_scalper", +2.0)
        bandit.record_trade_outcome("trend", -1.0)

    updated_w = bandit.get_weights(MarketRegime.MEAN_REVERTING_CHOP)
    assert updated_w["l2_scalper"] > init_w["l2_scalper"]
    assert updated_w["l2_scalper"] > updated_w["trend"]
    assert all(0.04 <= v <= 0.71 for v in updated_w.values())
    assert sum(updated_w.values()) == pytest.approx(1.0, abs=1e-3)
