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


def test_champion_v2_subsecond_on_l2_tick_and_shadow_arena_asymmetric_fees() -> None:
    from execution.shadow_arena import ShadowArena
    from strategy.registry import build_strategy

    inst = Instrument(
        symbol="SOLUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.01,
        qty_step=0.1,
    )
    strat = build_strategy("scalper_v2", "5m")
    assert isinstance(strat, L2MakerScalperStrategy)
    assert strat.supports_l2_tick is True

    # Seed strong 15m uptrend (EMA8 > EMA21 by > 15 bps) on a Wednesday (weekday)
    wed_t0 = datetime(2026, 12, 23, 14, 0, tzinfo=timezone.utc)
    up_df = pd.DataFrame(
        [
            {
                "timestamp": wed_t0 + timedelta(minutes=15 * i),
                "open": 100.0 + i * 0.25,
                "high": 100.3 + i * 0.25,
                "low": 99.9 + i * 0.25,
                "close": 100.2 + i * 0.25,
                "volume": 1000.0,
            }
            for i in range(25)
        ]
    )
    strat.seed_symbol_bars("SOLUSDT", up_df)

    # 1. Weekend tick blocked by weekday_only=True
    sat_ts = datetime(2026, 12, 26, 14, 0, tzinfo=timezone.utc)
    sat_book = OrderBookSnapshot(
        symbol="SOLUSDT",
        timestamp_utc=sat_ts,
        update_id=1,
        bids=(OrderBookLevel(106.00, 80.0),),
        asks=(OrderBookLevel(106.02, 20.0),),
    )
    sat_micro = MicrostructureState(
        symbol="SOLUSDT",
        timestamp_utc=sat_ts,
        obi=0.60,
        ofi=0.35,
        cvd=250.0,
        toxicity_score=0.30,
        spread_bps=sat_book.spread_bps,
        micro_price_edge_bps=sat_book.micro_price_edge_bps,
    )
    assert strat.on_l2_tick(inst, sat_book, sat_micro, None) is None

    # 2. Wide spread (> 3.5 bps) blocked
    wed_ts = wed_t0 + timedelta(hours=7)
    wide_book = OrderBookSnapshot(
        symbol="SOLUSDT",
        timestamp_utc=wed_ts,
        update_id=2,
        bids=(OrderBookLevel(106.00, 80.0),),
        asks=(OrderBookLevel(106.10, 20.0),),  # ~9.4 bps > 3.5 bps
    )
    wide_micro = MicrostructureState(
        symbol="SOLUSDT",
        timestamp_utc=wed_ts,
        obi=0.60,
        ofi=0.35,
        cvd=250.0,
        toxicity_score=0.30,
        spread_bps=wide_book.spread_bps,
        micro_price_edge_bps=wide_book.micro_price_edge_bps,
    )
    assert strat.on_l2_tick(inst, wide_book, wide_micro, None) is None

    # 3. Tight weekday spread (1.89 bps) + Stoikov micro-price edge (0.66 bps >= 0.50 bps) + OFI>=0.22 + OBI>=0.40 -> LONG!
    wed_ts2 = wed_ts + timedelta(seconds=2)
    tight_book = OrderBookSnapshot(
        symbol="SOLUSDT",
        timestamp_utc=wed_ts2,
        update_id=3,
        bids=(OrderBookLevel(106.00, 95.0),),
        asks=(OrderBookLevel(106.02, 10.0),),
    )
    good_micro = MicrostructureState(
        symbol="SOLUSDT",
        timestamp_utc=wed_ts2,
        obi=0.65,
        ofi=0.32,
        cvd=300.0,
        toxicity_score=0.32,
        spread_bps=tight_book.spread_bps,
        micro_price_edge_bps=tight_book.micro_price_edge_bps,
    )
    sig = strat.on_l2_tick(inst, tight_book, good_micro, None)
    assert sig is not None and sig.action == SignalAction.LONG
    assert sig.entry_price == pytest.approx(106.00)
    assert (sig.take_profit - 106.00) / (106.00 - sig.stop_loss_price) == pytest.approx(2.4, rel=0.05)

    # 4. +1.0R profit locks fee-covered breakeven (+9 bps above 106.00 -> >= 106.10)
    pos = Position(instrument=inst, quantity=1.0, avg_entry_price=106.00, market_price=106.95, stop_loss=sig.stop_loss_price)
    be_sl = strat.compute_breakeven_stop(pos, live_bid=106.95, live_ask=106.97)
    assert be_sl is not None and be_sl >= 106.10

    # 5. ShadowArena.on_l2_tick executes entry + passive maker TP cleanly
    arena_strat = L2MakerScalperStrategy(L2MakerScalperConfig.champion_v2())
    arena_strat.seed_symbol_bars("SOLUSDT", up_df)
    arena = ShadowArena([arena_strat])
    arena.on_l2_tick(instrument=inst, book=tight_book, microstructure=good_micro)
    assert arena.has_activity is True
    assert len(arena._accounts[arena_strat.strategy_id].positions) == 1

    arena._last_l2_tick_mono.clear()
    tp_book = OrderBookSnapshot(
        symbol="SOLUSDT",
        timestamp_utc=wed_ts2 + timedelta(minutes=8),
        update_id=4,
        bids=(OrderBookLevel(108.50, 50.0),),
        asks=(OrderBookLevel(108.52, 50.0),),
    )
    tp_micro = MicrostructureState(symbol="SOLUSDT", timestamp_utc=wed_ts2 + timedelta(minutes=8), obi=0.1, ofi=0.0)
    arena.on_l2_tick(instrument=inst, book=tp_book, microstructure=tp_micro)
    lb = arena.leaderboard()[0]
    assert lb["trades"] == 1 and lb["return_pct"] > 0.0

