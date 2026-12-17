"""Unit tests for Stage 3 — Live Shadow Arena, CUSUM Alpha-Decay Guard, and Purged K-Fold Embargo."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.models import AssetClass, Bar, Instrument, Position, Signal, SignalAction, standardize_ohlcv_df
from execution.shadow_arena import ShadowArena
from risk.alpha_decay import CUSUMAlphaDecayGuard, CUSUMDecayConfig
from scripts.auto_retrain_meta_labeler import purged_kfold_splits
from strategy.base import BaseStrategy


class _ToggleShadowStrategy(BaseStrategy):
    def __init__(self) -> None:
        self.calls = 0

    @property
    def strategy_id(self) -> str:
        return "toggle_challenger"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h",)

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        self.calls += 1
        row = bars_by_tf["1h"].iloc[-1]
        close = float(row["close"])
        ts = row["timestamp"].to_pydatetime()
        if self.calls == 1 and current_position is None:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=close,
                stop_loss_price=close * 0.95,
            )
        if self.calls == 3 and current_position is not None:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close,
            )
        return None


def test_shadow_arena_tracks_entries_exits_and_leaderboard() -> None:
    inst = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
    arena = ShadowArena([_ToggleShadowStrategy()], initial_capital=1_000.0, fee_bps=2.0, slot_equity_pct=0.90)

    t0 = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)
    prices = [100.0, 104.0, 106.0]
    for i, px in enumerate(prices):
        ts = t0 + timedelta(hours=i)
        bar = Bar(timestamp=ts, open=px, high=px + 0.5, low=px - 0.5, close=px, volume=100.0, instrument=inst, timeframe="1h")
        df = standardize_ohlcv_df(pd.DataFrame([{"timestamp": ts, "open": px, "high": px + 0.5, "low": px - 0.5, "close": px, "volume": 100.0}]))
        arena.on_bar(bar=bar, bars_by_tf={"1h": df})

    lb = arena.leaderboard()
    assert len(lb) == 1
    row = lb[0]
    assert row["strategy_id"] == "toggle_challenger"
    assert row["trades"] == 1
    assert row["return_pct"] > 4.5  # +6% move on 90% slot minus 4bps fees (~+5.3%)
    assert row["win_rate_pct"] == 100.0


def test_cusum_alpha_decay_detects_drift_recovers_and_persists() -> None:
    guard = CUSUMAlphaDecayGuard(
        CUSUMDecayConfig(
            expected_return_pct=0.005,
            slack_k=0.005,
            threshold_h=0.06,
            decayed_size_scale=0.25,
            recovery_ratio=0.40,
        )
    )
    assert guard.size_multiplier("TIAUSDT") == 1.0

    # 3 consecutive -2.5% losses -> cumulative negative drift = 0.075 >= 0.06 -> triggers decay throttle!
    assert guard.record_trade_return("TIAUSDT", -0.025) is False
    assert guard.record_trade_return("TIAUSDT", -0.025) is False
    assert guard.record_trade_return("TIAUSDT", -0.025) is True
    assert guard.size_multiplier("TIAUSDT") == 0.25
    assert guard.decaying_symbols() == ["TIAUSDT"]

    # Round-trip persistence
    saved = guard.export_state()
    guard2 = CUSUMAlphaDecayGuard(guard.config)
    guard2.restore_state(saved)
    assert guard2.is_decaying("TIAUSDT") is True

    # Two strong +3.0% winners pull cusum_neg from 0.075 -> 0.015 <= 0.024 -> auto-recovers!
    guard2.record_trade_return("TIAUSDT", +0.030)
    assert guard2.record_trade_return("TIAUSDT", +0.030) is False
    assert guard2.size_multiplier("TIAUSDT") == 1.0


def test_purged_kfold_splits_enforce_strict_embargo_gap() -> None:
    embargo = 5
    splits = list(purged_kfold_splits(100, n_splits=5, embargo=embargo))
    assert len(splits) == 5
    for tr_idx, va_idx in splits:
        assert len(np.intersect1d(tr_idx, va_idx)) == 0
        va_min, va_max = int(va_idx.min()), int(va_idx.max())
        # Every training index must stay strictly outside [va_min - embargo, va_max + embargo]
        for ti in tr_idx:
            assert ti < va_min - embargo or ti > va_max + embargo
