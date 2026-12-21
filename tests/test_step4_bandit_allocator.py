"""Unit & integration tests for Step 4: Discounted Bayesian Thompson Sampling Bandit Allocator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.models import AssetClass, Bar, Instrument, MicrostructureState, Position, Signal, SignalAction
from execution.bandit_allocator import DiscountedThompsonBandit
from execution.batch_ranker import score_entry_signal
from execution.shadow_arena import ShadowArena
from strategy.base import BaseStrategy


class _MockFlipStrategy(BaseStrategy):
    def __init__(self, sid: str, go_long: bool = True) -> None:
        self._sid = sid
        self._go_long = go_long

    @property
    def strategy_id(self) -> str:
        return self._sid

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h",)

    @property
    def lookback_bars(self) -> int:
        return 2

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        df = bars_by_tf["1h"]
        ts = df["timestamp"].iloc[-1].to_pydatetime()
        px = float(df["close"].iloc[-1])
        if current_position is not None and not current_position.is_flat:
            return Signal(strategy_id=self._sid, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=px)
        act = SignalAction.LONG if self._go_long else SignalAction.SHORT
        sl = px * 0.95 if self._go_long else px * 1.05
        return Signal(strategy_id=self._sid, instrument=instrument, action=act, timestamp=ts, entry_price=px, stop_loss_price=sl)


def test_discounted_thompson_bandit_adapts_to_regime_shift_and_serializes() -> None:
    bandit = DiscountedThompsonBandit(
        ["pod_trend", "pod_chand", "pod_sniper"],
        gamma=0.92,
        min_multiplier=0.65,
        max_multiplier=1.30,
    )
    # Phase 1: pod_trend outperforms
    for _ in range(15):
        bandit.update("pod_trend", 0.035)
        bandit.update("pod_chand", -0.015)
        bandit.update("pod_sniper", 0.000)

    m1 = bandit.deterministic_multipliers()
    assert m1["pod_trend"] > 1.10
    assert m1["pod_chand"] < 0.90

    # Thompson samples respect [0.65, 1.30] bounds
    rng = np.random.default_rng(42)
    for _ in range(25):
        sampled = bandit.sample_multipliers(rng)
        assert all(0.65 <= v <= 1.30 for v in sampled.values())

    # Phase 2: non-stationary regime flip -> exponential forgetting shifts weight to pod_sniper!
    for _ in range(35):
        bandit.update("pod_trend", -0.025)
        bandit.update("pod_sniper", 0.045)

    m2 = bandit.deterministic_multipliers()
    assert m2["pod_sniper"] > m2["pod_trend"]

    # Persistence round-trip
    saved = bandit.export_state()
    restored = DiscountedThompsonBandit()
    restored.restore_state(saved)
    assert restored.deterministic_multipliers() == m2


def test_shadow_arena_updates_bandit_and_batch_ranker_applies_multiplier() -> None:
    inst = Instrument(symbol="MNTUSDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.001, qty_step=1.0)
    arena = ShadowArena([_MockFlipStrategy("winner_pod", True), _MockFlipStrategy("loser_pod", False)])
    t0 = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)

    # Steadily rising bars -> winner_pod profits on alternating bars, loser_pod loses
    rows = []
    for i in range(10):
        ts = t0 + timedelta(hours=i)
        px = 1.0 + 0.04 * i
        bar = Bar(timestamp=ts, open=px, high=px * 1.01, low=px * 0.99, close=px, volume=1000.0, instrument=inst, timeframe="1h")
        rows.append({"timestamp": ts, "open": px, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": 1000.0})
        arena.on_bar(bar=bar, bars_by_tf={"1h": pd.DataFrame(rows)})

    lb = arena.leaderboard()
    by_id = {r["strategy_id"]: r for r in lb}
    assert by_id["winner_pod"]["bandit_mult"] > by_id["loser_pod"]["bandit_mult"]

    # Batch ranker boosts conviction score for winning pod over losing pod with identical raw meta_prob
    sig = Signal(strategy_id="multi_pod", instrument=inst, action=SignalAction.LONG, timestamp=t0, entry_price=1.0)
    micro = MicrostructureState(symbol="MNTUSDT", timestamp_utc=t0, toxicity_score=0.2, spread_bps=1.5)
    s_win = score_entry_signal(sig, micro, bandit_mult=by_id["winner_pod"]["bandit_mult"])
    s_lose = score_entry_signal(sig, micro, bandit_mult=by_id["loser_pod"]["bandit_mult"])
    assert s_win > s_lose

    # State export/restore preserves ShadowArena equity, trade count, and open shadow positions across restarts
    exported = arena.export_state()
    arena_restored = ShadowArena([_MockFlipStrategy("winner_pod", True), _MockFlipStrategy("loser_pod", False)])
    arena_restored.restore_state(exported, {"MNTUSDT": inst})
    lb_restored = {r["strategy_id"]: r for r in arena_restored.leaderboard()}
    assert lb_restored["winner_pod"]["trades"] == by_id["winner_pod"]["trades"]
    assert lb_restored["winner_pod"]["return_pct"] == by_id["winner_pod"]["return_pct"]

    # Cold-start warm_seed_from_bars warms up a fresh ShadowArena immediately from historical warmup candles
    long_hist = pd.DataFrame(
        [
            {
                "timestamp": t0 + timedelta(hours=k),
                "open": 1.0 + 0.005 * k,
                "high": 1.01 + 0.005 * k,
                "low": 0.99 + 0.005 * k,
                "close": 1.0 + 0.005 * k,
                "volume": 1000.0,
            }
            for k in range(100)
        ]
    )
    arena_cold = ShadowArena([_MockFlipStrategy("winner_pod", True), _MockFlipStrategy("loser_pod", False)])
    replayed = arena_cold.warm_seed_from_bars(
        instruments={"MNTUSDT": inst},
        ltf_by_symbol={"MNTUSDT": long_hist},
        htf_by_symbol={"MNTUSDT": None},
        replay_bars=12,
    )
    assert replayed == 12
    assert arena_cold.total_closed_trades > 0
