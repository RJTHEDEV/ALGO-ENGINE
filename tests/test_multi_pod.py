"""Tests for MultiPodStrategy per-symbol ownership and coordination."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from core.models import AssetClass, Instrument, Position, Signal, SignalAction
from strategy.base import BaseStrategy
from strategy.multi_pod import MultiPodStrategy


def _inst() -> Instrument:
    return Instrument(symbol="SOLUSDT", exchange="BYBIT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1, min_qty=0.1)


def _df() -> pd.DataFrame:
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    return pd.DataFrame(
        {
            "timestamp": [t0, t0 + timedelta(hours=1)],
            "open": [100.0, 101.0],
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.5, 101.5],
            "volume": [1000.0, 1200.0],
        }
    )


class _StubPod(BaseStrategy):
    def __init__(self, sid: str, next_action: SignalAction | None = None, conf: float = 0.7) -> None:
        self._sid = sid
        self.next_action = next_action
        self.conf = conf

    @property
    def strategy_id(self) -> str:
        return self._sid

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h",)

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        if self.next_action is None:
            return None
        return Signal(
            strategy_id=self._sid,
            instrument=instrument,
            action=self.next_action,
            timestamp=bars_by_tf["1h"]["timestamp"].iloc[-1].to_pydatetime(),
            confidence=self.conf,
            entry_price=101.5,
            stop_loss_price=99.0,
        )


def test_multipod_tracks_owner_so_other_pod_cannot_kill_open_trade() -> None:
    inst = _inst()
    df = _df()
    pod_a = _StubPod("pod_a", next_action=SignalAction.FLAT)  # would exit if consulted!
    pod_c = _StubPod("pod_c", next_action=SignalAction.LONG, conf=0.8)
    multi = MultiPodStrategy([pod_a, pod_c])

    # Flat: pod_a returns FLAT (ignored for entry), pod_c enters LONG and claims ownership
    entry = multi.on_bars(inst, {"1h": df}, current_position=None)
    assert entry is not None and entry.action == SignalAction.LONG
    assert entry.metadata["pod_id"] == "pod_c"

    # Open position: pod_a wants FLAT, but pod_c owns it and holds (returns None)
    pos = Position(instrument=inst, quantity=1.0, avg_entry_price=101.5, market_price=101.5, updated_at=datetime(2026, 6, 1, 1, tzinfo=timezone.utc))
    pod_c.next_action = None
    assert multi.on_bars(inst, {"1h": df}, current_position=pos) is None

    # Now owner pod_c emits FLAT -> exits and clears ownership
    pod_c.next_action = SignalAction.FLAT
    exit_sig = multi.on_bars(inst, {"1h": df}, current_position=pos)
    assert exit_sig is not None and exit_sig.action == SignalAction.FLAT


def test_multipod_registered_in_strategy_registry() -> None:
    from strategy.registry import build_strategy, list_strategies

    assert "multipod" in list_strategies()
    strat = build_strategy("multipod", "1h")
    assert isinstance(strat, MultiPodStrategy)
    assert strat.timeframes == ("1h", "4h")


def test_chandelier_never_emits_inverted_stop_loss_after_wick() -> None:
    """Regression: a spike wick inside the 22-bar window must never place a LONG SL above entry."""
    import numpy as np
    from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy

    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    n = 140
    closes = np.linspace(100.0, 112.0, n)
    highs = closes + 0.3
    lows = closes - 0.3
    # Inject an older high spike wick so max(high[-22:]) - 3*ATR would exceed current close
    highs[-10] = 120.0
    df_1h = pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(hours=i) for i in range(n)],
            "open": closes - 0.1,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(n, 1000.0),
        }
    )
    strat = ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h"))
    sig = strat.on_bars(_inst(), {"1h": df_1h})
    if sig is not None and sig.action == SignalAction.LONG:
        assert sig.stop_loss_price is not None and sig.stop_loss_price < sig.entry_price


def test_adx_gated_strategy_blocks_chop_entries_but_allows_exits() -> None:
    import numpy as np
    from strategy.multi_pod import ADXGatedStrategy

    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    n = 40
    # Flat oscillating 4h bars -> very low ADX (< 28)
    closes = np.array([100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(n)])
    df_4h = pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(hours=4 * i) for i in range(n)],
            "open": closes,
            "high": closes + 0.3,
            "low": closes - 0.3,
            "close": closes,
            "volume": np.full(n, 1000.0),
        }
    )
    stub = _StubPod("chand", next_action=SignalAction.LONG, conf=0.8)
    gated = ADXGatedStrategy(stub, min_htf_adx=28.0, entry_tf="1h", trend_tf="4h")
    assert gated.on_bars(_inst(), {"1h": _df(), "4h": df_4h}) is None

    # FLAT exits must never be blocked even in chop
    stub.next_action = SignalAction.FLAT
    exit_sig = gated.on_bars(_inst(), {"1h": _df(), "4h": df_4h})
    assert exit_sig is not None and exit_sig.action == SignalAction.FLAT
