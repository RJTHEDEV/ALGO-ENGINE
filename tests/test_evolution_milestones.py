"""Unit tests for the 3 evolutionary milestones:
1. Meta-Labeling chop filter (causal features, L2 logistic fit/save/load, exit pass-through, chop filtering).
2. Live Multi-Sleeve Market-Neutral Coordinator (Cross-Sectional L/S + Carry + Cascade guard).
3. Automated Weekly Walk-Forward Universe Rebalancer YAML writer & watchlist compatibility.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.models import AssetClass, Instrument, Position, Signal, SignalAction
from execution.runner import load_watchlist
from scripts.auto_rebalance_universe import _write_watchlist_yaml
from strategy.base import BaseStrategy
from strategy.funding_basis_arb import BasisMarketSnapshot
from strategy.meta_labeler import (
    MetaLabeledStrategy,
    MetaLabelerModel,
    MetaLabelFilterConfig,
    extract_meta_features,
)
from strategy.multi_sleeve import MultiSleeveConfig, MultiSleeveCoordinator
from strategy.regime_allocator import MarketRegime


def _make_df(closes: list[float], start: datetime | None = None) -> pd.DataFrame:
    t0 = start or datetime(2026, 1, 1, tzinfo=timezone.utc)
    return pd.DataFrame(
        [
            {
                "timestamp": t0 + timedelta(hours=i),
                "open": c,
                "high": c * 1.01,
                "low": c * 0.99,
                "close": c,
                "volume": 1000.0 + i * 5.0,
            }
            for i, c in enumerate(closes)
        ]
    )


class _StubStrategy(BaseStrategy):
    def __init__(self, action: SignalAction) -> None:
        self._action = action

    @property
    def strategy_id(self) -> str:
        return "stub"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h", "4h")

    @property
    def lookback_bars(self) -> int:
        return 60

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        df = bars_by_tf["1h"]
        return Signal(
            strategy_id=self.strategy_id,
            instrument=instrument,
            action=self._action,
            timestamp=df["timestamp"].iloc[-1].to_pydatetime(),
            entry_price=float(df["close"].iloc[-1]),
            stop_loss_price=float(df["close"].iloc[-1]) * 0.96,
        )


def test_meta_labeler_fit_save_load_and_chop_filtering(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(200, 8))
    # Synthetic ground truth: feature 2 (kaufman_er) strongly predicts win
    y = (X[:, 2] > 0.0).astype(float)
    model = MetaLabelerModel.fit(X, y, l2_reg=1.0, lr=0.1, epochs=400)
    saved = model.save(tmp_path / "weights.json")
    loaded = MetaLabelerModel.load(saved)
    assert loaded.train_samples == 200
    assert loaded.predict_proba(np.array([0, 0, 2.0, 0, 0, 0, 0, 0])) > 0.75
    assert loaded.predict_proba(np.array([0, 0, -2.0, 0, 0, 0, 0, 0])) < 0.25

    inst = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    df = _make_df([100.0 + i * 0.2 for i in range(120)])
    feats = extract_meta_features({"1h": df})
    assert feats is not None and len(feats) == 8

    # High threshold blocks entry, but NEVER blocks FLAT exits
    strict_entry = MetaLabeledStrategy(
        _StubStrategy(SignalAction.LONG),
        loaded,
        MetaLabelFilterConfig(min_probability=0.9999),
    )
    assert strict_entry.on_bars(inst, {"1h": df}, None) is None
    assert strict_entry.signals_filtered == 1

    strict_exit = MetaLabeledStrategy(
        _StubStrategy(SignalAction.FLAT),
        loaded,
        MetaLabelFilterConfig(min_probability=0.9999),
    )
    exit_sig = strict_exit.on_bars(inst, {"1h": df}, None)
    assert exit_sig is not None and exit_sig.action == SignalAction.FLAT


def test_multi_sleeve_coordinator_cross_sectional_carry_and_cascade_guard() -> None:
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    symbols = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT"]
    insts = {
        s: Instrument(symbol=s, exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
        for s in symbols
    }
    # Clear dispersion with realistic non-zero volatility: AAA/BBB uptrending, DDD/EEE downtrending
    bars_map = {
        "AAAUSDT": _make_df([100.0 * (1.005 ** i) + (i % 3 - 1) * 0.2 for i in range(90)], t0),
        "BBBUSDT": _make_df([100.0 * (1.003 ** i) + (i % 3 - 1) * 0.2 for i in range(90)], t0),
        "CCCUSDT": _make_df([100.0 + (i % 2) * 0.15 for i in range(90)], t0),
        "DDDUSDT": _make_df([100.0 * (0.997 ** i) + (i % 3 - 1) * 0.2 for i in range(90)], t0),
        "EEEUSDT": _make_df([100.0 * (0.994 ** i) + (i % 3 - 1) * 0.2 for i in range(90)], t0),
    }
    coord = MultiSleeveCoordinator(MultiSleeveConfig(cs_top_k=1, cs_bottom_k=1, cs_lookback_bars=48))
    spot_eth = Instrument(symbol="ETHUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_SPOT)
    perp_eth = Instrument(symbol="ETHUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    high_funding = BasisMarketSnapshot(symbol="ETHUSDT", spot_price=3000.0, perp_price=3003.0, funding_rate_8h=0.0004, timestamp_utc=t0 + timedelta(hours=90))

    alloc, sigs = coord.evaluate_sleeves(
        instruments=insts,
        bars_by_symbol=bars_map,
        open_positions={},
        timestamp=t0 + timedelta(hours=90),
        current_spread_bps=2.0,
        basis_snapshots=[(spot_eth, perp_eth, high_funding)],
    )
    cs_sigs = [s for s in sigs if s.metadata.get("sleeve") == "cross_sectional_ls"]
    carry_sigs = [s for s in sigs if s.metadata.get("sleeve") == "funding_basis_carry"]
    assert any(s.instrument.symbol == "AAAUSDT" and s.action == SignalAction.LONG for s in cs_sigs)
    assert any(s.instrument.symbol == "EEEUSDT" and s.action == SignalAction.SHORT for s in cs_sigs)
    assert len(carry_sigs) == 2  # Paired spot LONG + perp SHORT

    # Liquidity cascade suppresses new cross-sectional entries
    coord2 = MultiSleeveCoordinator(MultiSleeveConfig(cs_top_k=1, cs_bottom_k=1, cs_lookback_bars=48))
    alloc_c, sigs_c = coord2.evaluate_sleeves(
        instruments=insts,
        bars_by_symbol=bars_map,
        open_positions={},
        timestamp=t0 + timedelta(hours=90),
        current_spread_bps=50.0,
        oi_delta_pct=-0.10,
    )
    assert alloc_c.regime == MarketRegime.LIQUIDITY_CASCADE
    assert len(sigs_c) == 0


def test_auto_rebalance_watchlist_writer_is_valid_yaml(tmp_path: Path) -> None:
    out = tmp_path / "watchlist.yaml"
    _write_watchlist_yaml(
        [
            {"symbol": "UNIUSDT", "tick_size": 0.001, "qty_step": 0.1, "min_qty": 0.1},
            {"symbol": "TRXUSDT", "tick_size": 0.0001, "qty_step": 1.0, "min_qty": 1.0},
        ],
        out,
    )
    entries = load_watchlist(out)
    assert len(entries) == 2
    assert {e.instrument.symbol for e in entries} == {"UNIUSDT", "TRXUSDT"}
    raw = out.read_text(encoding="utf-8")
    assert "MGC" in raw and "MES" in raw and "SPY" in raw
