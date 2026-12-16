"""Tests for strategy logic and strict decoupling from brokers/execution."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from core.models import AssetClass, Instrument, Position, SignalAction
from strategy.mtf_trend_breakout import MTFTrendBreakoutConfig, MTFTrendBreakoutStrategy


def _make_trending_bars(n: int = 200, start_price: float = 100.0, step: float = 0.2) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    closes = start_price + np.arange(n) * step
    closes[-1] = closes[-2] + 3.0
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": closes - 0.1,
            "high": closes + 0.25,
            "low": closes - 0.25,
            "close": closes,
            "volume": np.full(n, 1000.0),
        }
    )


def test_mtf_strategy_emits_long_breakout_signal() -> None:
    cfg = MTFTrendBreakoutConfig(
        entry_timeframe="15m",
        trend_timeframe="1h",
        trend_ema_fast=5,
        trend_ema_slow=15,
        breakout_lookback=10,
        exit_lookback=5,
        atr_period=10,
    )
    strat = MTFTrendBreakoutStrategy(cfg)
    btc = Instrument(symbol="BTCUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    df = _make_trending_bars(n=120)

    signal = strat.on_bars(btc, {"15m": df}, current_position=None)
    assert signal is not None
    assert signal.action == SignalAction.LONG
    assert signal.stop_loss is not None and signal.stop_loss < signal.entry_price
    assert signal.take_profit is not None and signal.take_profit > signal.entry_price


def test_mtf_strategy_emits_exit_when_long_breaks_exit_channel() -> None:
    cfg = MTFTrendBreakoutConfig(
        entry_timeframe="15m",
        trend_timeframe="1h",
        trend_ema_fast=5,
        trend_ema_slow=15,
        breakout_lookback=10,
        exit_lookback=5,
        atr_period=10,
    )
    strat = MTFTrendBreakoutStrategy(cfg)
    btc = Instrument(symbol="BTCUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    df = _make_trending_bars(n=120)
    df.loc[df.index[-1], "close"] = df["low"].iloc[-6:-1].min() - 2.0
    df.loc[df.index[-1], "low"] = df.loc[df.index[-1], "close"] - 0.1

    pos = Position(instrument=btc, quantity=1.0, avg_entry_price=110.0)
    signal = strat.on_bars(btc, {"15m": df}, current_position=pos)
    assert signal is not None
    assert signal.action == SignalAction.EXIT


def test_strategy_package_never_imports_brokers_or_execution() -> None:
    strategy_dir = Path("strategy")
    for py_file in strategy_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("brokers", "execution"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("brokers", "execution"))
