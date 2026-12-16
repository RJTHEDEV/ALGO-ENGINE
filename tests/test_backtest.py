"""Tests for data/store.py (Parquet & gap detection) and backtest/engine.py (no lookahead, exact PnL)."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest.engine import BacktestConfig, BacktestEngine
from core.models import AssetClass, Bar, Instrument, Position, Signal, SignalAction
from data.store import ParquetBarStore, detect_gaps
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
from strategy.mtf_trend_breakout import MTFTrendBreakoutConfig, MTFTrendBreakoutStrategy


# ---------------------------------------------------------------------------
# Helpers & Deterministic Spy Strategies
# ---------------------------------------------------------------------------


class _ScriptedStrategy(BaseStrategy):
    """Emits deterministic signals at specified bar indices and records observed history."""

    def __init__(self, actions_by_bar_index: dict[int, SignalAction], timeframe: str = "1h") -> None:
        self._actions = actions_by_bar_index
        self._timeframe = timeframe
        self.observed_lengths: list[int] = []
        self.observed_max_ts: list[datetime] = []

    @property
    def strategy_id(self) -> str:
        return "scripted_test"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._timeframe,)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        df = bars_by_tf[self._timeframe]
        idx = len(df) - 1
        self.observed_lengths.append(len(df))
        self.observed_max_ts.append(df["timestamp"].max().to_pydatetime())

        action = self._actions.get(idx)
        if action is None:
            return None
        return Signal(
            strategy_id=self.strategy_id,
            instrument=instrument,
            action=action,
            timestamp=df["timestamp"].iloc[-1].to_pydatetime(),
            entry_price=float(df["close"].iloc[-1]),
        )


def _make_bars(
    instrument: Instrument,
    prices: list[float],
    *,
    start: datetime = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
    step: timedelta = timedelta(hours=1),
    timeframe: str = "1h",
) -> list[Bar]:
    return [
        Bar(
            timestamp=start + i * step,
            open=p,
            high=p + 0.5,
            low=p - 0.5,
            close=p,
            volume=1000.0,
            instrument=instrument,
            timeframe=timeframe,
        )
        for i, p in enumerate(prices)
    ]


# ---------------------------------------------------------------------------
# data/store.py: Parquet Partitioning & Gap/Timezone Checks
# ---------------------------------------------------------------------------


def test_parquet_bar_store_partitions_and_roundtrips_bars(tmp_path: Path) -> None:
    store = ParquetBarStore(tmp_path / "parquet")
    mes = Instrument(
        symbol="MES",
        exchange="CME",
        currency="USD",
        asset_class=AssetClass.FUTURE,
        tick_size=0.25,
        qty_step=1.0,
        contract_multiplier=5.0,
        expiry="202606",
    )
    bars = _make_bars(mes, [5000.0, 5001.0, 5002.0], timeframe="1h")
    saved_path = store.save_bars(mes, "1h", bars)

    assert saved_path == tmp_path / "parquet" / "future" / "MES" / "1h.parquet"
    assert saved_path.exists()

    loaded = store.load_bars(mes, "1h")
    assert len(loaded) == 3
    assert [b.close for b in loaded] == [5000.0, 5001.0, 5002.0]
    assert all(b.timestamp.tzinfo == timezone.utc for b in loaded)
    assert store.check_gaps(mes, "1h").is_clean is True


def test_detect_gaps_flags_missing_candles_and_timezone_mismatches() -> None:
    aapl = Instrument(symbol="AAPL", exchange="SMART", currency="USD", asset_class=AssetClass.EQUITY)
    t0 = datetime(2026, 1, 1, 14, 0, tzinfo=timezone.utc)
    # 14:00, 15:00, (missing 16:00 & 17:00), 18:00
    bars_with_gap = [
        Bar(timestamp=t0, open=100, high=101, low=99, close=100, volume=10, instrument=aapl, timeframe="1h"),
        Bar(timestamp=t0 + timedelta(hours=1), open=101, high=102, low=100, close=101, volume=10, instrument=aapl, timeframe="1h"),
        Bar(timestamp=t0 + timedelta(hours=4), open=102, high=103, low=101, close=102, volume=10, instrument=aapl, timeframe="1h"),
    ]
    report = detect_gaps(bars_with_gap, "1h")
    assert report.is_clean is False
    assert len(report.gaps) == 1
    assert report.total_missing_candles == 2
    assert report.gaps[0].start_utc == t0 + timedelta(hours=2)
    assert report.gaps[0].end_utc == t0 + timedelta(hours=3)

    # Naive timestamp DataFrame must be flagged as a timezone mismatch
    naive_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=3, freq="1h"),  # naive!
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.0, 101.0, 102.0],
            "volume": [10.0, 10.0, 10.0],
        }
    )
    tz_report = detect_gaps(naive_df, "1h")
    assert tz_report.is_clean is False
    assert len(tz_report.timezone_errors) > 0


# ---------------------------------------------------------------------------
# backtest/engine.py: Lookahead Bias Impossibility
# ---------------------------------------------------------------------------


def test_backtest_engine_prevents_lookahead_bias() -> None:
    aapl = Instrument(symbol="AAPL", exchange="SMART", currency="USD", asset_class=AssetClass.EQUITY)
    bars_a = _make_bars(aapl, [100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    # Wildly mutate future bars after index 2
    bars_b = _make_bars(aapl, [100.0, 101.0, 102.0, 999.0, 10.0, 500.0])

    strat_a = _ScriptedStrategy({1: SignalAction.LONG})
    strat_b = _ScriptedStrategy({1: SignalAction.LONG})

    risk_cfg = RiskConfig(max_position_notional_usd=10_000.0, duplicate_order_window_seconds=0)
    bt_cfg = BacktestConfig(initial_capital=100_000.0, fill_on_next_open=True)

    res_a = BacktestEngine(strat_a, RiskManager(risk_cfg), bt_cfg).run(aapl, bars_a)
    res_b = BacktestEngine(strat_b, RiskManager(risk_cfg), bt_cfg).run(aapl, bars_b)

    # Strategy must see strictly i+1 bars with max_ts == bars[i].timestamp on every bar i
    assert strat_a.observed_lengths == [1, 2, 3, 4, 5, 6]
    assert strat_a.observed_max_ts == [b.timestamp for b in bars_a]

    # Equity curve through bar index 2 (entry filled on bar 2 open) must be identical despite future mutation
    assert res_a.equity_curve[:3] == res_b.equity_curve[:3]


# ---------------------------------------------------------------------------
# backtest/engine.py: Exact Asset-Class Friction & Multiplier Math
# ---------------------------------------------------------------------------


def test_futures_multiplier_tick_slippage_and_fee_exact_pnl() -> None:
    """Verify exact ES (50x multiplier, 0.25 tick) PnL with 1-tick slippage and $2.50/contract fee."""
    es = Instrument(
        symbol="ES",
        exchange="CME",
        currency="USD",
        asset_class=AssetClass.FUTURE,
        tick_size=0.25,
        qty_step=1.0,
        contract_multiplier=50.0,
        expiry="202606",
    )
    # Bar 0: signal LONG -> fills on Bar 1 open (5000.0) + 1 tick = 5000.25
    # Bar 2: signal EXIT -> fills on Bar 3 open (5010.0) - 1 tick = 5009.75
    bars = _make_bars(es, [5000.0, 5000.0, 5010.0, 5010.0])
    strategy = _ScriptedStrategy({0: SignalAction.LONG, 2: SignalAction.EXIT})

    # Notional cap = $600k -> 2 contracts at $5000 * 50 = $500k notional
    risk_manager = RiskManager(
        RiskConfig(
            max_position_notional_usd=600_000.0,
            max_daily_drawdown_pct=0.50,
            duplicate_order_window_seconds=0,
        )
    )
    config = BacktestConfig(
        initial_capital=100_000.0,
        futures_fee_per_contract=2.50,
        futures_slippage_ticks=1.0,
        fill_on_next_open=True,
    )
    result = BacktestEngine(strategy, risk_manager, config).run(es, bars)

    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.quantity == 2.0
    assert trade.contract_multiplier == 50.0
    assert trade.entry_price == pytest.approx(5000.25)
    assert trade.exit_price == pytest.approx(5009.75)

    # Gross PnL = 2 * (5009.75 - 5000.25) * 50.0 = 950.0
    # Fees = (2 * $2.50) + (2 * $2.50) = $10.0
    # Net PnL = $940.0
    assert trade.gross_pnl == pytest.approx(950.0)
    assert trade.fees == pytest.approx(10.0)
    assert trade.net_pnl == pytest.approx(940.0)
    assert result.total_fees == pytest.approx(10.0)
    assert result.final_equity == pytest.approx(100_940.0)


def test_equities_per_share_commission_and_bps_slippage_exact_pnl() -> None:
    aapl = Instrument(
        symbol="AAPL",
        exchange="SMART",
        currency="USD",
        asset_class=AssetClass.EQUITY,
        tick_size=0.01,
        qty_step=1.0,
    )
    # Bar 0: LONG -> Bar 1 open=100.0 + 10bps = 100.10
    # Bar 2: EXIT -> Bar 3 open=110.0 - 10bps = 109.89
    bars = _make_bars(aapl, [100.0, 100.0, 110.0, 110.0])
    strategy = _ScriptedStrategy({0: SignalAction.LONG, 2: SignalAction.EXIT})
    risk_manager = RiskManager(
        RiskConfig(max_position_notional_usd=10_000.0, duplicate_order_window_seconds=0)
    )
    config = BacktestConfig(
        initial_capital=100_000.0,
        equity_commission_per_share=0.01,
        equity_slippage_bps=10.0,
    )
    result = BacktestEngine(strategy, risk_manager, config).run(aapl, bars)

    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.quantity == 100.0
    assert trade.entry_price == pytest.approx(100.10)
    assert trade.exit_price == pytest.approx(109.89)
    # Gross = 100 * (109.89 - 100.10) = 979.0; Fees = 100*0.01*2 = 2.0; Net = 977.0
    assert trade.gross_pnl == pytest.approx(979.0)
    assert trade.fees == pytest.approx(2.0)
    assert trade.net_pnl == pytest.approx(977.0)
    assert result.final_equity == pytest.approx(100_977.0)


def test_bybit_perp_taker_fees_and_8h_funding_rate_exact_pnl() -> None:
    btc = Instrument(
        symbol="BTCUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.1,
        qty_step=0.01,
    )
    # Timestamps: 06:00, 07:00 (fill long), 08:00 (crosses 08:00 UTC funding!), 09:00 (exit)
    start = datetime(2026, 1, 1, 6, 0, tzinfo=timezone.utc)
    bars = _make_bars(btc, [50_000.0, 50_000.0, 50_000.0, 50_000.0], start=start)
    strategy = _ScriptedStrategy({0: SignalAction.LONG, 2: SignalAction.EXIT})
    risk_manager = RiskManager(
        RiskConfig(max_position_notional_usd=50_000.0, duplicate_order_window_seconds=0)
    )
    config = BacktestConfig(
        initial_capital=100_000.0,
        bybit_perp_taker_bps=5.0,      # 0.05% per side -> $25 entry + $25 exit = $50
        crypto_slippage_bps=0.0,
        perp_funding_rate_8h=0.0002,   # 0.02% * $50,000 = -$10 funding charged to long
    )
    result = BacktestEngine(strategy, risk_manager, config).run(btc, bars)

    assert result.trade_count == 1
    trade = result.trades[0]
    assert trade.quantity == 1.0
    assert trade.gross_pnl == pytest.approx(0.0)
    assert trade.fees == pytest.approx(50.0)
    assert trade.funding_pnl == pytest.approx(-10.0)
    assert trade.net_pnl == pytest.approx(-60.0)
    assert result.total_funding == pytest.approx(-10.0)
    assert result.final_equity == pytest.approx(99_940.0)


# ---------------------------------------------------------------------------
# End-to-End Strategy Integration, Summary Metrics & Trade Log CSV Export
# ---------------------------------------------------------------------------


def test_backtest_engine_mtf_strategy_summary_and_csv_export(tmp_path: Path) -> None:
    n = 260
    timestamps = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    up = 100.0 + np.linspace(0, 35, 180) + np.sin(np.linspace(0, 14, 180)) * 0.8
    down = up[-1] - np.linspace(0, 25, n - 180)
    closes = np.concatenate([up, down])
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": closes - 0.05,
            "high": closes + 0.1,
            "low": closes - 0.1,
            "close": closes,
            "volume": np.full(n, 5000.0),
        }
    )

    btc = Instrument(
        symbol="BTCUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.1,
        qty_step=0.01,
    )
    store = ParquetBarStore(tmp_path / "parquet")
    store.save_bars(btc, "15m", df)
    stored_bars = store.load_bars(btc, "15m")

    strategy = MTFTrendBreakoutStrategy(
        MTFTrendBreakoutConfig(
            entry_timeframe="15m",
            trend_timeframe="1h",
            trend_ema_fast=5,
            trend_ema_slow=15,
            breakout_lookback=10,
            exit_lookback=5,
            atr_period=10,
        )
    )
    risk_manager = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.01,
            max_position_notional_usd=25_000.0,
            max_daily_drawdown_pct=0.20,
            duplicate_order_window_seconds=0,
        )
    )
    result = BacktestEngine(strategy, risk_manager).run(btc, stored_bars)

    summary = result.summary()
    for key in (
        "total_return_pct",
        "cagr_pct",
        "max_drawdown_pct",
        "sharpe_ratio",
        "win_rate_pct",
        "profit_factor",
        "trade_count",
    ):
        assert key in summary
    assert result.trade_count >= 1
    assert result.total_fees > 0.0

    csv_path = result.export_trade_log_csv(tmp_path / "trades.csv")
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == result.trade_count
    assert rows[0]["symbol"] == "BTCUSDT"
