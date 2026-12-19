"""3-Year Head-to-Head Strategy Benchmark (2023-12 -> 2026-12) on 24 Mature Bybit Pairs.

Compares 4 strategies on the exact same cached 3-year dataset (``data_store/parquet_3y``)
with 3 slots / 2 same-direction / 75% slot / 0.55 VolTarget / 2 bps Maker + 0.5x ETH/BTC filter:
  1. SupertrendADX (1h/4h, ADX>=20, ST=2.5) + Meta(0.38)
  2. SupertrendADX (1h/4h, ADX>=25, ST=3.0) Strict Chop Filter
  3. SupertrendADX (4h/1d, ADX>=20, ST=2.5) Higher-Timeframe Swing
  4. MultiPod (ST + ADX>=25-Gated Chandelier, 1h/4h) + Meta(0.38)
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.portfolio import PortfolioBacktestConfig, PortfolioBacktestEngine
from core.models import Instrument, Position, Signal, SignalAction, utc_now
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from scripts.stress_test_3year import EthBtcFilteredStrategy, STORE_3Y_DIR, fetch_ethbtc_4h_series
from strategy.base import BaseStrategy
from strategy.crypto_algos import (
    SupertrendADXConfig,
    SupertrendADXStrategy,
    _fast_std_df,
    _resample_ohlcv,
    compute_adx_series,
)
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.meta_labeler import MetaLabeledStrategy, MetaLabelerModel, MetaLabelFilterConfig
from strategy.multi_pod import MultiPodStrategy


class ADXGatedStrategy(BaseStrategy):
    """Wraps any entry strategy with a strict 4h ADX minimum (never blocks FLAT/EXIT)."""

    def __init__(self, inner: BaseStrategy, *, min_htf_adx: float = 25.0, entry_tf: str = "1h", trend_tf: str = "4h") -> None:
        self._inner = inner
        self._min_adx = min_htf_adx
        self._entry_tf = entry_tf
        self._trend_tf = trend_tf

    @property
    def strategy_id(self) -> str:
        return f"{self._inner.strategy_id}_adx{int(self._min_adx)}"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return self._inner.timeframes

    @property
    def lookback_bars(self) -> int:
        return self._inner.lookback_bars

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        sig = self._inner.on_bars(instrument, bars_by_tf, current_position)
        if sig is None or sig.action in {SignalAction.FLAT, SignalAction.EXIT}:
            return sig
        htf = bars_by_tf.get(self._trend_tf)
        if htf is None or len(htf) < 20:
            ltf = bars_by_tf.get(self._entry_tf)
            if ltf is None or ltf.empty:
                return None
            htf = _resample_ohlcv(_fast_std_df(ltf), self._trend_tf)
        if len(htf) < 20:
            return None
        adx_val = float(compute_adx_series(_fast_std_df(htf), 14)[-1])
        return sig if adx_val >= self._min_adx else None


def _slice_year_ret(eq_curve: list[dict[str, Any]], t0: datetime, t1: datetime) -> float:
    pts = [pt["equity"] for pt in eq_curve if t0 <= pt["timestamp"] <= t1]
    if len(pts) < 2 or pts[0] <= 0:
        return 0.0
    return round((pts[-1] - pts[0]) / pts[0] * 100.0, 2)


def _run_candidate(args: tuple[str, str, pd.Series, datetime]) -> dict[str, Any]:
    kind, label, dom_series, now = args
    t0 = time.perf_counter()
    entries = load_watchlist(Path("config/watchlist.yaml"))
    store = ParquetBarStore(STORE_3Y_DIR)

    y3_start = now - timedelta(days=365)
    y2_start = now - timedelta(days=730)
    y1_start = now - timedelta(days=1095)
    warmup_start = y1_start - timedelta(hours=220)

    insts: dict[str, Instrument] = {}
    dfs: dict[str, pd.DataFrame] = {}
    for e in entries:
        df = store.load_dataframe(e.instrument, e.timeframe)
        if len(df) < 24_000:
            continue
        sliced = df[df["timestamp"] >= pd.Timestamp(warmup_start)].reset_index(drop=True)
        if kind == "st_4h_1d":
            sliced = _resample_ohlcv(sliced, "4h", drop_incomplete=False)
        insts[e.instrument.symbol] = e.instrument
        dfs[e.instrument.symbol] = sliced

    model = MetaLabelerModel.load(Path("config/meta_labeler_weights.json"))
    if kind == "st_1h_meta":
        base: BaseStrategy = MetaLabeledStrategy(
            SupertrendADXStrategy(SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)),
            model,
            MetaLabelFilterConfig(min_probability=0.38, high_conviction_probability=0.52, base_risk_pct=0.03),
        )
    elif kind == "st_1h_strict":
        base = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=3.0, adx_threshold=25.0)
        )
    elif kind == "st_4h_1d":
        base = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="4h", trend_timeframe="1d", st_multiplier=2.5, adx_threshold=20.0)
        )
    elif kind == "multipod_adx25":
        st_pod = SupertrendADXStrategy(SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0))
        ch_pod = ADXGatedStrategy(
            ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h")),
            min_htf_adx=25.0,
        )
        base = MetaLabeledStrategy(
            MultiPodStrategy([st_pod, ch_pod], strategy_id="multipod_adx25"),
            model,
            MetaLabelFilterConfig(min_probability=0.38, high_conviction_probability=0.52, base_risk_pct=0.03),
        )
    else:
        raise ValueError(kind)

    strat = EthBtcFilteredStrategy(base, dom_series, long_scale=0.5)
    rm = RiskManager(
        RiskConfig(
            max_open_positions=3,
            max_same_direction_positions=2,
            max_portfolio_leverage=3.0,
            max_risk_per_trade_pct=0.03,
            max_position_equity_pct=0.75,
            max_daily_drawdown_pct=0.10,
            soft_drawdown_throttle_pct=0.05,
            throttle_scale=0.50,
            max_correlation=0.75,
            correlation_scale=0.50,
            vol_target_enabled=True,
            target_annual_vol=0.55,
        )
    )
    cfg = PortfolioBacktestConfig(initial_capital=1_000.0, use_maker_fees=True, max_lookback_window=200)
    res = PortfolioBacktestEngine(strat, rm, cfg).run(insts, dfs)
    s = res.summary()
    s["label"] = label
    s["pairs"] = len(insts)
    s["y1_ret"] = _slice_year_ret(res.equity_curve, y1_start, y2_start)
    s["y2_ret"] = _slice_year_ret(res.equity_curve, y2_start, y3_start)
    s["y3_ret"] = _slice_year_ret(res.equity_curve, y3_start, now)
    s["calmar"] = round(s["total_return_pct"] / max(s["max_drawdown_pct"], 0.1), 2)
    s["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return s


def main() -> int:
    print("Fetching 3-year ETHBTC 4h regime series...", flush=True)
    dom_series = fetch_ethbtc_4h_series(1125)
    now = utc_now()
    jobs = [
        ("st_4h_1d",       "1. Supertrend (4h/1d, ADX>=20, ST=2.5)     ", dom_series, now),
        ("st_1h_meta",     "2. Supertrend (1h/4h, ADX>=20) + Meta(0.38)", dom_series, now),
        ("st_1h_strict",   "3. Supertrend (1h/4h, ADX>=25, ST=3.0)     ", dom_series, now),
        ("multipod_adx25", "4. MultiPod (ST + ADX>=25 Chand) + Meta    ", dom_series, now),
    ]
    print("\n" + "=" * 138, flush=True)
    print("3-YEAR HEAD-TO-HEAD BENCHMARK (24 Mature Pairs, 2023-12 -> 2026-12, $1k Start, 3 Slots / 2 Dir, 0.5x ETH/BTC)", flush=True)
    print("=" * 138, flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_candidate, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            print(
                f"  {r['label']} | 3Y={r['total_return_pct']:+7.2f}% (Y1:{r['y1_ret']:+6.1f}% Y2:{r['y2_ret']:+6.1f}% Y3:{r['y3_ret']:+6.1f}%) | "
                f"MaxDD={r['max_drawdown_pct']:5.2f}% | PF={r['profit_factor']:4.2f} | Win={r['win_rate_pct']:4.1f}% | Tr={r['trade_count']:4d} ({r['elapsed_s']}s)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
