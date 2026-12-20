"""3-Year MultiPod Upgrade Benchmark (2023-12 -> 2026-12) on 24 Mature Bybit Pairs.

Compares 2 upgraded MultiPod architectures on ``data_store/parquet_3y``:
  1. MultiPod v2 (1h/4h): ST(3.5, ADX>=28) + Chandelier(ADX>=28)
  2. All-Weather Hybrid MultiPod: Pod A ST(1h/4h, 3.5, ADX>=28) + Pod B ST(4h/1d, 2.5, ADX>=20)
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.portfolio import PortfolioBacktestConfig, PortfolioBacktestEngine
from core.models import Instrument, Position, Signal, SignalAction, utc_now
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from scripts.benchmark_3year_head_to_head import ADXGatedStrategy, _slice_year_ret
from scripts.stress_test_3year import EthBtcFilteredStrategy, STORE_3Y_DIR, fetch_ethbtc_4h_series
from strategy.base import BaseStrategy
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy, _resample_ohlcv
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.multi_pod import MultiPodStrategy


class CausalHTFPodAdapter(BaseStrategy):
    """Evaluates a higher-timeframe pod (e.g. 4h/1d) causally on every 1h bar close using pre-resampled frames."""

    def __init__(
        self,
        inner: BaseStrategy,
        tf_data_by_symbol: dict[str, dict[str, pd.DataFrame]],
    ) -> None:
        self._inner = inner
        self._data = tf_data_by_symbol

    @property
    def strategy_id(self) -> str:
        return self._inner.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h",)

    @property
    def lookback_bars(self) -> int:
        return 60

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        ltf = bars_by_tf.get("1h")
        if ltf is None or ltf.empty:
            return None
        ts = pd.Timestamp(ltf["timestamp"].iloc[-1])
        # Only evaluate the 4h pod on 4h boundary closes (every 4th 1h bar) to avoid intra-4h noise
        is_exit_check = current_position is not None and not current_position.is_flat
        if not is_exit_check and ts.hour % 4 != 3:
            return None
        sym_frames = self._data.get(instrument.symbol)
        if not sym_frames:
            return None
        sliced: dict[str, pd.DataFrame] = {}
        # Strictly causal: a resampled bar labeled with open time T only closes at T + duration!
        tf_dur = {"4h": pd.Timedelta(hours=4), "1d": pd.Timedelta(days=1)}
        for tf, full_df in sym_frames.items():
            dur = tf_dur.get(tf, pd.Timedelta(0))
            sub = full_df[(full_df["timestamp"] + dur) <= ts].tail(120)
            if sub.empty:
                return None
            sliced[tf] = sub
        return self._inner.on_bars(instrument, sliced, current_position)


def _run_one(args: tuple[str, str, pd.Series, datetime]) -> dict[str, Any]:
    kind, label, dom_series, now = args
    t0 = time.perf_counter()
    entries = load_watchlist(Path("config/watchlist.yaml"))
    store = ParquetBarStore(STORE_3Y_DIR)

    y3_start = now - timedelta(days=365)
    y2_start = now - timedelta(days=730)
    y1_start = now - timedelta(days=1095)
    warmup_start = y1_start - timedelta(days=60)

    insts: dict[str, Instrument] = {}
    dfs: dict[str, pd.DataFrame] = {}
    htf_4h_map: dict[str, pd.DataFrame] = {}
    hybrid_frames: dict[str, dict[str, pd.DataFrame]] = {}

    for e in entries:
        df = store.load_dataframe(e.instrument, e.timeframe)
        if len(df) < 24_000:
            continue
        sliced = df[df["timestamp"] >= pd.Timestamp(warmup_start)].reset_index(drop=True)
        sym = e.instrument.symbol
        insts[sym] = e.instrument
        dfs[sym] = sliced
        df4 = _resample_ohlcv(sliced, "4h", drop_incomplete=False)
        htf_4h_map[sym] = df4
        if kind == "hybrid":
            df1d = _resample_ohlcv(sliced, "1d", drop_incomplete=False)
            hybrid_frames[sym] = {"4h": df4, "1d": df1d}

    if kind == "multipod_v2":
        st_pod = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=3.5, adx_threshold=28.0)
        )
        ch_pod = ADXGatedStrategy(
            ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h")),
            min_htf_adx=28.0,
            entry_tf="1h",
            trend_tf="4h",
        )
        base: BaseStrategy = MultiPodStrategy([st_pod, ch_pod], strategy_id="multipod_v2_adx28")
    elif kind == "hybrid":
        pod_a = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=3.5, adx_threshold=28.0)
        )
        pod_b = CausalHTFPodAdapter(
            SupertrendADXStrategy(
                SupertrendADXConfig(entry_timeframe="4h", trend_timeframe="1d", st_multiplier=2.5, adx_threshold=20.0)
            ),
            hybrid_frames,
        )
        base = MultiPodStrategy([pod_a, pod_b], strategy_id="multipod_hybrid_1h_4h")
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
    res = PortfolioBacktestEngine(strat, rm, cfg).run(insts, dfs, htf_bars_by_symbol=htf_4h_map)
    s = res.summary()
    s["label"] = label
    s["y1_ret"] = _slice_year_ret(res.equity_curve, y1_start, y2_start)
    s["y2_ret"] = _slice_year_ret(res.equity_curve, y2_start, y3_start)
    s["y3_ret"] = _slice_year_ret(res.equity_curve, y3_start, now)
    s["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return s


def main() -> int:
    print("Fetching 3-year ETHBTC 4h regime series...", flush=True)
    dom_series = fetch_ethbtc_4h_series(1150)
    now = utc_now()
    jobs = [
        ("multipod_v2", "1. MultiPod v2 (1h/4h: ST3.5 + Chand, ADX>=28)", dom_series, now),
        ("hybrid",      "2. Hybrid MultiPod (1h/4h ST3.5 + 4h/1d ST2.5) ", dom_series, now),
    ]
    print("\n" + "=" * 140, flush=True)
    print("3-YEAR MULTIPOD UPGRADE BENCHMARK (24 Mature Pairs, 2023-12 -> 2026-12, $1k Start, 3 Slots / 2 Dir, 0.5x ETH/BTC)", flush=True)
    print("Ref #1: 1h/4h ST(3.5, ADX>=28) -> +80.45% (Y1:+57.2% Y2: -9.7% Y3:+33.8%) | MaxDD=33.58% | PF=1.23 | Tr=640", flush=True)
    print("Ref #2: 4h/1d ST(2.5, ADX>=20) -> +55.65% (Y1: +2.6% Y2:+19.4% Y3:+27.1%) | MaxDD=15.02% | PF=1.30 | Tr=559", flush=True)
    print("=" * 140, flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_one, j) for j in jobs]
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
