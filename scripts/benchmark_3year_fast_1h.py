"""3-Year Fast-1h Optimization Benchmark (2023-12 -> 2026-12) on 24 Mature Bybit Pairs.

Tests whether locking fast ``1h`` entries to the ``1d`` trend (or widening ``1h/4h`` bands)
can beat the 3-year ``4h/1d`` Supertrend benchmark (+55.65%, 15.02% MaxDD, PF 1.30):
  1. 1h/1d Supertrend (ADX>=20, ST=2.5)  — pure effect of 4h -> 1d trend lock
  2. 1h/1d Supertrend (ADX>=25, ST=3.0)  — strict 1d chop filter + wider 1h band
  3. 1h/1d MultiPod (ST + ADX>=25 Chand) — fast dual-pod entries locked to 1d
  4. 1h/4h Supertrend (ADX>=28, ST=3.5)  — extra-wide 1h/4h noise buffer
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
from core.models import Instrument, utc_now
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from scripts.benchmark_3year_head_to_head import ADXGatedStrategy, _slice_year_ret
from scripts.stress_test_3year import EthBtcFilteredStrategy, STORE_3Y_DIR, fetch_ethbtc_4h_series
from strategy.base import BaseStrategy
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.multi_pod import MultiPodStrategy


def _run_one(args: tuple[str, str, pd.Series, datetime]) -> dict[str, Any]:
    kind, label, dom_series, now = args
    t0 = time.perf_counter()
    entries = load_watchlist(Path("config/watchlist.yaml"))
    store = ParquetBarStore(STORE_3Y_DIR)

    y3_start = now - timedelta(days=365)
    y2_start = now - timedelta(days=730)
    y1_start = now - timedelta(days=1095)
    warmup_start = y1_start - timedelta(days=60)  # full 60d warmup for 1d ADX/EMA

    insts: dict[str, Instrument] = {}
    dfs: dict[str, pd.DataFrame] = {}
    htf_dfs: dict[str, pd.DataFrame] = {}
    for e in entries:
        df = store.load_dataframe(e.instrument, e.timeframe)
        if len(df) < 24_000:
            continue
        sliced = df[df["timestamp"] >= pd.Timestamp(warmup_start)].reset_index(drop=True)
        insts[e.instrument.symbol] = e.instrument
        dfs[e.instrument.symbol] = sliced
        if "1d" in kind:
            from strategy.crypto_algos import _resample_ohlcv
            htf_dfs[e.instrument.symbol] = _resample_ohlcv(sliced, "1d", drop_incomplete=False)

    if kind == "st_1h_1d_20":
        base: BaseStrategy = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="1d", st_multiplier=2.5, adx_threshold=20.0)
        )
    elif kind == "st_1h_1d_25":
        base = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="1d", st_multiplier=3.0, adx_threshold=25.0)
        )
    elif kind == "mp_1h_1d_25":
        st_pod = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="1d", st_multiplier=3.0, adx_threshold=25.0)
        )
        ch_pod = ADXGatedStrategy(
            ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="1d")),
            min_htf_adx=25.0,
            entry_tf="1h",
            trend_tf="1d",
        )
        base = MultiPodStrategy([st_pod, ch_pod], strategy_id="multipod_1h_1d_25")
    elif kind == "st_1h_4h_28":
        base = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=3.5, adx_threshold=28.0)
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
    res = PortfolioBacktestEngine(strat, rm, cfg).run(insts, dfs, htf_bars_by_symbol=htf_dfs or None)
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
        ("st_1h_1d_20", "1. Supertrend (1h/1d, ADX>=20, ST=2.5)", dom_series, now),
        ("st_1h_1d_25", "2. Supertrend (1h/1d, ADX>=25, ST=3.0)", dom_series, now),
        ("mp_1h_1d_25", "3. MultiPod (1h/1d, ST+Chand ADX>=25) ", dom_series, now),
        ("st_1h_4h_28", "4. Supertrend (1h/4h, ADX>=28, ST=3.5)", dom_series, now),
    ]
    print("\n" + "=" * 136, flush=True)
    print("3-YEAR FAST-1H OPTIMIZATION (24 Mature Pairs, 2023-12 -> 2026-12, $1k Start, 3 Slots / 2 Dir, 0.5x ETH/BTC)", flush=True)
    print("Reference Champion: 4h/1d Supertrend -> +55.65% (Y1:+2.6% Y2:+19.4% Y3:+27.1%) | MaxDD=15.02% | PF=1.30 | Tr=559", flush=True)
    print("=" * 136, flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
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
