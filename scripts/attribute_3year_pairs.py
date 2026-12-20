"""3-Year Per-Pair Attribution for Live MultiPod v2 (ST3.5 + ADX>=28 Gated Chandelier).

Ranks all 24 mature pairs in ``data_store/parquet_3y/`` by 3-year Return, Profit Factor,
MaxDD, and Year-by-Year consistency (Y1 / Y2 / Y3) to separate core compounders from bleeders.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from core.models import Instrument, utc_now
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from scripts.stress_test_3year import STORE_3Y_DIR
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy, _resample_ohlcv
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.multi_pod import ADXGatedStrategy, MultiPodStrategy


def _eval_pair(item: tuple[str, Instrument]) -> dict[str, Any] | None:
    sym, inst = item
    store = ParquetBarStore(STORE_3Y_DIR)
    df = store.load_dataframe(inst, "1h")
    if len(df) < 24_000:
        return None
    now = utc_now()
    y3_s = now - timedelta(days=365)
    y2_s = now - timedelta(days=730)
    y1_s = now - timedelta(days=1095)

    bars = store.load_bars(inst, "1h")
    htf_4h = _resample_ohlcv(df, "4h", drop_incomplete=False)
    st_pod = SupertrendADXStrategy(
        SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=3.5, adx_threshold=28.0)
    )
    ch_pod = ADXGatedStrategy(
        ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h")),
        min_htf_adx=28.0,
        entry_tf="1h",
        trend_tf="4h",
    )
    strat = MultiPodStrategy([st_pod, ch_pod], strategy_id="multipod_v2")
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.03,
            max_position_equity_pct=0.75,
            max_portfolio_leverage=3.0,
            max_daily_drawdown_pct=0.10,
            soft_drawdown_throttle_pct=0.05,
            throttle_scale=0.50,
            vol_target_enabled=True,
            target_annual_vol=0.55,
        )
    )
    cfg = BacktestConfig(initial_capital=1_000.0, max_lookback_window=200, bybit_perp_taker_bps=2.0, crypto_slippage_bps=1.0)
    res = BacktestEngine(strat, rm, cfg).run(inst, bars, htf_bars=htf_4h)
    s = res.summary()

    def _yr_pnl(t0: Any, t1: Any) -> float:
        return round(sum(tr.net_pnl for tr in res.trades if t0 <= tr.entry_time <= t1), 2)

    return {
        "symbol": sym,
        "ret_3y": round(float(s["total_return_pct"]), 2),
        "max_dd": round(float(s["max_drawdown_pct"]), 2),
        "pf": round(float(s["profit_factor"]), 2),
        "win_pct": round(float(s["win_rate_pct"]), 1),
        "trades": int(s["trade_count"]),
        "y1_pnl": _yr_pnl(y1_s, y2_s),
        "y2_pnl": _yr_pnl(y2_s, y3_s),
        "y3_pnl": _yr_pnl(y3_s, now),
    }


def main() -> int:
    t0 = time.perf_counter()
    entries = [(e.instrument.symbol, e.instrument) for e in load_watchlist(Path("config/watchlist.yaml"))]
    print(f"Running 3-year per-pair attribution for MultiPod v2 across {len(entries)} pairs...", flush=True)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        rows = [r for r in pool.map(_eval_pair, entries) if r is not None]

    rows.sort(key=lambda r: (r["pf"], r["ret_3y"]), reverse=True)
    print("\n" + "=" * 116)
    print(f"3-YEAR PER-PAIR ATTRIBUTION — MultiPod v2 ({len(rows)} Mature Pairs, $1k Start, 2bps Maker)")
    print("=" * 116)
    for r in rows:
        pos_yrs = sum(1 for k in ("y1_pnl", "y2_pnl", "y3_pnl") if r[k] > 0)
        tag = "CORE" if (r["ret_3y"] > 0 and r["pf"] >= 1.15 and pos_yrs >= 2) else ("DRAG" if (r["ret_3y"] < -5.0 or r["pf"] < 0.90) else "    ")
        print(
            f"{tag} {r['symbol']:13s} | 3Y={r['ret_3y']:+7.2f}% | MaxDD={r['max_dd']:5.2f}% | "
            f"PF={r['pf']:4.2f} | Win={r['win_pct']:4.1f}% | Tr={r['trades']:3d} | "
            f"Y1=${r['y1_pnl']:+7.1f} Y2=${r['y2_pnl']:+7.1f} Y3=${r['y3_pnl']:+7.1f} ({pos_yrs}/3)"
        )
    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
