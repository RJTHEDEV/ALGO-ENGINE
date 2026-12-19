"""3-Year Multi-Regime Stress Test (2023-12 -> 2026-12) for Live MultiPod + Meta(0.38) + ETH/BTC Filter.

1. Backfills ~1,105 days of 1h bars into ``data_store/parquet_3y/`` for all watchlist pairs
   that existed >= 2.7 years ago, plus 1,120 days of Bybit Spot ``ETHBTC`` 4h bars.
2. Evaluates your EXACT live risk & strategy configuration across:
   - Year 1 (2023-12 -> 2024-12) [Strictly Out-of-Sample for 2026 MetaLabeler weights]
   - Year 2 (2024-12 -> 2025-12) [Strictly Out-of-Sample for 2026 MetaLabeler weights]
   - Year 3 (2025-12 -> 2026-12) [Recent / In-Sample year]
   - Full 3-Year Continuous Compounding (2023-12 -> 2026-12)
"""

from __future__ import annotations

import asyncio
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.portfolio import PortfolioBacktestConfig, PortfolioBacktestEngine
from brokers.bybit_adapter import BybitAdapter
from config.settings import Settings
from core.models import Instrument, Position, Signal, SignalAction, bars_to_dataframe, utc_now
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.meta_labeler import MetaLabeledStrategy, MetaLabelerModel, MetaLabelFilterConfig
from strategy.multi_pod import MultiPodStrategy

STORE_3Y_DIR = Path("data_store/parquet_3y")


def fetch_ethbtc_4h_series(days: int = 1125) -> pd.Series:
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    rows: list[tuple[datetime, float]] = []
    cur_end = end_ms
    while cur_end > start_ms:
        resp = requests.get(
            "https://api.bybit.com/v5/market/kline",
            params={"category": "spot", "symbol": "ETHBTC", "interval": "240", "end": cur_end, "limit": 200},
            timeout=10,
        ).json()
        lst = (resp.get("result") or {}).get("list") or []
        if not lst:
            break
        for r in lst:
            ts = datetime.fromtimestamp(int(r[0]) / 1000.0, tz=timezone.utc)
            if int(r[0]) >= start_ms:
                rows.append((ts, float(r[4])))
        oldest_ms = int(lst[-1][0])
        if oldest_ms >= cur_end:
            break
        cur_end = oldest_ms - 1
    rows.sort(key=lambda x: x[0])
    s = pd.Series([x[1] for x in rows], index=pd.DatetimeIndex([x[0] for x in rows]))
    s = s[~s.index.duplicated(keep="last")]
    ema20 = s.ewm(span=20, adjust=False).mean()
    ema50 = s.ewm(span=50, adjust=False).mean()
    return ((ema20 - ema50) / ema50 * 100.0) <= -0.30


class EthBtcFilteredStrategy(BaseStrategy):
    def __init__(self, inner: BaseStrategy, btc_dom_series: pd.Series, long_scale: float = 0.5) -> None:
        self._inner = inner
        self._dom = btc_dom_series
        self._scale = long_scale

    @property
    def strategy_id(self) -> str:
        return f"{self._inner.strategy_id}_ethbtc"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return self._inner.timeframes

    @property
    def lookback_bars(self) -> int:
        return self._inner.lookback_bars

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        sig = self._inner.on_bars(instrument, bars_by_tf, current_position)
        if sig is None or sig.action != SignalAction.LONG or instrument.symbol.startswith("BTC"):
            return sig
        pos = self._dom.index.searchsorted(pd.Timestamp(sig.timestamp), side="right") - 1
        if pos >= 0 and bool(self._dom.iloc[pos]):
            cur_r = sig.target_risk_pct or 0.03
            return sig.model_copy(update={"target_risk_pct": cur_r * self._scale})
        return sig


async def sync_3year_bars(days: int = 1105) -> list[str]:
    entries = load_watchlist(Path("config/watchlist.yaml"))
    store = ParquetBarStore(STORE_3Y_DIR)
    bybit = BybitAdapter(Settings())
    await bybit.connect()
    end_utc = utc_now()
    start_utc = end_utc - timedelta(days=days)
    sem = asyncio.Semaphore(5)

    async def _sync_one(e: Any) -> tuple[str, int]:
        async with sem:
            existing = store.load_dataframe(e.instrument, e.timeframe)
            if len(existing) >= 24_000:
                return e.instrument.symbol, len(existing)
            try:
                bars = await bybit.fetch_historical_bars(e.instrument, e.timeframe, start_utc, end_utc)
                df = bars_to_dataframe(bars)
                if not df.empty:
                    store.save_bars(e.instrument, e.timeframe, df, merge=False)
                return e.instrument.symbol, len(df)
            except Exception:
                return e.instrument.symbol, 0

    try:
        res = await asyncio.gather(*(_sync_one(e) for e in entries))
    finally:
        await bybit.disconnect()

    eligible = sorted([sym for sym, cnt in res if cnt >= 24_000])
    print(f"3-Year Backfill Complete: {len(eligible)}/{len(entries)} pairs have >= 24,000 1h bars (~2.7+ yrs).", flush=True)
    print("Eligible pairs:", ", ".join(eligible), flush=True)
    return eligible


def _run_window(args: tuple[str, datetime, datetime, list[str], pd.Series]) -> dict[str, Any]:
    label, win_start, win_end, eligible_syms, dom_series = args
    t0 = time.perf_counter()
    entries = load_watchlist(Path("config/watchlist.yaml"))
    store = ParquetBarStore(STORE_3Y_DIR)
    warmup_start = win_start - timedelta(hours=220)

    insts: dict[str, Instrument] = {}
    dfs: dict[str, pd.DataFrame] = {}
    for e in entries:
        sym = e.instrument.symbol
        if sym not in eligible_syms:
            continue
        df = store.load_dataframe(e.instrument, e.timeframe)
        if df.empty:
            continue
        sliced = df[(df["timestamp"] >= pd.Timestamp(warmup_start)) & (df["timestamp"] <= pd.Timestamp(win_end))].reset_index(drop=True)
        if len(sliced) >= 500:
            insts[sym] = e.instrument
            dfs[sym] = sliced

    model = MetaLabelerModel.load(Path("config/meta_labeler_weights.json"))
    multi = MultiPodStrategy(
        [
            SupertrendADXStrategy(SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)),
            ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h")),
        ],
        strategy_id="multipod_st_chand",
    )
    meta = MetaLabeledStrategy(
        multi,
        model,
        MetaLabelFilterConfig(min_probability=0.38, high_conviction_probability=0.52, base_risk_pct=0.03),
    )
    strat = EthBtcFilteredStrategy(meta, dom_series, long_scale=0.5)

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
    s = PortfolioBacktestEngine(strat, rm, cfg).run(insts, dfs).summary()
    s["label"] = label
    s["pairs"] = len(insts)
    s["calmar"] = round(s["total_return_pct"] / max(s["max_drawdown_pct"], 0.1), 2)
    s["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return s


def main() -> int:
    print("Step 1: Syncing 3 years (~1,105 days) of Bybit 1h OHLCV + 4h ETH/BTC...", flush=True)
    eligible = asyncio.run(sync_3year_bars(1105))
    dom_series = fetch_ethbtc_4h_series(1125)
    print(f"Loaded {len(dom_series)} ETHBTC 4h bars ({dom_series.mean()*100:.1f}% BTC_DOMINANCE).", flush=True)

    now = utc_now()
    y3_start = now - timedelta(days=365)
    y2_start = now - timedelta(days=730)
    y1_start = now - timedelta(days=1095)

    jobs = [
        ("Year 1 (2023-12 -> 2024-12) [OOS]", y1_start, y2_start, eligible, dom_series),
        ("Year 2 (2024-12 -> 2025-12) [OOS]", y2_start, y3_start, eligible, dom_series),
        ("Year 3 (2025-12 -> 2026-12) [Cur]", y3_start, now, eligible, dom_series),
        ("Full 3-Year Continuous (2023-2026)", y1_start, now, eligible, dom_series),
    ]

    print("\nStep 2: Running 4-worker parallel 3-Year Multi-Regime Stress Test...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_window, jobs))

    print("\n" + "=" * 126, flush=True)
    print(f"3-YEAR MULTI-REGIME STRESS TEST ({results[0]['pairs']} Mature Pairs, Live MultiPod+Meta(0.38)+0.5x ETH/BTC, 3 Slots / 2 Dir)", flush=True)
    print("=" * 126, flush=True)
    for r in results:
        print(
            f"  {r['label']:36s} | Final=${r['final_equity']:9.2f} | Ret={r['total_return_pct']:+8.2f}% | "
            f"MaxDD={r['max_drawdown_pct']:5.2f}% | Calmar={r['calmar']:5.2f} | Sharpe={r['sharpe_ratio']:+5.2f} | "
            f"PF={r['profit_factor']:4.2f} | Win={r['win_rate_pct']:4.1f}% | Trades={r['trade_count']:4d} ({r['elapsed_s']}s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
