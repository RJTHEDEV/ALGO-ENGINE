"""1-Year 33-Pair Backtest: Does an ETH/BTC 4h Alt-Season Filter improve MultiPod Preset 2?"""

from __future__ import annotations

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
from core.models import Instrument, Position, Signal, SignalAction
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.meta_labeler import MetaLabeledStrategy, MetaLabelerModel, MetaLabelFilterConfig
from strategy.multi_pod import MultiPodStrategy


def fetch_ethbtc_4h_series(days: int = 380) -> pd.Series:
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
    def __init__(self, inner: BaseStrategy, btc_dom_series: pd.Series, long_scale: float) -> None:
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
            if self._scale <= 0.0:
                return None
            cur_r = sig.target_risk_pct or 0.03
            return sig.model_copy(update={"target_risk_pct": cur_r * self._scale})
        return sig


def _run_one(args: tuple[str, float, pd.Series]) -> dict[str, Any]:
    label, scale, dom_series = args
    t0 = time.perf_counter()
    entries = load_watchlist(Path("config/watchlist.yaml"))
    store = ParquetBarStore(Path("data_store/parquet"))
    insts, dfs = {}, {}
    for e in entries:
        df = store.load_dataframe(e.instrument, e.timeframe)
        if not df.empty:
            insts[e.instrument.symbol] = e.instrument
            dfs[e.instrument.symbol] = df

    model = MetaLabelerModel.load(Path("config/meta_labeler_weights.json"))
    multi = MultiPodStrategy(
        [
            SupertrendADXStrategy(SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)),
            ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h")),
        ],
        strategy_id="multipod_st_chand",
    )
    base_meta: BaseStrategy = MetaLabeledStrategy(
        multi,
        model,
        MetaLabelFilterConfig(min_probability=0.34, high_conviction_probability=0.48, base_risk_pct=0.03),
    )
    strat = base_meta if scale == 1.0 else EthBtcFilteredStrategy(base_meta, dom_series, scale)
    rm = RiskManager(
        RiskConfig(
            max_open_positions=5,
            max_same_direction_positions=3,
            max_portfolio_leverage=3.75,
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
    s["calmar"] = round(s["total_return_pct"] / max(s["max_drawdown_pct"], 0.1), 2)
    s["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return s


def main() -> int:
    print("Fetching 380d ETHBTC 4h series from Bybit Spot...", flush=True)
    dom_series = fetch_ethbtc_4h_series(380)
    print(f"Loaded {len(dom_series)} ETHBTC 4h bars ({dom_series.mean()*100:.1f}% BTC_DOMINANCE).", flush=True)
    jobs = [
        ("Baseline (No ETH/BTC filter)", 1.0, dom_series),
        ("Halve Alt LONGs in BTC_DOMINANCE (0.5x)", 0.5, dom_series),
        ("Block Alt LONGs in BTC_DOMINANCE (0.0x)", 0.0, dom_series),
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for s in pool.map(_run_one, jobs):
            print(
                f"  {s['label']:42s} | Final=${s['final_equity']:8.2f} | Ret={s['total_return_pct']:+7.2f}% | "
                f"MaxDD={s['max_drawdown_pct']:5.2f}% | Calmar={s['calmar']:5.2f} | Sharpe={s['sharpe_ratio']:+5.2f} | "
                f"PF={s['profit_factor']:4.2f} | Win={s['win_rate_pct']:4.1f}% | Trades={s['trade_count']:4d} ({s['elapsed_s']}s)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
