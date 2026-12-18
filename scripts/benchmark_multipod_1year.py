"""1-Year 23-Pair Multi-Strategy Portfolio Benchmark.

Compares:
  1. SupertrendADX + Meta (current live baseline)
  2. SupertrendEnsemble + Meta (Trend + BB/RSI Mean-Reversion)
  3. Pod C LiquidationExhaustion standalone
  4. MultiPod: SupertrendADX+Meta (Pod A) + LiquidationExhaustion (Pod C)
  5. MultiPod: SupertrendADX+Meta (Pod A) + ChandelierTrend (Pod B2)
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.portfolio import PortfolioBacktestConfig, PortfolioBacktestEngine
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import (
    SupertrendADXConfig,
    SupertrendADXStrategy,
    SupertrendEnsembleConfig,
    SupertrendEnsembleStrategy,
)
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.liquidation_exhaustion import LiquidationExhaustionConfig, LiquidationExhaustionStrategy
from strategy.meta_labeler import MetaLabeledStrategy, MetaLabelerModel, MetaLabelFilterConfig
from strategy.multi_pod import MultiPodStrategy


def _make_strategy(kind: str) -> Any:
    model = MetaLabelerModel.load(Path("config/meta_labeler_weights.json"))
    meta_cfg = MetaLabelFilterConfig(min_probability=0.34, high_conviction_probability=0.48, base_risk_pct=0.045)
    pod_a = MetaLabeledStrategy(
        SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)
        ),
        model,
        meta_cfg,
    )
    pod_c = LiquidationExhaustionStrategy(LiquidationExhaustionConfig(entry_timeframe="1h", target_risk_pct=0.03))
    if kind == "st_meta":
        return pod_a
    if kind == "ens_meta":
        return MetaLabeledStrategy(
            SupertrendEnsembleStrategy(
                SupertrendEnsembleConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, trend_adx_min=20.0, range_adx_max=18.0)
            ),
            model,
            meta_cfg,
        )
    if kind == "pod_c":
        return pod_c
    if kind == "pod_a_plus_c":
        return MultiPodStrategy([pod_a, pod_c], strategy_id="multipod_st_liq")
    if kind == "pod_a_plus_chand":
        chand = MetaLabeledStrategy(
            ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h")),
            model,
            meta_cfg,
        )
        return MultiPodStrategy([pod_a, chand], strategy_id="multipod_st_chand")
    raise ValueError(kind)


SCENARIOS: list[tuple[str, str]] = [
    ("st_meta", "1. Supertrend+Meta (Current Live)"),
    ("ens_meta", "2. Ensemble(Trend+MeanRev)+Meta"),
    ("pod_c", "3. Pod C LiqSniper (Standalone)"),
    ("pod_a_plus_c", "4. MultiPod: ST+Meta + Pod C Liq"),
    ("pod_a_plus_chand", "5. MultiPod: ST+Meta + Chand+Meta"),
]


def _run_one(item: tuple[str, str]) -> dict[str, Any]:
    kind, label = item
    t0 = time.perf_counter()
    entries = load_watchlist(Path("config/watchlist.yaml"))
    store = ParquetBarStore(Path("data_store/parquet"))
    insts, dfs = {}, {}
    for e in entries:
        df = store.load_dataframe(e.instrument, e.timeframe)
        if not df.empty:
            insts[e.instrument.symbol] = e.instrument
            dfs[e.instrument.symbol] = df

    rm = RiskManager(
        RiskConfig(
            max_open_positions=3,
            max_same_direction_positions=2,
            max_portfolio_leverage=3.0,
            max_risk_per_trade_pct=0.045,
            max_position_equity_pct=0.90,
            max_daily_drawdown_pct=0.10,
            soft_drawdown_throttle_pct=0.08,
            throttle_scale=0.50,
            max_correlation=0.75,
            correlation_scale=0.50,
            vol_target_enabled=True,
            target_annual_vol=0.80,
        )
    )
    cfg = PortfolioBacktestConfig(initial_capital=1_000.0, use_maker_fees=True, max_lookback_window=200)
    res = PortfolioBacktestEngine(_make_strategy(kind), rm, cfg).run(insts, dfs)
    s = res.summary()
    s["label"] = label
    s["pairs"] = len(insts)
    s["calmar"] = round(s["total_return_pct"] / max(s["max_drawdown_pct"], 0.1), 2)
    s["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return s


def main() -> None:
    print("Running 1-Year 23-Pair Multi-Strategy Portfolio Benchmark...")
    with ProcessPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(_run_one, SCENARIOS))

    print("\n" + "=" * 124)
    print(f"1-YEAR MULTI-STRATEGY BENCHMARK ({results[0]['pairs']} Pairs, $1,000 Start, 2bps Maker, VolTarget=0.80)")
    print("=" * 124)
    for r in results:
        print(
            f"  {r['label']:36s} | Final=${r['final_equity']:8.2f} | Ret={r['total_return_pct']:+7.2f}% | "
            f"MaxDD={r['max_drawdown_pct']:5.2f}% | Calmar={r['calmar']:5.2f} | Sharpe={r['sharpe_ratio']:+5.2f} | "
            f"PF={r['profit_factor']:4.2f} | Win={r['win_rate_pct']:4.1f}% | Trades={r['trade_count']:3d} ({r['elapsed_s']}s)"
        )


if __name__ == "__main__":
    main()
