"""1-Year 23-Pair MultiPod Drawdown-Compression Sweep."""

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
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.meta_labeler import MetaLabeledStrategy, MetaLabelerModel, MetaLabelFilterConfig
from strategy.multi_pod import MultiPodStrategy

PRESETS: list[dict[str, Any]] = [
    {"label": "0. Baseline MultiPod (V0.80 R4.5% S90% P0.34)", "vol": 0.80, "risk": 0.045, "dd_thr": 0.08, "slot": 0.90, "min_p": 0.34},
    {"label": "1. Balanced (V0.60 R3.5% DD5% S75% P0.36)", "vol": 0.60, "risk": 0.035, "dd_thr": 0.05, "slot": 0.75, "min_p": 0.36},
    {"label": "2. Conservative (V0.55 R3.0% DD5% S75% P0.34)", "vol": 0.55, "risk": 0.030, "dd_thr": 0.05, "slot": 0.75, "min_p": 0.34},
    {"label": "3. Strict Meta (V0.60 R3.0% DD5% S60% P0.38)", "vol": 0.60, "risk": 0.030, "dd_thr": 0.05, "slot": 0.60, "min_p": 0.38},
    {"label": "4. Low-DD Grinder (V0.45 R2.5% DD5% S60% P0.38)", "vol": 0.45, "risk": 0.025, "dd_thr": 0.05, "slot": 0.60, "min_p": 0.38},
]


def _run_preset(p: dict[str, Any]) -> dict[str, Any]:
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
    strat = MetaLabeledStrategy(
        multi,
        model,
        MetaLabelFilterConfig(
            min_probability=p["min_p"],
            high_conviction_probability=p["min_p"] + 0.14,
            base_risk_pct=p["risk"],
        ),
    )
    rm = RiskManager(
        RiskConfig(
            max_open_positions=3,
            max_same_direction_positions=2,
            max_portfolio_leverage=3.0,
            max_risk_per_trade_pct=p["risk"],
            max_position_equity_pct=p["slot"],
            max_daily_drawdown_pct=0.10,
            soft_drawdown_throttle_pct=p["dd_thr"],
            throttle_scale=0.50,
            max_correlation=0.75,
            correlation_scale=0.50,
            vol_target_enabled=True,
            target_annual_vol=p["vol"],
        )
    )
    cfg = PortfolioBacktestConfig(initial_capital=1_000.0, use_maker_fees=True, max_lookback_window=200)
    res = PortfolioBacktestEngine(strat, rm, cfg).run(insts, dfs)
    s = res.summary()
    s["label"] = p["label"]
    s["calmar"] = round(s["total_return_pct"] / max(s["max_drawdown_pct"], 0.1), 2)
    s["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return s


def main() -> None:
    print("Running 1-Year 23-Pair MultiPod Drawdown Sweep (5 presets)...")
    with ProcessPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(_run_preset, PRESETS))

    print("\n" + "=" * 128)
    print("1-YEAR MULTIPOD DRAWDOWN SWEEP (23 Pairs, $1,000 Start, 2bps Maker)")
    print("=" * 128)
    for r in results:
        print(
            f"  {r['label']:48s} | Final=${r['final_equity']:8.2f} | Ret={r['total_return_pct']:+7.2f}% | "
            f"MaxDD={r['max_drawdown_pct']:5.2f}% | Calmar={r['calmar']:5.2f} | Sharpe={r['sharpe_ratio']:+5.2f} | "
            f"PF={r['profit_factor']:4.2f} | Win={r['win_rate_pct']:4.1f}% | Trades={r['trade_count']:4d}"
        )


if __name__ == "__main__":
    main()
