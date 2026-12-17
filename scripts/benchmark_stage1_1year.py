"""1-Year shared-capital benchmark: Baseline vs Stage 1 (Vol-Targeted Risk Parity + Quarter-Kelly)."""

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
from strategy.meta_labeler import MetaLabeledStrategy, MetaLabelerModel, MetaLabelFilterConfig

SCENARIOS: list[dict[str, Any]] = [
    {
        "label": "Baseline (Fixed 90% Slot, Linear Meta)",
        "vol_target": False,
        "target_vol": 0.60,
        "use_kelly": False,
    },
    {
        "label": "Stage 1A (Vol-Target 60% + Quarter-Kelly)",
        "vol_target": True,
        "target_vol": 0.60,
        "use_kelly": True,
    },
    {
        "label": "Stage 1B (Vol-Target 80% + Quarter-Kelly)",
        "vol_target": True,
        "target_vol": 0.80,
        "use_kelly": True,
    },
]


def _run_scenario(sc: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    entries = load_watchlist(Path("config/watchlist.yaml"))
    store = ParquetBarStore(Path("data_store/parquet"))
    insts, dfs = {}, {}
    for e in entries:
        df = store.load_dataframe(e.instrument, e.timeframe)
        if not df.empty:
            insts[e.instrument.symbol] = e.instrument
            dfs[e.instrument.symbol] = df

    base = SupertrendADXStrategy(
        SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)
    )
    model = MetaLabelerModel.load(Path("config/meta_labeler_weights.json"))
    strat = MetaLabeledStrategy(
        base,
        model,
        MetaLabelFilterConfig(
            min_probability=0.34,
            high_conviction_probability=0.48,
            base_risk_pct=0.045,
            use_kelly_sizing=sc["use_kelly"],
        ),
    )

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
            vol_target_enabled=sc["vol_target"],
            target_annual_vol=sc["target_vol"],
        )
    )
    cfg = PortfolioBacktestConfig(initial_capital=1_000.0, use_maker_fees=True, max_lookback_window=200)
    res = PortfolioBacktestEngine(strat, rm, cfg).run(insts, dfs)
    s = res.summary()
    s["label"] = sc["label"]
    s["pairs"] = len(insts)
    s["calmar"] = round(s["total_return_pct"] / max(s["max_drawdown_pct"], 0.1), 2)
    s["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return s


def main() -> None:
    print("Running 1-Year Stage 1 Portfolio Benchmark across cached watchlist pairs...")
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(_run_scenario, SCENARIOS))

    print("\n" + "=" * 124)
    print(f"1-YEAR STAGE 1 BENCHMARK ({results[0]['pairs']} Pairs, $1,000 Start, 2bps Maker)")
    print("=" * 124)
    for r in results:
        print(
            f"  {r['label']:42s} | Final=${r['final_equity']:8.2f} | Ret={r['total_return_pct']:+7.2f}% | "
            f"MaxDD={r['max_drawdown_pct']:5.2f}% | Calmar={r['calmar']:5.2f} | Sharpe={r['sharpe_ratio']:+5.2f} | "
            f"PF={r['profit_factor']:4.2f} | Win={r['win_rate_pct']:4.1f}% | Trades={r['trade_count']:3d}"
        )


if __name__ == "__main__":
    main()
