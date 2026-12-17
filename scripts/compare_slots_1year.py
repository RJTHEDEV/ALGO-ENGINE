"""1-Year shared-capital portfolio comparison: 3 Slots (3x) vs 5 Slots (3x Diluted) vs 5 Slots (5x)
using Meta-Labeled SupertrendADX across all 13 active watchlist pairs.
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
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.meta_labeler import MetaLabeledStrategy, MetaLabelerModel, MetaLabelFilterConfig

SCENARIOS: list[dict[str, Any]] = [
    {
        "label": "3 Slots | 3.0x (Current: 90%/slot, 2/dir)",
        "max_pos": 3,
        "max_dir": 2,
        "slot_pct": 0.90,
        "max_lev": 3.0,
        "risk_pct": 0.045,
    },
    {
        "label": "5 Slots | 3.0x Diluted (55%/slot, 3/dir)",
        "max_pos": 5,
        "max_dir": 3,
        "slot_pct": 0.55,
        "max_lev": 3.0,
        "risk_pct": 0.030,
    },
    {
        "label": "5 Slots | 5.0x Aggressive (90%/slot, 3/dir)",
        "max_pos": 5,
        "max_dir": 3,
        "slot_pct": 0.90,
        "max_lev": 5.0,
        "risk_pct": 0.045,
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
        MetaLabelFilterConfig(min_probability=0.34, high_conviction_probability=0.48, base_risk_pct=sc["risk_pct"]),
    )

    rm = RiskManager(
        RiskConfig(
            max_open_positions=sc["max_pos"],
            max_same_direction_positions=sc["max_dir"],
            max_portfolio_leverage=sc["max_lev"],
            max_risk_per_trade_pct=sc["risk_pct"],
            max_position_equity_pct=sc["slot_pct"],
            max_daily_drawdown_pct=0.10,
            soft_drawdown_throttle_pct=0.08,
            throttle_scale=0.50,
            max_correlation=0.75,
            correlation_scale=0.50,
        )
    )
    cfg = PortfolioBacktestConfig(initial_capital=1_000.0, use_maker_fees=True, max_lookback_window=200)
    res = PortfolioBacktestEngine(strat, rm, cfg).run(insts, dfs)
    s = res.summary()
    s["label"] = sc["label"]
    s["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return s


def main() -> None:
    print("Running 3-way 1-Year shared-capital portfolio comparison (Meta-Labeled SupertrendADX, 13 pairs)...")
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(_run_scenario, SCENARIOS))

    print("\n" + "=" * 116)
    print("1-YEAR SLOT & LEVERAGE COMPARISON — Meta-Labeled SupertrendADX (13 Pairs, $1,000 Start, 2bps Maker)")
    print("=" * 116)
    for r in results:
        print(
            f"  {r['label']:43s} | Final=${r['final_equity']:8.2f} | Ret={r['total_return_pct']:+7.2f}% | "
            f"MaxDD={r['max_drawdown_pct']:5.2f}% | Sharpe={r['sharpe_ratio']:+5.2f} | "
            f"PF={r['profit_factor']:4.2f} | Win={r['win_rate_pct']:4.1f}% | Trades={r['trade_count']:3d}"
        )


if __name__ == "__main__":
    main()
