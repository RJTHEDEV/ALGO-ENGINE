"""Replay recorded Bybit L2 OrderBook & TradeTicks through L2MakerScalperStrategy."""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from core.models import Instrument
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.l2_scalper import L2MakerScalperConfig, L2MakerScalperStrategy


def _replay_one(item: tuple[str, Instrument]) -> dict[str, Any]:
    sym, inst = item
    store = ParquetBarStore(Path("data_store/parquet"))
    snaps = store.load_orderbook_snapshots(inst)
    ticks = store.load_trade_ticks(inst)
    hrs = (snaps[-1].timestamp_utc - snaps[0].timestamp_utc).total_seconds() / 3600.0 if len(snaps) >= 2 else 0.0

    strat = L2MakerScalperStrategy(
        L2MakerScalperConfig(entry_timeframe="5m", trend_timeframe="15m", min_lead_lag_bps=0.0)
    )
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.02,
            max_position_equity_pct=0.75,
            max_portfolio_leverage=3.75,
            max_daily_drawdown_pct=0.10,
            duplicate_order_window_seconds=0,
        )
    )
    cfg = BacktestConfig(initial_capital=1_000.0, bybit_perp_taker_bps=2.0, crypto_slippage_bps=0.5)
    res = BacktestEngine(strat, rm, cfg).run_l2_replay(inst, snaps, ticks=ticks, eval_interval_seconds=5.0)
    s = res.summary()
    return {
        "sym": sym,
        "hrs": hrs,
        "n_snaps": len(snaps),
        "n_ticks": len(ticks),
        "summary": s,
    }


def main() -> int:
    entries = {e.instrument.symbol: e.instrument for e in load_watchlist(Path("config/watchlist.yaml"))}
    l2_dirs = sorted(p.parent.name for p in Path("data_store/parquet/l2").rglob("*.parquet"))
    if not l2_dirs:
        print("No L2 parquet files found under data_store/parquet/l2/")
        return 1

    jobs = [(sym, entries[sym]) for sym in l2_dirs if sym in entries]
    print("=" * 100, flush=True)
    print("REAL L2 ORDERBOOK + TRADE-TICK REPLAY (L2MakerScalperStrategy, 2bps Maker, alpha=0.85)", flush=True)
    print("=" * 100, flush=True)
    with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        futs = [pool.submit(_replay_one, j) for j in jobs]
        for fut in as_completed(futs):
            out = fut.result()
            s = out["summary"]
            print(
                f"  {out['sym']:10s} | {out['hrs']:5.1f}h ({out['n_snaps']:6d} L2 / {out['n_ticks']:6d} ticks) | "
                f"Ret={s['total_return_pct']:+6.2f}% | MaxDD={s['max_drawdown_pct']:5.2f}% | "
                f"PF={s['profit_factor']:4.2f} | Win={s['win_rate_pct']:4.1f}% | Trades={s['trade_count']:3d} | Fees=${s['total_fees']:.2f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
