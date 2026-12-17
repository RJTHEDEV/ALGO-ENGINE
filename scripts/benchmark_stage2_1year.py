"""Fast 1-Year Beta-Neutral Stat-Arb (Pod B) Benchmark across all 23 cached Bybit pairs."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import Instrument, Position, SignalAction
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from strategy.beta_neutral_stat_arb import BetaNeutralStatArbConfig, BetaNeutralStatArbStrategy


def simulate_pod_b(
    instruments: dict[str, Instrument],
    dfs: dict[str, pd.DataFrame],
    cfg: BetaNeutralStatArbConfig,
    *,
    initial_capital: float = 1_000.0,
    fee_bps_per_side: float = 4.0,  # 2 bps maker + 2 bps slippage
    gross_leverage: float = 1.6,  # 0.8x long + 0.8x short beta-neutral book
) -> dict[str, Any]:
    """Zero-lookahead 1-year simulation of BetaNeutralStatArbStrategy with exact equity & market-beta audit."""
    strat = BetaNeutralStatArbStrategy(cfg)
    symbols = sorted(dfs.keys())

    # Align close prices onto common hourly index
    close_frame = pd.DataFrame(
        {sym: dfs[sym].set_index("timestamp")["close"].astype(float) for sym in symbols}
    ).sort_index()
    # Keep timestamps where at least 8 pairs have valid prices
    close_frame = close_frame.dropna(thresh=8)
    ts_index = close_frame.index

    # Fast slice lookup: map timestamp -> row pos per symbol
    df_by_sym_indexed = {sym: dfs[sym].set_index("timestamp") for sym in symbols}
    fee_rate = fee_bps_per_side / 10_000.0

    cash = initial_capital
    positions: dict[str, Position] = {}
    eq_series: list[float] = []
    mkt_rets: list[float] = []
    port_rets: list[float] = []
    trade_pnls: list[float] = []

    warmup = strat.lookback_bars + 5
    prev_eq = initial_capital

    for i in range(warmup, len(ts_index) - 1):
        ts = ts_index[i].to_pydatetime()
        next_ts = ts_index[i + 1]
        cur_row = close_frame.iloc[i]
        next_row = close_frame.iloc[i + 1]

        # Mark-to-market current equity
        upl = 0.0
        for sym, pos in positions.items():
            px = float(cur_row.get(sym, np.nan))
            if np.isfinite(px) and px > 0:
                upl += (px - pos.avg_entry_price) * pos.quantity
        equity = cash + upl
        eq_series.append(equity)

        # Track hourly portfolio return vs equal-weighted crypto market return
        if i > warmup:
            pr = (equity - prev_eq) / max(prev_eq, 1e-8)
            prev_row = close_frame.iloc[i - 1]
            mr_vals = ((cur_row - prev_row) / prev_row).dropna().to_numpy(dtype=float)
            if len(mr_vals) >= 4:
                port_rets.append(pr)
                mkt_rets.append(float(np.mean(mr_vals)))
        prev_eq = equity

        if not strat.should_rebalance(ts):
            continue

        # Build causal trailing window up to ts (zero lookahead)
        window_start = ts_index[max(0, i - strat.lookback_bars - 10)]
        bars_slice: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            sub = df_by_sym_indexed[sym].loc[window_start : ts_index[i]]
            if len(sub) >= strat.lookback_bars:
                bars_slice[sym] = sub.reset_index()

        sigs = strat.generate_rebalance_signals(
            instruments=instruments,
            bars_by_symbol=bars_slice,
            open_positions=positions,
            timestamp=ts,
            force=True,
        )
        if not sigs:
            continue

        # Execute exits first at next bar open/close proxy (causal)
        for sig in sigs:
            sym = sig.instrument.symbol
            exec_px = float(next_row.get(sym, np.nan))
            if not np.isfinite(exec_px) or exec_px <= 0:
                continue
            if sig.action == SignalAction.FLAT and sym in positions:
                pos = positions.pop(sym)
                gross = (exec_px - pos.avg_entry_price) * pos.quantity
                fee = abs(pos.quantity) * exec_px * fee_rate
                net = gross - fee
                cash += net
                trade_pnls.append(net)

        # Size new entries with equal per-side beta-adjusted notional
        per_leg_notional = (equity * (gross_leverage * 0.5)) / max(cfg.top_k, 1)
        for sig in sigs:
            if sig.action not in {SignalAction.LONG, SignalAction.SHORT}:
                continue
            sym = sig.instrument.symbol
            if sym in positions:
                continue
            exec_px = float(next_row.get(sym, np.nan))
            if not np.isfinite(exec_px) or exec_px <= 0:
                continue
            beta = float(sig.metadata.get("beta", 1.0))
            inv_beta = float(np.clip(1.0 / max(beta, 0.5), 0.55, 1.45))
            leg_notional = per_leg_notional * inv_beta
            qty = leg_notional / exec_px
            signed_qty = qty if sig.action == SignalAction.LONG else -qty
            fee = abs(signed_qty) * exec_px * fee_rate
            cash -= fee
            positions[sym] = Position(
                instrument=instruments[sym],
                quantity=signed_qty,
                avg_entry_price=exec_px,
                market_price=exec_px,
                stop_loss=sig.stop_loss,
            )

    eq_arr = np.array(eq_series, dtype=float)
    final_eq = float(eq_arr[-1]) if len(eq_arr) else initial_capital
    ret_pct = (final_eq - initial_capital) / initial_capital * 100.0
    peaks = np.maximum.accumulate(eq_arr)
    dd_pct = float(np.max((peaks - eq_arr) / np.where(peaks > 0, peaks, 1.0)) * 100.0) if len(eq_arr) else 0.0
    pr_arr = np.array(port_rets, dtype=float)
    mr_arr = np.array(mkt_rets, dtype=float)
    sharpe = float(np.mean(pr_arr) / np.std(pr_arr, ddof=1) * np.sqrt(8760.0)) if len(pr_arr) > 2 and np.std(pr_arr) > 1e-12 else 0.0
    beta_mkt = float(np.cov(pr_arr, mr_arr, ddof=1)[0, 1] / np.var(mr_arr, ddof=1)) if len(mr_arr) > 2 and np.var(mr_arr) > 1e-12 else 0.0
    wins = [p for p in trade_pnls if p > 0]
    losses = [abs(p) for p in trade_pnls if p <= 0]
    pf = (sum(wins) / sum(losses)) if losses and sum(losses) > 0 else 0.0
    wr = (len(wins) / len(trade_pnls) * 100.0) if trade_pnls else 0.0
    return {
        "final_eq": final_eq,
        "ret_pct": ret_pct,
        "max_dd": dd_pct,
        "calmar": ret_pct / max(dd_pct, 0.1),
        "sharpe": sharpe,
        "mkt_beta": beta_mkt,
        "pf": pf,
        "win_rate": wr,
        "trades": len(trade_pnls),
    }


def main() -> None:
    t0 = time.perf_counter()
    entries = load_watchlist(Path("config/watchlist.yaml"))
    store = ParquetBarStore(Path("data_store/parquet"))
    insts, dfs = {}, {}
    for e in entries:
        df = store.load_dataframe(e.instrument, e.timeframe)
        if not df.empty:
            insts[e.instrument.symbol] = e.instrument
            dfs[e.instrument.symbol] = df

    configs = [
        ("Pod B (120h Mom, 12h Rebal, Top2/Bot2, Hyst=3)", BetaNeutralStatArbConfig(momentum_lookback_bars=120, rebalance_hours=12, top_k=2, bottom_k=2, rank_hysteresis=3)),
        ("Pod B (168h Mom, 24h Rebal, Top2/Bot2, Hyst=4)", BetaNeutralStatArbConfig(momentum_lookback_bars=168, rebalance_hours=24, top_k=2, bottom_k=2, rank_hysteresis=4)),
        ("Pod B (72h Mom,  24h Rebal, Top3/Bot3, Hyst=4)", BetaNeutralStatArbConfig(momentum_lookback_bars=72, rebalance_hours=24, top_k=3, bottom_k=3, rank_hysteresis=4)),
        ("Pod B (168h Mom, 24h Rebal, Pure Rev=0.0, Hyst=4)", BetaNeutralStatArbConfig(momentum_lookback_bars=168, rebalance_hours=24, reversion_penalty_weight=0.0, top_k=2, bottom_k=2, rank_hysteresis=4)),
    ]

    print("=" * 128)
    print(f"1-YEAR STAGE 2 BENCHMARK — Pod B Beta-Neutral Stat-Arb ({len(insts)} Pairs, $1,000 Start, 4bps/side)")
    print("=" * 128)
    for label, cfg in configs:
        r = simulate_pod_b(insts, dfs, cfg)
        print(
            f"  {label:50s} | Final=${r['final_eq']:7.2f} | Ret={r['ret_pct']:+7.2f}% | "
            f"MaxDD={r['max_dd']:5.2f}% | Sharpe={r['sharpe']:+5.2f} | Beta={r['mkt_beta']:+5.2f} | "
            f"PF={r['pf']:4.2f} | Win={r['win_rate']:4.1f}% | Tr={r['trades']:3d}"
        )
    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
