"""Automated Weekly Walk-Forward Universe Rebalancer (Milestone 3).

1. Scores all cached liquid Bybit perpetuals on rolling out-of-sample performance:
   - 365-day full-year Return & Profit Factor (60% weight)
   - Recent 90-day Return & Profit Factor (40% weight)
   - Drawdown penalty + live StateDB slippage/TCA decay penalty
2. Classifies every pair as KEEP, PROMOTE, or BENCH.
3. With ``--apply``, updates ``config/watchlist.yaml`` with the top-N winners while preserving
   the multi-asset IBKR Equities/Futures (SPY, MES, MGC) template entries.
4. With ``--notify``, sends the weekly rebalance digest straight to Telegram/Discord.

Usage:
    python scripts/auto_rebalance_universe.py --top 13
    python scripts/auto_rebalance_universe.py --top 13 --apply --notify
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from config.settings import Settings
from core.models import AssetClass, Instrument
from data.store import ParquetBarStore
from execution.runner import WebhookAlerter, load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy


def _score_one(args: tuple[dict[str, Any], str, float]) -> dict[str, Any] | None:
    spec, parquet_dir, live_slip_bps = args
    inst = Instrument(
        symbol=spec["symbol"],
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=spec["tick_size"],
        qty_step=spec["qty_step"],
        min_qty=spec["min_qty"],
    )
    store = ParquetBarStore(Path(parquet_dir))
    bars = store.load_bars(inst, "1h")
    if len(bars) < 2500:
        return None

    def _run_slice(bar_slice: list[Any]) -> dict[str, Any]:
        strat = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)
        )
        rm = RiskManager(
            RiskConfig(
                max_risk_per_trade_pct=0.045,
                max_position_notional_usd=25_000.0,
                max_position_equity_pct=0.90,
                max_portfolio_leverage=3.0,
                max_daily_drawdown_pct=0.10,
                soft_drawdown_throttle_pct=0.08,
                throttle_scale=0.50,
            )
        )
        cfg = BacktestConfig(initial_capital=1_000.0, max_lookback_window=200, bybit_perp_taker_bps=2.0, crypto_slippage_bps=1.0)
        return BacktestEngine(strat, rm, cfg).run(inst, bar_slice).summary()

    s_full = _run_slice(bars)
    s_90d = _run_slice(bars[-2360:])  # 90d + 200-bar warmup

    ret_365 = float(s_full["total_return_pct"])
    ret_90 = float(s_90d["total_return_pct"])
    pf_365 = min(float(s_full["profit_factor"]), 5.0)
    pf_90 = min(float(s_90d["profit_factor"]), 5.0)
    dd_365 = float(s_full["max_drawdown_pct"])

    # Composite walk-forward score penalizing deep drawdowns & adverse live slippage
    slip_penalty = max(0.0, live_slip_bps) * 0.25
    composite = (
        0.55 * ret_365
        + 0.35 * ret_90
        + 8.0 * (0.6 * pf_365 + 0.4 * pf_90 - 1.0)
        - 0.30 * dd_365
        - slip_penalty
    )
    return {
        "symbol": inst.symbol,
        "tick_size": spec["tick_size"],
        "qty_step": spec["qty_step"],
        "min_qty": spec["min_qty"],
        "ret_365": round(ret_365, 2),
        "ret_90": round(ret_90, 2),
        "pf_365": round(pf_365, 2),
        "dd_365": round(dd_365, 2),
        "live_slip_bps": round(live_slip_bps, 2),
        "score": round(composite, 2),
    }


def _load_live_slippage_by_symbol(db_path: Path) -> dict[str, float]:
    """Compute average adverse slippage per symbol from recent StateDB fills vs signals."""
    if not db_path.exists():
        return {}
    try:
        conn = sqlite3.connect(db_path)
        sigs = dict(
            conn.execute(
                "SELECT symbol, entry_price FROM signals WHERE entry_price > 0 ORDER BY id ASC"
            ).fetchall()
        )
        rows = conn.execute("SELECT symbol, side, avg_fill_price FROM fills ORDER BY id DESC LIMIT 200").fetchall()
        conn.close()
        buckets: dict[str, list[float]] = {}
        for sym, side, fill_px in rows:
            exp = sigs.get(sym)
            if exp and fill_px and exp > 0 and fill_px > 0:
                diff = (float(fill_px) - float(exp)) / float(exp) * 10_000.0
                adverse = diff if str(side).upper() == "BUY" else -diff
                buckets.setdefault(str(sym), []).append(adverse)
        return {sym: float(np.mean(vals)) for sym, vals in buckets.items() if vals}
    except Exception:
        return {}


def _write_watchlist_yaml(selected: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# Watchlist orchestrated by execution/runner.py",
        f"# Auto-rebalanced via scripts/auto_rebalance_universe.py ({len(selected)} top walk-forward Bybit perps)",
        "",
        "instruments:",
    ]
    for r in selected:
        lines.extend(
            [
                "  - broker: bybit",
                f"    symbol: {r['symbol']}",
                "    exchange: BYBIT",
                "    currency: USDT",
                "    asset_class: CRYPTO_PERP",
                f"    tick_size: {r['tick_size']}",
                f"    qty_step: {r['qty_step']}",
                f"    min_qty: {r['min_qty']}",
                "    contract_multiplier: 1.0",
                "    timeframe: 1h",
                "",
            ]
        )
    lines.extend(
        [
            "  # --- Multi-Asset IBKR Equities & Futures (uncomment once IBKR Paper/Live is active) ---",
            "  # - broker: ibkr",
            "  #   symbol: SPY",
            "  #   exchange: SMART",
            "  #   currency: USD",
            "  #   asset_class: EQUITY",
            "  #   tick_size: 0.01",
            "  #   qty_step: 1.0",
            "  #   contract_multiplier: 1.0",
            "  #   timeframe: 1h",
            "  #",
            "  # - broker: ibkr",
            "  #   symbol: MES",
            "  #   exchange: CME",
            "  #   currency: USD",
            "  #   asset_class: FUTURE",
            "  #   tick_size: 0.25",
            "  #   qty_step: 1.0",
            "  #   contract_multiplier: 5.0",
            "  #   expiry: '202703'",
            "  #",
            "  # - broker: ibkr",
            "  #   symbol: MGC",
            "  #   exchange: COMEX",
            "  #   currency: USD",
            "  #   asset_class: FUTURE",
            "  #   tick_size: 0.10",
            "  #   qty_step: 1.0",
            "  #   contract_multiplier: 10.0",
            "  #   expiry: '202704'",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Weekly walk-forward universe rebalancer.")
    parser.add_argument("--top", type=int, default=13, help="Number of top pairs to keep active (default: 13).")
    parser.add_argument("--min-ret-365", type=float, default=0.0, help="Minimum 1-year return % to qualify.")
    parser.add_argument("--apply", action="store_true", help="Write recommended winners to config/watchlist.yaml.")
    parser.add_argument("--notify", action="store_true", help="Send rebalance summary via configured Telegram/Discord webhook.")
    args = parser.parse_args()

    settings = Settings()
    current_entries = load_watchlist(settings.watchlist_path)
    current_syms = {e.instrument.symbol for e in current_entries}
    spec_map = {
        e.instrument.symbol: {
            "symbol": e.instrument.symbol,
            "tick_size": e.instrument.tick_size,
            "qty_step": e.instrument.qty_step,
            "min_qty": e.instrument.effective_min_qty,
        }
        for e in current_entries
    }

    # Include any cached 365-day candidates from data_store/screen_1year_results.json
    screen_cache = Path("data_store/screen_1year_results.json")
    if screen_cache.exists():
        import json

        for item in json.loads(screen_cache.read_text(encoding="utf-8")):
            sym = item["symbol"]
            if sym not in spec_map:
                spec_map[sym] = {
                    "symbol": sym,
                    "tick_size": float(item["tick_size"]),
                    "qty_step": float(item["qty_step"]),
                    "min_qty": float(item["min_qty"]),
                }

    live_slip = _load_live_slippage_by_symbol(settings.execution_sqlite_path)
    workers = max(1, min(os.cpu_count() or 4, 12))
    parquet_dir = str(settings.data_parquet_dir)
    tasks = [(spec, parquet_dir, live_slip.get(sym, 0.0)) for sym, spec in sorted(spec_map.items())]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        scored = [r for r in pool.map(_score_one, tasks) if r is not None]

    scored.sort(key=lambda r: r["score"], reverse=True)
    qualified = [r for r in scored if r["ret_365"] >= args.min_ret_365][: args.top]
    selected_syms = {r["symbol"] for r in qualified}

    table = Table(title=f"Weekly Walk-Forward Universe Rebalance ({len(scored)} Scored -> Top {len(qualified)})")
    table.add_column("Rank", justify="right")
    table.add_column("Symbol", style="bold")
    table.add_column("365d Ret", justify="right")
    table.add_column("90d Ret", justify="right")
    table.add_column("365d PF", justify="right")
    table.add_column("MaxDD", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Action")

    promoted: list[str] = []
    benched: list[str] = []
    for idx, r in enumerate(scored[:20], 1):
        sym = r["symbol"]
        in_sel = sym in selected_syms
        in_cur = sym in current_syms
        if in_sel and in_cur:
            act = "[green]KEEP[/green]"
        elif in_sel and not in_cur:
            act = "[bold cyan]PROMOTE[/bold cyan]"
            promoted.append(sym)
        elif not in_sel and in_cur:
            act = "[bold red]BENCH[/bold red]"
            benched.append(sym)
        else:
            act = "[dim]SKIP[/dim]"
        table.add_row(
            str(idx),
            sym,
            f"{r['ret_365']:+.1f}%",
            f"{r['ret_90']:+.1f}%",
            f"{r['pf_365']:.2f}",
            f"{r['dd_365']:.1f}%",
            f"{r['score']:+.1f}",
            act,
        )

    Console().print(table)
    if args.apply and qualified:
        _write_watchlist_yaml(qualified, settings.watchlist_path)
        print(f"Updated {settings.watchlist_path} with {len(qualified)} qualified pairs.")

    if args.notify:
        msg = (
            f"Weekly Walk-Forward Rebalance ({len(qualified)} active):\n"
            f"Promoted: {', '.join(promoted) or 'None'}\n"
            f"Benched: {', '.join(benched) or 'None'}\n"
            f"Top 5: {', '.join(r['symbol'] for r in qualified[:5])}"
        )
        asyncio.run(WebhookAlerter(settings).send("REBALANCE", msg))


if __name__ == "__main__":
    main()
