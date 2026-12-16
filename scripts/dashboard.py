"""Live auto-refreshing Rich terminal dashboard reading StateDB + live Bybit positions (read-only).

Usage:
    python scripts/dashboard.py               # Live refresh every 5s (Ctrl+C to exit)
    python scripts/dashboard.py --once        # Print one snapshot and exit
    python scripts/dashboard.py --offline     # Skip live broker position polling (StateDB only)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brokers.bybit_adapter import BybitAdapter
from config.settings import Settings
from core.models import Position
from execution.state_db import StateDB
from execution.telemetry import TelemetryAnalyzer

_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def _fmt_price(px: float) -> str:
    if px <= 0:
        return "-"
    if px >= 1000:
        return f"{px:,.2f}"
    if px >= 10:
        return f"{px:.3f}"
    if px >= 1:
        return f"{px:.4f}"
    return f"{px:.5f}"


def _sparkline(values: list[float], width: int = 24) -> str:
    if len(values) < 2:
        return "─" * min(width, 8)
    pts = values[-width:]
    lo, hi = min(pts), max(pts)
    if hi - lo <= 1e-12:
        return _SPARK_CHARS[3] * len(pts)
    return "".join(
        _SPARK_CHARS[min(len(_SPARK_CHARS) - 1, int((v - lo) / (hi - lo) * (len(_SPARK_CHARS) - 1)))]
        for v in pts
    )


def _kill_switch_bar(drawdown_pct: float, limit_pct: float, width: int = 16) -> Text:
    """Render a color-coded bar showing how much of the daily loss kill switch is used."""
    dd = max(0.0, drawdown_pct)
    ratio = min(1.0, dd / limit_pct) if limit_pct > 0 else 0.0
    filled = int(round(ratio * width))
    empty = width - filled
    color = "green" if ratio < 0.5 else ("yellow" if ratio < 0.8 else "bold red")
    txt = Text()
    txt.append("[", style="dim")
    txt.append("█" * filled, style=color)
    txt.append("░" * empty, style="dim")
    txt.append(f"] {dd * 100:.1f}%/{limit_pct * 100:.0f}%", style=color)
    return txt


async def _fetch_dashboard_data(
    db_path: Path,
    settings: Settings,
    *,
    hours: int = 24,
    fetch_live_positions: bool = True,
) -> dict[str, Any]:
    report = await TelemetryAnalyzer(db_path).generate_report(window_hours=hours)
    db = StateDB(db_path)

    orders: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    heartbeat: dict[str, Any] | None = None
    equity_series: list[float] = []

    if db_path.exists():
        orders = await db.get_recent_orders(limit=8)
        decisions = await db.get_risk_decisions(limit=6)
        heartbeat = await db.get_latest_heartbeat()
        async with aiosqlite.connect(db_path) as conn:
            cur = await conn.execute(
                "SELECT equity FROM heartbeats WHERE equity > 0 ORDER BY id DESC LIMIT 48"
            )
            rows = await cur.fetchall()
            equity_series = [float(r[0]) for r in reversed(rows)]

    positions: list[Position] = []
    live_pos_error: str | None = None
    if fetch_live_positions and settings.bybit_api_key.get_secret_value():
        bybit = BybitAdapter(settings)
        try:
            positions = await bybit.get_positions()
        except Exception as exc:
            live_pos_error = str(exc)[:60]
        finally:
            await bybit.disconnect()

    return {
        "report": report,
        "orders": orders,
        "decisions": decisions,
        "heartbeat": heartbeat,
        "equity_series": equity_series,
        "positions": positions,
        "live_pos_error": live_pos_error,
    }


def _render_dashboard(data: dict[str, Any], settings: Settings) -> Group:
    report = data["report"]
    hb = data["heartbeat"]
    positions: list[Position] = data["positions"]
    equity_series: list[float] = data["equity_series"]

    # 1. Header & Risk Status Panel
    hb_status = hb["status"] if hb else "NO HEARTBEAT"
    hb_age_s: int | None = None
    hb_age_str = "N/A"
    if hb and hb.get("timestamp"):
        try:
            hb_dt = datetime.fromisoformat(hb["timestamp"])
            hb_age_s = max(0, int((datetime.now(timezone.utc) - hb_dt).total_seconds()))
            hb_age_str = f"{hb_age_s}s ago"
        except Exception:
            hb_age_str = str(hb["timestamp"])

    if hb_status not in {"OK", "STARTED"} or (hb_age_s is not None and hb_age_s > 90):
        status_color = "bold red"
    elif hb_age_s is not None and hb_age_s > 30:
        status_color = "bold yellow"
    else:
        status_color = "bold green"

    total_upl = sum(p.unrealized_pnl for p in positions)
    total_notional = sum(p.notional_value for p in positions)
    eq = report.latest_equity
    used_lev = (total_notional / eq) if eq > 0 else 0.0
    drawdown_pct = max(0.0, -report.equity_change_pct / 100.0)
    open_count = len(positions) if positions else (hb["open_positions"] if hb else 0)

    eq_color = "bold green" if report.equity_change_pct >= 0 else "bold red"
    upl_color = "green" if total_upl >= 0 else "red"

    header = Text()
    header.append("ALGO-ENGINE LIVE DASHBOARD  ", style="bold cyan")
    header.append(f"[{hb_status} | {hb_age_str}]  ", style=status_color)
    header.append("Equity Curve: ", style="dim")
    header.append(_sparkline(equity_series), style="cyan")
    header.append("\n")

    header.append(f"Equity: ${eq:,.2f} ", style="bold white")
    header.append(f"({report.equity_change_pct:+.2f}% / 24h)  ", style=eq_color)
    header.append("Open UPL: ", style="dim")
    header.append(f"${total_upl:+.2f}  ", style=f"bold {upl_color}")
    header.append(f"| Open Pos: {open_count}/{settings.risk_max_open_positions}  ", style="white")
    header.append(f"| Lev: {used_lev:.2f}x/{settings.risk_max_portfolio_leverage:.1f}x\n", style="white")

    header.append("Daily Kill Switch: ", style="dim")
    header.append_text(_kill_switch_bar(drawdown_pct, settings.risk_max_daily_drawdown_pct))
    header.append(
        f"   | 24h Signals: {report.total_signals} | Approved: {report.approved_decisions} | "
        f"Rejected: {report.rejected_decisions} | Fills: {report.total_fills}\n",
        style="dim",
    )
    header.append(
        f"Avg Maker Slippage: {report.avg_slippage_bps:+.2f} bps  |  "
        f"24h Fees: ${report.total_commissions:.4f}  |  Uptime: {report.uptime_pct:.1f}%",
        style="dim",
    )
    header_panel = Panel(header, border_style="cyan")

    # 2. Live Open Positions Table (Full Width)
    pos_title = f"Live Open Positions ({len(positions)})"
    if data["live_pos_error"]:
        pos_title += f" [red](poll err: {data['live_pos_error']})[/red]"

    pos_table = Table(title=pos_title, expand=True, box=None, pad_edge=False)
    pos_table.add_column("Symbol", style="bold white", no_wrap=True)
    pos_table.add_column("Side", no_wrap=True)
    pos_table.add_column("Qty", justify="right", no_wrap=True)
    pos_table.add_column("Entry Px", justify="right", no_wrap=True)
    pos_table.add_column("Mark Px", justify="right", no_wrap=True)
    pos_table.add_column("Notional", justify="right", no_wrap=True)
    pos_table.add_column("Unrealized PnL", justify="right", no_wrap=True)

    if positions:
        for p in sorted(positions, key=lambda x: x.unrealized_pnl, reverse=True):
            is_long = p.quantity > 0
            side_txt = "[green]LONG[/green]" if is_long else "[red]SHORT[/red]"
            notional = p.notional_value
            pnl_pct = (p.unrealized_pnl / notional * 100.0) if notional > 0 else 0.0
            p_color = "green" if p.unrealized_pnl >= 0 else "red"
            pos_table.add_row(
                p.instrument.symbol,
                side_txt,
                f"{abs(p.quantity):.4g}",
                _fmt_price(p.avg_entry_price),
                _fmt_price(p.market_price),
                f"${notional:,.2f}",
                f"[{p_color}]${p.unrealized_pnl:+.3f} ({pnl_pct:+.2f}%)[/{p_color}]",
            )
    else:
        pos_table.add_row("[dim]No open positions[/dim]", "-", "-", "-", "-", "-", "-")
    pos_panel = Panel(pos_table, border_style="green")

    # 3. Recent Orders Table (Full Width — zero truncation)
    ord_table = Table(title="Recent Orders", expand=True, box=None, pad_edge=False)
    ord_table.add_column("Time (UTC)", style="dim", no_wrap=True)
    ord_table.add_column("Symbol", style="bold", no_wrap=True)
    ord_table.add_column("Side", no_wrap=True)
    ord_table.add_column("Qty", justify="right", no_wrap=True)
    ord_table.add_column("Fill Px", justify="right", no_wrap=True)
    ord_table.add_column("Status", no_wrap=True)
    ord_table.add_column("Risk / Note", style="dim", overflow="ellipsis")

    for o in data["orders"]:
        side_style = "green" if o["side"] == "BUY" else "red"
        ts_short = str(o["timestamp"])[:16].replace("T", " ")
        px = _fmt_price(float(o["avg_fill_price"])) if o.get("avg_fill_price") else "-"
        st_color = "green" if o["status"] == "FILLED" else ("red" if o["status"] == "REJECTED" else "yellow")
        ord_table.add_row(
            ts_short,
            o["symbol"],
            f"[{side_style}]{o['side']}[/{side_style}]",
            f"{o['quantity']:.4g}",
            px,
            f"[{st_color}]{o['status']}[/{st_color}]",
            str(o.get("risk_reason") or "")[:36],
        )
    ord_panel = Panel(ord_table, border_style="blue")

    # 4. Recent Risk Gate Decisions (Compact Full Width)
    dec_table = Table(title="Recent Risk Gate Decisions", expand=True, box=None, pad_edge=False)
    dec_table.add_column("Time (UTC)", style="dim", no_wrap=True)
    dec_table.add_column("Symbol", style="bold", no_wrap=True)
    dec_table.add_column("Decision", no_wrap=True)
    dec_table.add_column("Reason", overflow="ellipsis")

    for d in data["decisions"]:
        ts_short = str(d["timestamp"])[:16].replace("T", " ")
        badge = "[green]APPROVED[/green]" if d["approved"] == 1 else "[red]REJECTED[/red]"
        dec_table.add_row(ts_short, d["symbol"], badge, str(d["reason"]))
    dec_panel = Panel(dec_table, border_style="magenta")

    return Group(header_panel, pos_panel, ord_panel, dec_panel)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live Rich terminal dashboard for Algo-Engine.")
    parser.add_argument("--refresh", type=float, default=5.0, help="Refresh interval in seconds (default: 5).")
    parser.add_argument("--hours", type=int, default=24, help="Telemetry lookback window in hours (default: 24).")
    parser.add_argument("--db", type=Path, default=None, help="Path to SQLite StateDB.")
    parser.add_argument("--once", action="store_true", help="Render a single snapshot and exit.")
    parser.add_argument("--offline", action="store_true", help="Skip live Bybit position polling.")
    args = parser.parse_args(argv)

    settings = Settings()
    db_path = args.db or settings.execution_sqlite_path
    fetch_live = (not args.offline) and (args.db is None)
    console = Console()

    if args.once:
        data = asyncio.run(
            _fetch_dashboard_data(db_path, settings, hours=args.hours, fetch_live_positions=fetch_live)
        )
        console.print(_render_dashboard(data, settings))
        return 0

    try:
        with Live(console=console, refresh_per_second=1, screen=True) as live:
            while True:
                data = asyncio.run(
                    _fetch_dashboard_data(db_path, settings, hours=args.hours, fetch_live_positions=fetch_live)
                )
                live.update(_render_dashboard(data, settings))
                time.sleep(args.refresh)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
