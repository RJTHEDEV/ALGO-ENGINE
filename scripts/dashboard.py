"""Live auto-refreshing Rich terminal dashboard reading StateDB (read-only).

Usage:
    python scripts/dashboard.py               # Live refresh every 5s (Ctrl+C to exit)
    python scripts/dashboard.py --once        # Print one snapshot and exit
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings
from execution.state_db import StateDB
from execution.telemetry import TelemetryAnalyzer


async def _fetch_dashboard_data(db_path: Path, hours: int = 24) -> dict:
    report = await TelemetryAnalyzer(db_path).generate_report(window_hours=hours)
    db = StateDB(db_path)
    if not db_path.exists():
        return {"report": report, "orders": [], "decisions": [], "heartbeat": None}

    orders = await db.get_recent_orders(limit=8)
    decisions = await db.get_risk_decisions(limit=8)
    heartbeat = await db.get_latest_heartbeat()
    return {"report": report, "orders": orders, "decisions": decisions, "heartbeat": heartbeat}


def _render_dashboard(data: dict, settings: Settings) -> Layout:
    report = data["report"]
    hb = data["heartbeat"]

    layout = Layout()
    layout.split_column(
        Layout(name="header", size=7),
        Layout(name="body"),
    )
    layout["body"].split_row(
        Layout(name="orders"),
        Layout(name="decisions"),
    )

    # Header panel
    hb_status = hb["status"] if hb else "NO HEARTBEAT"
    hb_age = "N/A"
    if hb and hb.get("timestamp"):
        try:
            hb_dt = datetime.fromisoformat(hb["timestamp"])
            age_s = int((datetime.now(timezone.utc) - hb_dt).total_seconds())
            hb_age = f"{age_s}s ago"
        except Exception:
            hb_age = hb["timestamp"]

    status_color = "green" if hb_status in {"OK", "STARTED"} else "red"
    eq_color = "green" if report.equity_change_pct >= 0 else "red"

    header_text = Text()
    header_text.append("ALGO-ENGINE LIVE DASHBOARD  ", style="bold cyan")
    header_text.append(f"[{hb_status} | {hb_age}]\n", style=f"bold {status_color}")
    header_text.append(f"Equity: ${report.latest_equity:,.2f} ", style="bold white")
    header_text.append(f"({report.equity_change_pct:+.2f}% / 24h)  ", style=f"bold {eq_color}")
    header_text.append(
        f"| Open Pos: {hb['open_positions'] if hb else 0}/{settings.risk_max_open_positions}  "
        f"| Max Lev: {settings.risk_max_portfolio_leverage:.1f}x  "
        f"| Kill Switch: -{settings.risk_max_daily_drawdown_pct:.0%}\n",
        style="white",
    )
    header_text.append(
        f"24h Signals: {report.total_signals} | Approved: {report.approved_decisions} | "
        f"Rejected: {report.rejected_decisions} | Fills: {report.total_fills} | "
        f"Avg Slip: {report.avg_slippage_bps:+.2f} bps | Uptime: {report.uptime_pct:.1f}%",
        style="dim",
    )
    layout["header"].update(Panel(header_text, border_style="cyan"))

    # Orders table
    ord_table = Table(title="Recent Orders", expand=True)
    ord_table.add_column("Time (UTC)", style="dim", width=16)
    ord_table.add_column("Symbol", style="bold")
    ord_table.add_column("Side")
    ord_table.add_column("Qty", justify="right")
    ord_table.add_column("Fill Px", justify="right")
    ord_table.add_column("Status")

    for o in data["orders"]:
        side_style = "green" if o["side"] == "BUY" else "red"
        ts_short = str(o["timestamp"])[:16].replace("T", " ")
        px = f"{o['avg_fill_price']:.4f}" if o.get("avg_fill_price") else "-"
        ord_table.add_row(
            ts_short,
            o["symbol"],
            f"[{side_style}]{o['side']}[/{side_style}]",
            f"{o['quantity']:.4g}",
            px,
            o["status"],
        )
    layout["orders"].update(Panel(ord_table, border_style="blue"))

    # Risk decisions table
    dec_table = Table(title="Recent Risk Gate Decisions", expand=True)
    dec_table.add_column("Time (UTC)", style="dim", width=16)
    dec_table.add_column("Symbol", style="bold")
    dec_table.add_column("Decision")
    dec_table.add_column("Reason", overflow="fold")

    for d in data["decisions"]:
        ts_short = str(d["timestamp"])[:16].replace("T", " ")
        approved = d["approved"] == 1
        badge = "[green]APPROVED[/green]" if approved else "[red]REJECTED[/red]"
        dec_table.add_row(ts_short, d["symbol"], badge, str(d["reason"])[:48])
    layout["decisions"].update(Panel(dec_table, border_style="magenta"))

    return layout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live Rich terminal dashboard for Algo-Engine.")
    parser.add_argument("--refresh", type=float, default=5.0, help="Refresh interval in seconds (default: 5).")
    parser.add_argument("--hours", type=int, default=24, help="Telemetry lookback window in hours (default: 24).")
    parser.add_argument("--db", type=Path, default=None, help="Path to SQLite StateDB.")
    parser.add_argument("--once", action="store_true", help="Render a single snapshot and exit.")
    args = parser.parse_args(argv)

    settings = Settings()
    db_path = args.db or settings.execution_sqlite_path
    console = Console()

    if args.once:
        data = asyncio.run(_fetch_dashboard_data(db_path, hours=args.hours))
        console.print(_render_dashboard(data, settings))
        return 0

    try:
        with Live(console=console, refresh_per_second=1, screen=True) as live:
            while True:
                data = asyncio.run(_fetch_dashboard_data(db_path, hours=args.hours))
                live.update(_render_dashboard(data, settings))
                time.sleep(args.refresh)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
