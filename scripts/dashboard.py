"""Institutional full-viewport Rich terminal cockpit for Algo-Engine (strictly read-only).

Displays a 4-row responsive ``rich.layout.Layout`` + pinned footer bar:
  - Row 1: Compact muted Header (System, Capital & Risk, Microstructure & Execution) + Conditional Alert Banner
  - Row 2: Live Open Positions (Notional %Eq, SL Risk $, Liq, Age/Fund, UPL, OBI, Tox, BE lock)
  - Row 3: Split Panel — Execution Orders Lifecycle (Left) & Deduplicated Risk Gate / SL / Drift Events (Right)
  - Row 4: Watchlist Microstructure Matrix (Left) & Strategy Scorecard + 24h Equity Curve (Right)
  - Footer: UTC vs Local clock, StateDB last-write age, and non-blocking view hotkeys:
            [1] Overview  [2] Watchlist  [3] Orders  [R] Refresh  [Q] Quit

Usage:
    python scripts/dashboard.py               # Live full-viewport cockpit (5s refresh)
    python scripts/dashboard.py --once        # Print one snapshot and exit
    python scripts/dashboard.py --offline     # Skip live broker polling (StateDB only)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

logging.getLogger("ib_async").setLevel(logging.CRITICAL)
logging.getLogger("eventkit").setLevel(logging.CRITICAL)
logging.getLogger("brokers.ibkr_adapter").setLevel(logging.CRITICAL)

import aiosqlite
from rich.console import Console, Group, RenderableType
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brokers.bybit_adapter import BybitAdapter
from brokers.ibkr_adapter import IBKRAdapter
from config.settings import Settings
from core.models import Position, bars_to_dataframe, utc_now
from execution.runner import load_watchlist
from execution.telemetry import TelemetryAnalyzer
from strategy.crypto_algos import compute_pair_scanner_snapshot

_FALLBACK_SCAN_CACHE: tuple[float, dict[str, dict[str, Any]]] = (0.0, {})

_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def _sparkline(values: list[float], width: int = 32) -> str:
    if len(values) < 2:
        return "─" * min(width, 16)
    pts = values[-width:]
    lo, hi = min(pts), max(pts)
    if hi - lo < 1e-9:
        return "▄" * len(pts)
    return "".join(
        _SPARK_CHARS[min(len(_SPARK_CHARS) - 1, int((v - lo) / (hi - lo) * (len(_SPARK_CHARS) - 1)))]
        for v in pts
    )


def _kill_switch_bar(drawdown_pct: float, max_dd_pct: float, width: int = 14) -> Text:
    ratio = max(0.0, min(1.0, drawdown_pct / max(max_dd_pct, 1e-6)))
    filled = int(round(ratio * width))
    empty = width - filled
    color = "cyan" if ratio < 0.5 else ("yellow" if ratio < 0.75 else "bold red")
    bar = Text("[", style="dim")
    bar.append("█" * filled, style=color)
    bar.append("░" * empty, style="dim")
    bar.append(f"] {drawdown_pct * 100:.1f}%/{max_dd_pct * 100:.0f}%", style=color)
    return bar


def _next_hour_countdown() -> str:
    now = datetime.now(timezone.utc)
    rem = 3600 - (now.minute * 60 + now.second)
    mins, secs = divmod(rem, 60)
    return f"{mins:02d}m {secs:02d}s"


def _fmt_price(px: float | None) -> str:
    if px is None or px <= 0:
        return "-"
    if px >= 1000:
        return f"{px:,.1f}"
    if px >= 10:
        return f"{px:.2f}"
    if px >= 1:
        return f"{px:.4f}"
    return f"{px:.5f}"


def _fmt_age(ts: datetime | None) -> str:
    if ts is None:
        return "-"
    secs = max(0, int((datetime.now(timezone.utc) - ts).total_seconds()))
    hrs, rem = divmod(secs, 3600)
    mins = rem // 60
    return f"{hrs:02d}h{mins:02d}m"


def _deduplicate_decisions(decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse consecutive identical rejection reasons into one row with count & time span."""
    out: list[dict[str, Any]] = []
    for d in decisions:
        approved = int(d.get("approved", 0))
        reason = str(d.get("reason") or "")
        ts = str(d.get("timestamp") or "")[:16].replace("T", " ")
        sym = str(d.get("symbol") or "")
        if (
            out
            and approved == 0
            and out[-1]["approved"] == 0
            and out[-1]["reason"] == reason
        ):
            out[-1]["count"] += 1
            out[-1]["symbols"].add(sym)
            out[-1]["oldest_ts"] = ts
        else:
            out.append(
                {
                    "newest_ts": ts,
                    "oldest_ts": ts,
                    "symbol": sym,
                    "symbols": {sym},
                    "approved": approved,
                    "reason": reason,
                    "count": 1,
                }
            )
    return out


def _poll_key_nonblocking() -> str | None:
    """Read a single keypress without blocking (Windows msvcrt + POSIX fallback)."""
    try:
        if sys.platform == "win32":
            import msvcrt

            if msvcrt.kbhit():
                return msvcrt.getwch().lower()
            return None
        import select

        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1).lower()
    except Exception:
        pass
    return None


async def _fetch_dashboard_data(
    db_path: Path,
    settings: Settings,
    *,
    hours: int = 24,
    fetch_live: bool = True,
) -> dict[str, Any]:
    analyzer = TelemetryAnalyzer(db_path)
    report = await analyzer.generate_report(window_hours=hours)

    orders: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    heartbeat: dict[str, Any] | None = None
    equity_series: list[float] = []
    strategy_fills: list[dict[str, Any]] = []
    db_last_write: str = "N/A"
    bot_kv: dict[str, Any] = {}

    if db_path.exists():
        try:
            wal_path = Path(f"{db_path}-wal")
            latest_ts = db_path.stat().st_mtime
            if wal_path.exists():
                latest_ts = max(latest_ts, wal_path.stat().st_mtime)
            mtime = datetime.fromtimestamp(latest_ts, tz=timezone.utc)
            age_s = max(0, int((datetime.now(timezone.utc) - mtime).total_seconds()))
            db_last_write = f"{age_s}s ago"
        except Exception:
            pass

        async with aiosqlite.connect(db_path) as conn:
            conn.row_factory = aiosqlite.Row
            # Active lifecycle orders (exclude pure risk-gate rejections so Orders stays clean)
            orders = [
                dict(r)
                for r in await (
                    await conn.execute(
                        "SELECT * FROM orders WHERE UPPER(status) != 'REJECTED' ORDER BY id DESC LIMIT 12"
                    )
                ).fetchall()
            ]
            decisions = [
                dict(r)
                for r in await (
                    await conn.execute("SELECT * FROM risk_decisions ORDER BY id DESC LIMIT 30")
                ).fetchall()
            ]
            hb_rows = await (
                await conn.execute("SELECT * FROM heartbeats ORDER BY id DESC LIMIT 1")
            ).fetchall()
            heartbeat = dict(hb_rows[0]) if hb_rows else None

            eq_rows = await (
                await conn.execute(
                    "SELECT equity FROM heartbeats WHERE equity > 0 ORDER BY id DESC LIMIT 48"
                )
            ).fetchall()
            equity_series = [float(r["equity"]) for r in reversed(eq_rows)]

            strategy_fills = [
                dict(r)
                for r in await (
                    await conn.execute(
                        "SELECT o.strategy_id, o.order_type, o.symbol, f.side, f.filled_qty, "
                        "f.avg_fill_price, f.commission, f.timestamp "
                        "FROM fills f LEFT JOIN orders o ON f.client_order_id = o.client_order_id "
                        "ORDER BY f.id DESC LIMIT 200"
                    )
                ).fetchall()
            ]

            try:
                cur = await conn.execute(
                    "SELECT key, value_json FROM bot_state WHERE key IN "
                    "('risk_throttle', 'l2_telemetry', 'exec_metrics', 'market_regime', "
                    "'recent_events', 'meta_filter', 'active_drift', 'market_intel')"
                )
                for k, raw_val in await cur.fetchall():
                    if k and raw_val is not None:
                        try:
                            val = json.loads(raw_val)
                        except Exception:
                            val = raw_val
                        if isinstance(val, str) and val.startswith(("{", "[")):
                            try:
                                val = json.loads(val)
                            except Exception:
                                pass
                        bot_kv[str(k)] = val
            except Exception:
                pass

    watchlist_entries: list[Any] = []
    try:
        watchlist_entries = load_watchlist(settings.watchlist_path)
    except Exception:
        pass
    watchlist_symbols = [e.instrument.symbol for e in watchlist_entries]

    positions: list[Position] = []
    closed_pnl_rows: list[dict[str, Any]] = []
    btc_macro: dict[str, float] | None = None
    funding_by_sym: dict[str, float] = {}
    pending_orders_count: int = 0
    live_pos_error: str | None = None
    ibkr_status: dict[str, Any] = {"connected": False, "equity": 0.0, "positions": 0}

    if fetch_live and settings.bybit_api_key.get_secret_value():
        bybit = BybitAdapter(settings)
        try:
            positions = await bybit.get_positions()
            http = bybit._ensure_http()

            # Single bulk ticker call gives BTC macro + live 8h funding for every watchlist pair
            tick_resp = await asyncio.to_thread(http.get_tickers, category="linear")
            for item in tick_resp.get("result", {}).get("list", []) or []:
                sym = str(item.get("symbol", "")).upper()
                fr = float(item.get("fundingRate") or 0.0) * 100.0
                if sym in watchlist_symbols or sym == "BTCUSDT":
                    funding_by_sym[sym] = fr
                if sym == "BTCUSDT":
                    btc_macro = {
                        "price": float(item.get("lastPrice") or 0.0),
                        "change_24h_pct": float(item.get("price24hPcnt") or 0.0) * 100.0,
                        "funding_8h_pct": fr,
                    }

            if hasattr(http, "get_open_orders"):
                oo = await asyncio.to_thread(http.get_open_orders, category="linear", settleCoin="USDT")
                pending_orders_count = len(oo.get("result", {}).get("list", []) or [])

            if hasattr(http, "get_closed_pnl"):
                cp_resp = await asyncio.to_thread(http.get_closed_pnl, category="linear", limit=50)
                closed_pnl_rows = cp_resp.get("result", {}).get("list", []) or []

            # Zero-restart fallback: if running bot hasn't published per-symbol scan_state yet,
            # compute 4h ADX & 1h Supertrend flip distances directly (cached for 90s)
            global _FALLBACK_SCAN_CACHE
            l2_raw = bot_kv.get("l2_telemetry") if isinstance(bot_kv.get("l2_telemetry"), dict) else {}
            per_sym_cur = l2_raw.get("per_sym") if isinstance(l2_raw.get("per_sym"), dict) else {}
            has_live_scan = any("scan_state" in (v or {}) for v in per_sym_cur.values())
            if not has_live_scan and watchlist_entries:
                now_m = time.monotonic()
                if (now_m - _FALLBACK_SCAN_CACHE[0]) > 90.0 or not _FALLBACK_SCAN_CACHE[1]:
                    sem = asyncio.Semaphore(8)
                    pos_qty_map = {p.instrument.symbol: p.quantity for p in positions if not p.is_flat}
                    end_dt = utc_now()

                    async def _scan_one(w_entry: Any) -> tuple[str, dict[str, Any] | None]:
                        async with sem:
                            try:
                                b1 = await bybit.fetch_historical_bars(
                                    w_entry.instrument, "1h", end_dt - timedelta(hours=90), end_dt
                                )
                                b4 = await bybit.fetch_historical_bars(
                                    w_entry.instrument, "4h", end_dt - timedelta(hours=360), end_dt
                                )
                                if len(b1) < 25 or len(b4) < 25:
                                    return w_entry.instrument.symbol, None
                                snap = compute_pair_scanner_snapshot(
                                    bars_to_dataframe(b1),
                                    bars_to_dataframe(b4),
                                    in_position_qty=pos_qty_map.get(w_entry.instrument.symbol, 0.0),
                                )
                                return w_entry.instrument.symbol, snap
                            except Exception:
                                return w_entry.instrument.symbol, None

                    scanned = await asyncio.gather(*(_scan_one(we) for we in watchlist_entries[:25]))
                    _FALLBACK_SCAN_CACHE = (now_m, {s: info for s, info in scanned if info is not None})

                if _FALLBACK_SCAN_CACHE[1]:
                    merged_ps = {k: dict(v) for k, v in per_sym_cur.items()}
                    for s, info in _FALLBACK_SCAN_CACHE[1].items():
                        merged_ps.setdefault(s, {}).update(info)
                    l2_copy = dict(l2_raw)
                    l2_copy["per_sym"] = merged_ps
                    bot_kv["l2_telemetry"] = l2_copy
        except Exception as exc:
            live_pos_error = str(exc)[:60]
        finally:
            await bybit.disconnect()

    if fetch_live:
        ibkr_dash_settings = settings.model_copy(update={"ibkr_client_id": settings.ibkr_client_id + 99})
        ibkr = IBKRAdapter(settings=ibkr_dash_settings, max_reconnect_attempts=1)
        try:
            await asyncio.wait_for(ibkr.connect(), timeout=3.0)
            ib_bal = await asyncio.wait_for(ibkr.get_account_balance(), timeout=3.0)
            ib_pos = await asyncio.wait_for(ibkr.get_positions(), timeout=3.0)
            ibkr_status = {
                "connected": True,
                "equity": float(ib_bal.get("equity") or 0.0),
                "positions": len([p for p in ib_pos if not p.is_flat]),
            }
            positions.extend(p for p in ib_pos if not p.is_flat)
        except Exception:
            pass
        finally:
            try:
                await ibkr.disconnect()
            except Exception:
                pass

    return {
        "report": report,
        "orders": orders,
        "decisions": decisions,
        "heartbeat": heartbeat,
        "equity_series": equity_series,
        "strategy_fills": strategy_fills,
        "positions": positions,
        "pending_orders_count": pending_orders_count,
        "closed_pnl_rows": closed_pnl_rows,
        "btc_macro": btc_macro,
        "funding_by_sym": funding_by_sym,
        "watchlist_symbols": watchlist_symbols,
        "watchlist_count": len(watchlist_symbols),
        "live_pos_error": live_pos_error,
        "risk_throttle": str(bot_kv.get("risk_throttle") or "FULL|1.00|0.0000"),
        "l2_telemetry": bot_kv.get("l2_telemetry") if isinstance(bot_kv.get("l2_telemetry"), dict) else {},
        "exec_metrics": bot_kv.get("exec_metrics") if isinstance(bot_kv.get("exec_metrics"), dict) else {},
        "market_regime": str(bot_kv.get("market_regime") or ""),
        "recent_events": bot_kv.get("recent_events") if isinstance(bot_kv.get("recent_events"), list) else [],
        "meta_filter": bot_kv.get("meta_filter") if isinstance(bot_kv.get("meta_filter"), dict) else {},
        "active_drift": bot_kv.get("active_drift") if isinstance(bot_kv.get("active_drift"), list) else [],
        "market_intel": bot_kv.get("market_intel") if isinstance(bot_kv.get("market_intel"), dict) else {},
        "ibkr_status": ibkr_status,
        "db_last_write": db_last_write,
    }


def _build_header_and_alert(data: dict[str, Any], settings: Settings) -> tuple[Panel, Panel | None]:
    report = data["report"]
    hb = data["heartbeat"]
    positions: list[Position] = data["positions"]
    btc = data["btc_macro"]
    l2 = data.get("l2_telemetry") or {}
    ex = data.get("exec_metrics") or {}
    mf = data.get("meta_filter") or {}
    ib = data.get("ibkr_status") or {}

    hb_status = hb["status"] if hb else "NO HEARTBEAT"
    hb_age_s: int | None = None
    hb_age_str = "N/A"
    if hb and hb.get("timestamp"):
        try:
            hb_dt = datetime.fromisoformat(hb["timestamp"])
            hb_age_s = max(0, int((datetime.now(timezone.utc) - hb_dt).total_seconds()))
            hb_age_str = f"{hb_age_s}s"
        except Exception:
            hb_age_str = str(hb["timestamp"])

    # Muted healthy status colors; reserve bright green/red for PnL, sides, and critical alerts
    if hb_status not in {"OK", "STARTED"} or (hb_age_s is not None and hb_age_s > 90):
        hb_style = "bold red"
    elif hb_age_s is not None and hb_age_s > 30:
        hb_style = "yellow"
    else:
        hb_style = "cyan"

    total_upl = sum(p.unrealized_pnl for p in positions)
    total_notional = sum(p.notional_value for p in positions)
    eq = report.latest_equity
    used_lev = (total_notional / eq) if eq > 0 else 0.0
    drawdown_pct = max(0.0, -report.equity_change_pct / 100.0)
    open_count = len(positions) if positions else (hb["open_positions"] if hb else 0)
    pending_cnt = int(data.get("pending_orders_count", 0))
    long_cnt = sum(1 for p in positions if p.quantity > 0)
    short_cnt = sum(1 for p in positions if p.quantity < 0)
    dir_cap = settings.risk_max_same_direction_positions
    dir_cap_str = f"/{dir_cap}" if dir_cap else ""
    mode_label = "LIVE" if settings.is_live else "PAPER"

    tg_on = bool(mf.get("tg_enabled")) or bool(
        settings.telegram_bot_token.get_secret_value().strip() and settings.telegram_chat_id.strip()
    )

    # Line 1: System Status (muted)
    h = Text()
    h.append(f"ALGO-ENGINE [{mode_label}] ", style="bold cyan")
    h.append(f"[{hb_status} {hb_age_str}] ", style=hb_style)
    h.append(f"Next 1h: {_next_hour_countdown()} ", style="white")
    h.append(f"| Pairs:{data['watchlist_count']} ", style="dim")
    h.append(f"| TG:{'ON' if tg_on else 'OFF'} ", style="cyan" if tg_on else "dim")
    ib_txt = f"ON(${float(ib.get('equity', 0.0)):,.2f})" if ib.get("connected") else "OFF"
    h.append(f"| IBKR:{ib_txt} ", style="cyan" if ib.get("connected") else "dim")
    if mf.get("enabled"):
        h.append(f"| Meta:{int(mf.get('filtered', 0))}/{int(mf.get('evaluated', 0))} cut", style="cyan")
    h.append("\n")

    # Line 2: Capital & Risk
    eq_style = "bold green" if report.equity_change_pct >= 0 else "bold red"
    upl_style = "bold green" if total_upl >= 0 else "bold red"
    h.append(f"Equity: ${eq:,.2f} ", style="bold white")
    h.append(f"({report.equity_change_pct:+.2f}%/24h) ", style=eq_style)
    h.append("UPL: ", style="dim")
    h.append(f"${total_upl:+.2f} ", style=upl_style)
    h.append(f"| Pos:{open_count}/{settings.risk_max_open_positions}({long_cnt}L/{short_cnt}S{dir_cap_str}) ", style="white")
    h.append(f"Pend:{pending_cnt} ", style="yellow" if pending_cnt > 0 else "dim")
    h.append(f"| Lev:{used_lev:.2f}x/{settings.risk_max_portfolio_leverage:.1f}x | KS:", style="dim")
    h.append_text(_kill_switch_bar(drawdown_pct, settings.risk_max_daily_drawdown_pct))

    rt_parts = str(data.get("risk_throttle", "FULL|1.00|0.0000")).split("|")
    rt_state = rt_parts[0] if rt_parts else "FULL"
    rt_scale = float(rt_parts[1]) if len(rt_parts) > 1 else 1.0
    rt_style = "bold red" if rt_state == "PAUSED" else ("yellow" if rt_state == "THROTTLED" else "dim")
    h.append(" | Risk:", style="dim")
    h.append(f"{rt_state}({rt_scale * 100:.0f}%)", style=rt_style)

    regime_raw = str(data.get("market_regime") or "")
    if regime_raw:
        reg_short = (
            regime_raw.replace("TRENDING_HIGH_VOL", "TREND")
            .replace("MEAN_REVERTING_CHOP", "CHOP")
            .replace("LIQUIDITY_CASCADE", "CASCADE")
        )
        reg_style = "bold red" if reg_short == "CASCADE" else ("cyan" if reg_short == "TREND" else "yellow")
        h.append(" | Reg:", style="dim")
        h.append(reg_short, style=reg_style)
    if btc:
        btc_col = "green" if btc["change_24h_pct"] >= 0 else "red"
        h.append(" | BTC:", style="dim")
        h.append(f"${btc['price']:,.0f}({btc['change_24h_pct']:+.1f}%)", style=btc_col)
    m_intel = data.get("market_intel") or {}
    brd = m_intel.get("breadth") if isinstance(m_intel.get("breadth"), dict) else None
    if brd and int(brd.get("total", 0)) > 0:
        b_reg = str(brd.get("regime", "ROTATION"))
        b_col = "green" if b_reg == "RISK_ON" else ("red" if b_reg == "RISK_OFF" else "dim")
        h.append(" | Brd:", style="dim")
        h.append(f"{b_reg}({int(brd.get('bull', 0))}B/{int(brd.get('bear', 0))}S)", style=b_col)
    dv = m_intel.get("dvol") if isinstance(m_intel.get("dvol"), dict) else None
    if dv and dv.get("dvol"):
        dv_reg = str(dv.get("regime", "CALM"))
        dv_col = "bold red" if dv_reg == "TAIL_STRESS" else ("yellow" if dv_reg == "ELEVATED" else "dim")
        h.append(" | DVOL:", style="dim")
        h.append(f"{float(dv['dvol']):.0f}({dv_reg[:4]})", style=dv_col)
    h.append("\n")

    # Line 3: Microstructure & Execution Telemetry (with StateDB fallback if in-memory reset)
    l2_live = int(l2.get("live", 0))
    l2_total = int(l2.get("total", data["watchlist_count"]))
    l2_stale = int(l2.get("stale", 0))
    l2_style = "bold red" if l2_stale > 0 else ("cyan" if l2_live > 0 else "dim")
    l2_txt = f"{l2_live}/{l2_total} LIVE" if l2_stale == 0 else f"{l2_live}/{l2_total} ({l2_stale} STALE)"

    # Fallback maker % from SQLite fills if in-memory counter is 0
    m_ratio = float(ex.get("maker_fill_ratio", 0.0)) * 100.0
    if m_ratio == 0.0 and data["strategy_fills"]:
        lim_cnt = sum(1 for f in data["strategy_fills"] if str(f.get("order_type") or "").upper() == "LIMIT")
        m_ratio = (lim_cnt / len(data["strategy_fills"])) * 100.0

    lat_sig = ex.get("tick_to_signal_ms") or {}
    lat_ack = ex.get("signal_to_ack_ms") or {}
    h.append("L2: ", style="dim")
    h.append(f"{l2_txt} ", style=l2_style)
    h.append(
        f"(OBI:{float(l2.get('avg_obi', 0.0)):+.2f} Tox:{float(l2.get('avg_tox', 0.0)):.2f} "
        f"LL:{float(l2.get('max_ll_bps', 0.0)):+.1f}bp) | "
        f"Maker:{m_ratio:.0f}% Amends:{int(ex.get('amends', 0))} Pulls:{int(ex.get('pulls', 0))} | "
        f"Lat p50/95:{float(lat_sig.get('p50', 0.0)):.1f}/{float(lat_sig.get('p95', 0.0)):.1f}ms | "
        f"MkOut 1/5/30s:{float(ex.get('markout_1s_bps', 0.0)):+.1f}/{float(ex.get('markout_5s_bps', 0.0)):+.1f}/{float(ex.get('markout_30s_bps', 0.0)):+.1f}bp | "
        f"Fees:${report.total_commissions:.4f} Up:{report.uptime_pct:.1f}%",
        style="dim",
    )
    header_panel = Panel(h, border_style="cyan", padding=(0, 1))

    # Conditional Alert Banner (active STATE_DRIFT, stale L2 feed, or Kill Switch >= 75%)
    alerts: list[str] = []
    active_drift = data.get("active_drift") or []
    if active_drift:
        drift_summary = ", ".join(
            f"{d.get('symbol')} (local={d.get('local_qty')} vs broker={d.get('broker_qty')})"
            for d in active_drift[:3]
        )
        alerts.append(f"STATE_DRIFT ACTIVE: {drift_summary}")
    if l2_stale > 0:
        alerts.append(f"L2 FEED STALE ({l2_stale}/{l2_total} symbols paused pending REST resync)")
    ks_ratio = drawdown_pct / max(settings.risk_max_daily_drawdown_pct, 1e-6)
    if ks_ratio >= 0.75:
        alerts.append(f"KILL SWITCH WARNING: {drawdown_pct * 100:.1f}% / {settings.risk_max_daily_drawdown_pct * 100:.0f}% utilized")

    alert_panel = (
        Panel(Text("  |  ".join(alerts), style="bold white on red"), border_style="bold red", padding=(0, 1))
        if alerts
        else None
    )
    return header_panel, alert_panel


def _build_positions_panel(data: dict[str, Any]) -> Panel:
    positions: list[Position] = data["positions"]
    eq = max(data["report"].latest_equity, 1e-6)
    l2 = data.get("l2_telemetry") or {}
    per_sym: dict[str, dict[str, Any]] = l2.get("per_sym") or {}
    per_sym_obi: dict[str, float] = l2.get("per_sym_obi") or {}
    funding_map: dict[str, float] = data.get("funding_by_sym") or {}

    title = f"Live Open Positions ({len(positions)})"
    if data["live_pos_error"]:
        title += f" [red](poll err: {data['live_pos_error']})[/red]"

    t = Table(title=title, expand=True, box=None, pad_edge=False, padding=(0, 1))
    t.add_column("Sym", style="bold white", no_wrap=True)
    t.add_column("Side", no_wrap=True)
    t.add_column("Qty", justify="right", no_wrap=True)
    t.add_column("Entry", justify="right", no_wrap=True)
    t.add_column("Mark", justify="right", no_wrap=True)
    t.add_column("Notional(%Eq)", justify="right", no_wrap=True)
    t.add_column("SL (Dist / $Risk)", justify="right", no_wrap=True)
    t.add_column("Liq", justify="right", style="dim", no_wrap=True)
    t.add_column("Age/F8h", justify="right", style="dim", no_wrap=True)
    t.add_column("UPL", justify="right", no_wrap=True)
    t.add_column("OBI", justify="right", no_wrap=True)
    t.add_column("Tox", justify="right", no_wrap=True)

    if positions:
        for p in sorted(positions, key=lambda x: x.unrealized_pnl, reverse=True):
            is_long = p.quantity > 0
            side_txt = "[green]LNG[/green]" if is_long else "[red]SHT[/red]"
            notional = p.notional_value
            eq_share = (notional / eq * 100.0) if eq > 0 else 0.0
            pnl_pct = (p.unrealized_pnl / notional * 100.0) if notional > 0 else 0.0
            p_col = "green" if p.unrealized_pnl >= 0 else "red"

            dist_pct = 99.0
            if p.stop_loss and p.market_price > 0:
                dist_pct = (
                    (p.market_price - p.stop_loss) / p.market_price * 100.0
                    if is_long
                    else (p.stop_loss - p.market_price) / p.market_price * 100.0
                )
                sl_risk_usd = abs(p.avg_entry_price - p.stop_loss) * abs(p.quantity) * p.instrument.contract_multiplier
                is_be = (is_long and p.stop_loss >= p.avg_entry_price) or (not is_long and p.stop_loss <= p.avg_entry_price)
                sl_col = "cyan" if dist_pct >= 2.0 else ("yellow" if dist_pct >= 0.8 else "bold red")
                be_tag = " [green]BE✓[/green]" if is_be else ""
                sl_str = f"[{sl_col}]{_fmt_price(p.stop_loss)}({dist_pct:.1f}%/${sl_risk_usd:.2f})[/{sl_col}]{be_tag}"
            else:
                sl_str = "[bold red]NONE![/bold red]"

            sym_full = p.instrument.symbol
            sym_short = sym_full.replace("USDT", "")
            m_info = per_sym.get(sym_full) or {}
            obi_val = m_info.get("obi", per_sym_obi.get(sym_full))
            tox_val = m_info.get("tox")

            obi_str = (
                f"[{'green' if obi_val > 0.15 else ('red' if obi_val < -0.15 else 'dim')}]{obi_val:+.2f}[/]"
                if obi_val is not None
                else "[dim]-[/dim]"
            )
            tox_str = (
                f"[{'bold red' if tox_val > 0.65 else ('yellow' if tox_val > 0.45 else 'dim')}]{tox_val:.2f}[/]"
                if tox_val is not None
                else "[dim]-[/dim]"
            )
            f8h = funding_map.get(sym_full)
            age_fund = f"{_fmt_age(p.updated_at)}/{f8h:+.3f}%" if f8h is not None else _fmt_age(p.updated_at)

            row_style = "on grey15" if ((tox_val is not None and tox_val > 0.65) or dist_pct < 0.8) else ""
            t.add_row(
                sym_short,
                side_txt,
                f"{abs(p.quantity):.4g}",
                _fmt_price(p.avg_entry_price),
                _fmt_price(p.market_price),
                f"${notional:,.1f}({eq_share:.0f}%)",
                sl_str,
                _fmt_price(p.liq_price),
                age_fund,
                f"[{p_col}]${p.unrealized_pnl:+.2f}({pnl_pct:+.1f}%)[/{p_col}]",
                obi_str,
                tox_str,
                style=row_style,
            )
    else:
        t.add_row("[dim]No open positions[/dim]", *(["-"] * 11))
    return Panel(t, border_style="cyan", padding=(0, 1))


def _build_orders_panel(data: dict[str, Any], *, max_rows: int = 8) -> Panel:
    t = Table(title="Recent Execution Orders", expand=True, box=None, pad_edge=False, padding=(0, 1))
    t.add_column("Time(UTC)", style="dim", no_wrap=True)
    t.add_column("Sym", style="bold", no_wrap=True)
    t.add_column("Side", no_wrap=True)
    t.add_column("Qty", justify="right", no_wrap=True)
    t.add_column("Fill Px", justify="right", no_wrap=True)
    t.add_column("Status", no_wrap=True)
    t.add_column("Note", style="dim", overflow="ellipsis")

    orders = data["orders"][:max_rows]
    if orders:
        for o in orders:
            side_col = "green" if o["side"] == "BUY" else "red"
            ts_short = str(o["timestamp"])[5:16].replace("T", " ")
            px = _fmt_price(float(o["avg_fill_price"])) if o.get("avg_fill_price") else "-"
            st = str(o["status"]).upper()
            st_col = "green" if st == "FILLED" else ("yellow" if st in {"SUBMITTED", "PARTIALLY_FILLED"} else "dim")
            t.add_row(
                ts_short,
                str(o["symbol"]).replace("USDT", ""),
                f"[{side_col}]{o['side']}[/{side_col}]",
                f"{float(o['quantity']):.4g}",
                px,
                f"[{st_col}]{st}[/{st_col}]",
                str(o.get("risk_reason") or "")[:20],
            )
    else:
        t.add_row("[dim]No execution orders yet[/dim]", *(["-"] * 6))
    return Panel(t, border_style="blue", padding=(0, 1))


def _build_risk_events_panel(data: dict[str, Any], *, max_rows: int = 8) -> Panel:
    t = Table(title="Risk Gate & SL/Drift Events (Deduplicated)", expand=True, box=None, pad_edge=False, padding=(0, 1))
    t.add_column("Time(UTC)", style="dim", no_wrap=True)
    t.add_column("Sym", style="bold", no_wrap=True)
    t.add_column("Event", no_wrap=True)
    t.add_column("Detail / Reason", overflow="ellipsis")

    shown = 0
    for ev in (data.get("recent_events") or [])[:4]:
        ev_type = str(ev.get("type", "EVENT"))
        if ev_type == "TRAILING_SL":
            badge = "[cyan]TRAIL_SL[/cyan]"
        elif ev_type == "CLOSED_WIN":
            badge = "[bold green]CLOSED_WIN[/bold green]"
        elif ev_type == "CLOSED_LOSS":
            badge = "[bold red]CLOSED_LOSS[/bold red]"
        else:
            badge = f"[bold red]{ev_type[:12]}[/bold red]"
        t.add_row(
            str(ev.get("ts", ""))[5:16],
            str(ev.get("symbol", "")).replace("USDT", ""),
            badge,
            str(ev.get("detail", "")),
        )
        shown += 1

    deduped = _deduplicate_decisions(data["decisions"])
    for d in deduped:
        if shown >= max_rows:
            break
        badge = "[green]APPROVED[/green]" if d["approved"] == 1 else "[red]REJECTED[/red]"
        ts_str = d["newest_ts"][5:16]
        if d["count"] > 1:
            ts_str = f"{d['oldest_ts'][11:16]}–{d['newest_ts'][11:16]}"
            sym_lbl = f"{d['symbol'].replace('USDT', '')} +{len(d['symbols']) - 1}" if len(d["symbols"]) > 1 else d["symbol"].replace("USDT", "")
            reason_str = f"[yellow]×{d['count']}[/yellow] {d['reason']}"
        else:
            sym_lbl = d["symbol"].replace("USDT", "")
            reason_str = d["reason"]
        t.add_row(ts_str, sym_lbl, badge, reason_str)
        shown += 1

    if shown == 0:
        t.add_row("[dim]No risk events yet[/dim]", "-", "-", "-")
    return Panel(t, border_style="magenta", padding=(0, 1))


def _format_scan_state(m: dict[str, Any]) -> tuple[str, str, str, int, float]:
    """Return ``(htf_badge, flip_str, state_badge, sort_priority, sort_flip)`` for a watchlist pair."""
    if m.get("stale"):
        return "[dim]-[/dim]", "-", "[bold red]FEED STALE[/bold red]", 0, 0.0

    st = str(m.get("scan_state") or "")
    htf_trend = str(m.get("htf_trend") or "")
    htf_adx = m.get("htf_adx")
    flip_pct = m.get("flip_pct")
    note = str(m.get("note") or "").strip()

    if htf_trend and htf_adx is not None:
        adx_f = float(htf_adx)
        if adx_f < 20.0:
            htf_s = f"[dim]{htf_trend[:4]} {adx_f:.0f}[/dim]"
        elif htf_trend == "BULL":
            htf_s = f"[green]BULL {adx_f:.0f}[/green]"
        else:
            htf_s = f"[red]BEAR {adx_f:.0f}[/red]"
    else:
        htf_s = "[dim]-[/dim]"

    fl_f = float(flip_pct) if flip_pct is not None else 99.9
    if flip_pct is None:
        fl_s = "[dim]-[/dim]"
    elif st in {"READY_LONG", "READY_SHORT"}:
        fl_s = f"[bold yellow]{fl_f:.2f}%[/bold yellow]"
    elif st in {"WAIT_LONG", "WAIT_SHORT"}:
        fl_s = f"[cyan]{fl_f:.1f}%[/cyan]"
    else:
        fl_s = f"[dim]{fl_f:.1f}%[/dim]"

    if st == "IN_LONG":
        return htf_s, fl_s, "[bold green]● IN LONG[/bold green]", 0, fl_f
    if st == "IN_SHORT":
        return htf_s, fl_s, "[bold red]● IN SHORT[/bold red]", 0, fl_f
    if st == "READY_LONG":
        return htf_s, fl_s, "[bold green]⚡ RDY LONG[/bold green]", 1, fl_f
    if st == "READY_SHORT":
        return htf_s, fl_s, "[bold red]⚡ RDY SHRT[/bold red]", 1, fl_f
    if st == "WAIT_LONG":
        return htf_s, fl_s, "[cyan]WAIT 1h L[/cyan]", 2, fl_f
    if st == "WAIT_SHORT":
        return htf_s, fl_s, "[cyan]WAIT 1h S[/cyan]", 2, fl_f
    if st == "MID_TREND":
        lbl = f"[yellow]{note[:12]}[/yellow]" if note and note not in {"LONG", "SHORT", "FLAT"} else "[dim]MID-TREND[/dim]"
        return htf_s, fl_s, lbl, 3, -float(htf_adx or 0.0)
    if st == "CHOP":
        return htf_s, fl_s, "[dim]CHOP(ADX<20)[/dim]", 4, fl_f
    if note:
        return htf_s, fl_s, f"[yellow]{note[:12]}[/yellow]", 2, fl_f
    return htf_s, fl_s, "[dim]-[/dim]", 5, fl_f


def _build_watchlist_matrix_panel(data: dict[str, Any], *, max_rows: int = 13, full_width: bool = False) -> Panel:
    l2 = data.get("l2_telemetry") or {}
    per_sym: dict[str, dict[str, Any]] = l2.get("per_sym") or {}
    legacy_obi: dict[str, float] = l2.get("per_sym_obi") or {}
    funding_map: dict[str, float] = data.get("funding_by_sym") or {}

    syms = list(data.get("watchlist_symbols") or sorted(per_sym.keys() or legacy_obi.keys()))
    open_pos_map = {p.instrument.symbol: p.quantity for p in data.get("positions", []) if not p.is_flat}

    enriched: list[tuple[int, float, int, str, dict[str, Any], str, str, str]] = []
    cocked_cnt = 0
    mid_cnt = 0
    chop_cnt = 0

    for sym in syms:
        m = dict(per_sym.get(sym) or {})
        if sym in open_pos_map and not str(m.get("scan_state", "")).startswith("IN_"):
            m["scan_state"] = "IN_LONG" if open_pos_map[sym] > 0 else "IN_SHORT"
        st = str(m.get("scan_state") or "")
        if st in {"READY_LONG", "READY_SHORT", "WAIT_LONG", "WAIT_SHORT"}:
            cocked_cnt += 1
        elif st == "MID_TREND":
            mid_cnt += 1
        elif st == "CHOP":
            chop_cnt += 1
        htf_s, fl_s, state_s, prio, sort_fl = _format_scan_state(m)
        has_l2 = 0 if (sym in per_sym or sym in legacy_obi) else 1
        enriched.append((prio, sort_fl, has_l2, sym, m, htf_s, fl_s, state_s))

    # Sort so active trades & imminent (<2.5% from 1h flip) cocked setups sit right at the top!
    enriched.sort(key=lambda r: (r[0], r[1], r[2]))

    if cocked_cnt or mid_cnt or chop_cnt:
        title = (
            f"Watchlist Microstructure Matrix ({len(syms)} | "
            f"[cyan]{cocked_cnt} Cocked[/cyan] • [dim]{mid_cnt} Mid • {chop_cnt} Chop[/dim])"
        )
    else:
        title = f"Watchlist Microstructure Matrix ({len(syms)} pairs)"

    t = Table(
        title=title,
        expand=True,
        box=None,
        pad_edge=False,
        padding=(0, 1),
    )
    t.add_column("Sym", style="bold white", no_wrap=True)
    t.add_column("4h(ADX)", no_wrap=True)
    t.add_column("FlipΔ", justify="right", no_wrap=True)
    t.add_column("Behind-the-Scenes", no_wrap=True)
    t.add_column("Sprd", justify="right", no_wrap=True)
    t.add_column("OBI", justify="right", no_wrap=True)
    if full_width:
        t.add_column("CVD", justify="right", no_wrap=True)
    t.add_column("Tox", justify="right", no_wrap=True)
    if full_width:
        t.add_column("LL", justify="right", no_wrap=True)
    t.add_column("F8h", justify="right", style="dim", no_wrap=True)

    if enriched:
        for _, _, _, sym, m, htf_s, fl_s, state_s in enriched[:max_rows]:
            sprd = f"{m['sprd']:.1f}" if "sprd" in m else "-"
            obi = m.get("obi") if "obi" in m else legacy_obi.get(sym)
            obi_s = f"[{'green' if obi > 0.15 else ('red' if obi < -0.15 else 'dim')}]{obi:+.2f}[/]" if obi is not None else "[dim]-[/dim]"
            tox = m.get("tox")
            tox_s = f"[{'bold red' if tox > 0.65 else ('yellow' if tox > 0.45 else 'dim')}]{tox:.2f}[/]" if tox is not None else "[dim]-[/dim]"
            f8h = funding_map.get(sym)
            f8h_s = f"{f8h:+.3f}%" if f8h is not None else "-"
            if full_width:
                cvd = m.get("cvd")
                cvd_s = f"{cvd:+.0f}" if cvd is not None else "-"
                ll = m.get("ll")
                ll_s = f"{ll:+.1f}" if ll is not None else "-"
                t.add_row(sym.replace("USDT", ""), htf_s, fl_s, state_s, sprd, obi_s, cvd_s, tox_s, ll_s, f8h_s)
            else:
                t.add_row(sym.replace("USDT", ""), htf_s, fl_s, state_s, sprd, obi_s, tox_s, f8h_s)
    else:
        t.add_row("[dim]No watchlist loaded[/dim]", *(["-"] * (9 if full_width else 7)))
    return Panel(t, border_style="cyan", padding=(0, 1))


def _build_scorecard_panel(data: dict[str, Any]) -> Panel:
    closed_rows: list[dict[str, Any]] = data["closed_pnl_rows"]
    eq_series: list[float] = data["equity_series"]
    report = data["report"]
    fills = data["strategy_fills"]

    # 1. Strategy / Closed-Trade Scorecard Table
    t = Table(title="Strategy Scorecard & 24h Equity", expand=True, box=None, pad_edge=False, padding=(0, 1))
    t.add_column("Strat", style="bold white", no_wrap=True)
    t.add_column("Tr", justify="right", no_wrap=True)
    t.add_column("Win%", justify="right", no_wrap=True)
    t.add_column("W/L", justify="right", no_wrap=True)
    t.add_column("Net", justify="right", no_wrap=True)
    t.add_column("Mkr%", justify="right", no_wrap=True)
    t.add_column("Fees", justify="right", style="dim", no_wrap=True)

    # Compute maker ratio per strategy from StateDB fills
    strat_fees: dict[str, float] = defaultdict(float)
    strat_total_fills: dict[str, int] = defaultdict(int)
    strat_maker_fills: dict[str, int] = defaultdict(int)
    for f in fills:
        sid = str(f.get("strategy_id") or "supertrend_adx")[:14]
        strat_fees[sid] += float(f.get("commission") or 0.0)
        strat_total_fills[sid] += 1
        if str(f.get("order_type") or "").upper() == "LIMIT":
            strat_maker_fills[sid] += 1

    if closed_rows:
        pnls = [float(r.get("closedPnl") or 0.0) for r in closed_rows]
        wins = [x for x in pnls if x > 0]
        losses = [x for x in pnls if x <= 0]
        wr = len(wins) / len(pnls) * 100.0
        avg_w = (sum(wins) / len(wins)) if wins else 0.0
        avg_l = (sum(losses) / len(losses)) if losses else 0.0
        net = sum(pnls)
        col = "green" if net >= 0 else "red"
        primary_sid = next(iter(strat_total_fills.keys()), "supertrend")
        short_sid = primary_sid.replace("_adx", "").replace("supertrend", "strend")[:10]
        mkr_pct = (
            strat_maker_fills[primary_sid] / strat_total_fills[primary_sid] * 100.0
            if strat_total_fills.get(primary_sid, 0) > 0
            else 0.0
        )
        t.add_row(
            short_sid,
            str(len(pnls)),
            f"{wr:.0f}%",
            f"+{avg_w:.2f}/-{abs(avg_l):.2f}",
            f"[{col}]${net:+.2f}[/{col}]",
            f"{mkr_pct:.0f}%",
            f"${report.total_commissions:.3f}",
        )
    else:
        t.add_row("strend", "0", "-", "-", "$0.00", "-", f"${report.total_commissions:.3f}")

    # 2. 24h Equity Sparkline + Peak / MaxDD Summary
    eq_txt = Text("\n24h Equity Curve: ", style="dim")
    eq_txt.append(_sparkline(eq_series, width=36), style="cyan")
    if eq_series:
        peak = max(eq_series)
        cur = eq_series[-1]
        max_dd = max(((peak - v) / peak * 100.0) for v in eq_series) if peak > 0 else 0.0
        eq_txt.append(f"\nPeak: ${peak:,.2f}  |  Now: ${cur:,.2f}  |  24h MaxDD: ", style="dim")
        eq_txt.append(f"{max_dd:.2f}%", style="yellow" if max_dd >= 5.0 else "white")
    else:
        eq_txt.append("\nPeak: N/A  |  Waiting for heartbeats...", style="dim")

    return Panel(Group(t, eq_txt), border_style="cyan", padding=(0, 1))


def _build_footer(data: dict[str, Any], view_mode: str) -> Text:
    utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    loc_str = datetime.now().strftime("%H:%M:%S Local")
    f = Text()
    f.append(f" {utc_str} | {loc_str} | StateDB: {data.get('db_last_write', 'N/A')}  |  ", style="dim")
    for key, label in (("1", "Overview"), ("2", "Watchlist"), ("3", "Orders")):
        style = "bold black on cyan" if view_mode == key else "dim"
        f.append(f"[{key}] {label}", style=style)
        f.append("  ", style="dim")
    f.append("[R] Refresh  [Q] Quit", style="dim")
    return f


def _render_dashboard(
    data: dict[str, Any],
    settings: Settings,
    *,
    console_width: int = 140,
    console_height: int = 42,
    view_mode: str = "1",
) -> RenderableType:
    """Build the full-viewport ``rich.layout.Layout`` (or compact Group fallback on tiny terminals)."""
    header_panel, alert_panel = _build_header_and_alert(data, settings)
    pos_panel = _build_positions_panel(data)
    ord_panel = _build_orders_panel(data, max_rows=20 if view_mode == "3" else 7)
    risk_panel = _build_risk_events_panel(data, max_rows=20 if view_mode == "3" else 7)
    watch_panel = _build_watchlist_matrix_panel(
        data,
        max_rows=30 if view_mode == "2" else 13,
        full_width=(view_mode == "2"),
    )
    score_panel = _build_scorecard_panel(data)
    footer = _build_footer(data, view_mode)

    # Graceful fallback for narrow/short terminals or --once non-TTY pipes
    if console_height < 26 or console_width < 100:
        parts: list[RenderableType] = [header_panel]
        if alert_panel is not None:
            parts.append(alert_panel)
        parts.extend([pos_panel, ord_panel, risk_panel, watch_panel, score_panel, footer])
        return Group(*parts)

    root = Layout(name="root")
    header_size = 7 if console_width < 135 else 6
    rows: list[Layout] = [Layout(header_panel, name="header", size=header_size)]
    if alert_panel is not None:
        rows.append(Layout(alert_panel, name="alert", size=3))

    if view_mode == "2":
        rows.append(Layout(watch_panel, name="body", ratio=1))
    elif view_mode == "3":
        mid = Layout(name="body", ratio=1)
        mid.split_row(Layout(ord_panel, name="orders", ratio=1), Layout(risk_panel, name="risk", ratio=1))
        rows.append(mid)
    else:
        pos_size = max(5, min(10, len(data["positions"]) + 4))
        rows.append(Layout(pos_panel, name="positions", size=pos_size))

        row3 = Layout(name="row3", ratio=1)
        row3.split_row(Layout(ord_panel, name="orders", ratio=1), Layout(risk_panel, name="risk", ratio=1))
        rows.append(row3)

        row4 = Layout(name="row4", ratio=1)
        row4.split_row(Layout(watch_panel, name="watchlist", ratio=3), Layout(score_panel, name="scorecard", ratio=2))
        rows.append(row4)

    rows.append(Layout(footer, name="footer", size=1))
    root.split_column(*rows)
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Institutional Rich terminal cockpit for Algo-Engine.")
    parser.add_argument("--refresh", type=float, default=5.0, help="Refresh interval in seconds (default: 5).")
    parser.add_argument("--hours", type=int, default=24, help="Telemetry lookback window in hours (default: 24).")
    parser.add_argument("--db", type=Path, default=None, help="Path to SQLite StateDB.")
    parser.add_argument("--once", action="store_true", help="Render a single snapshot and exit.")
    parser.add_argument("--offline", action="store_true", help="Skip live broker polling.")
    args = parser.parse_args(argv)

    settings = Settings()
    db_path = args.db or settings.execution_sqlite_path
    fetch_live = (not args.offline) and (args.db is None)
    console = Console()

    if args.once:
        data = asyncio.run(
            _fetch_dashboard_data(db_path, settings, hours=args.hours, fetch_live=fetch_live)
        )
        console.print(
            _render_dashboard(
                data,
                settings,
                console_width=console.size.width,
                console_height=console.size.height,
            )
        )
        return 0

    view_mode = "1"
    try:
        with Live(console=console, refresh_per_second=2, screen=True) as live:
            last_fetch = 0.0
            data: dict[str, Any] | None = None
            while True:
                now_m = time.monotonic()
                if data is None or (now_m - last_fetch) >= args.refresh:
                    data = asyncio.run(
                        _fetch_dashboard_data(db_path, settings, hours=args.hours, fetch_live=fetch_live)
                    )
                    last_fetch = time.monotonic()
                    live.update(
                        _render_dashboard(
                            data,
                            settings,
                            console_width=console.size.width,
                            console_height=console.size.height,
                            view_mode=view_mode,
                        )
                    )

                key = _poll_key_nonblocking()
                if key == "q":
                    break
                if key in {"1", "2", "3"}:
                    view_mode = key
                    if data is not None:
                        live.update(
                            _render_dashboard(
                                data,
                                settings,
                                console_width=console.size.width,
                                console_height=console.size.height,
                                view_mode=view_mode,
                            )
                        )
                elif key == "r":
                    last_fetch = 0.0

                time.sleep(0.15)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
