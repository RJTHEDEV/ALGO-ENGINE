"""Institutional full-viewport Rich terminal cockpit renderer (strictly read-only)."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from rich.console import Group, RenderableType
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from config.settings import Settings
from core.models import Position
from ui.data_loader import _deduplicate_decisions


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


def _progress_bar(current: float, target: float, width: int = 10) -> Text:
    ratio = max(0.0, min(1.0, current / max(target, 1e-6)))
    filled = int(round(ratio * width))
    bar = Text("[", style="dim")
    bar.append("█" * filled, style="green" if ratio >= 1.0 else "cyan")
    bar.append("░" * (width - filled), style="dim")
    bar.append(f"] {ratio * 100:.1f}%", style="bold green" if ratio >= 1.0 else "cyan")
    return bar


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
    if hrs >= 24:
        days, rem_h = divmod(hrs, 24)
        return f"{days}d{rem_h:02d}h"
    mins = rem // 60
    return f"{hrs:02d}h{mins:02d}m"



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
    # Prefer RiskManager's authoritative UTC-day baseline from risk_runtime_state so KS matches real enforcement
    rrs = data.get("risk_runtime_state") or {}
    today_utc = datetime.now(timezone.utc).date().isoformat()
    d_start = float(rrs.get("daily_start_equity") or 0.0) if rrs.get("utc_day") == today_utc else 0.0
    if d_start > 0 and eq > 0:
        drawdown_pct = max(0.0, (d_start - eq) / d_start)
    else:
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
    dyn_u = data.get("dynamic_universe") or {}
    dyn_cnt = int(dyn_u.get("dynamic_count") or len(dyn_u.get("dynamic_active") or []))
    core_cnt = int(data.get("core_watchlist_count") or max(0, data["watchlist_count"] - dyn_cnt))
    pairs_lbl = f"{data['watchlist_count']}({core_cnt}+{dyn_cnt}Hot)" if dyn_cnt > 0 else f"{data['watchlist_count']}"
    h.append(f"| Pairs:{pairs_lbl} ", style="cyan" if dyn_cnt > 0 else "dim")
    h.append(f"| TG:{'ON' if tg_on else 'OFF'} ", style="cyan" if tg_on else "dim")
    ib_txt = f"ON(${float(ib.get('equity', 0.0)):,.2f})" if ib.get("connected") else "OFF"
    h.append(f"| IBKR:{ib_txt} ", style="cyan" if ib.get("connected") else "dim")
    if mf.get("enabled"):
        h.append(f"| Meta:{int(mf.get('filtered', 0))}/{int(mf.get('evaluated', 0))} cut ", style="cyan")
    active_strat = str(data.get("active_strategy") or "").strip()
    if active_strat:
        short_strat = (
            active_strat.replace("multipod_v2", "MultiPod-v2")
            .replace("multipod_st_chand", "MultiPod")
            .replace("supertrend_adx", "ST")
            .replace("_conformal", "+Conf")
            .replace("_meta", "+Meta")
        )
        h.append(f"| {short_strat} ", style="dim")
    cat = data.get("catalyst_guard") or {}
    if isinstance(cat, dict) and cat.get("enabled"):
        v_syms = cat.get("vetoed_symbols") or []
        if cat.get("global_pause"):
            h.append("| CAT:HALT", style="bold red")
        elif v_syms:
            h.append(f"| CAT:VETO({len(v_syms)})", style="bold magenta")
        else:
            cat_lbl = "GEMINI" if cat.get("gemini_active") else "ON"
            h.append(f"| Cat:{cat_lbl}", style="cyan" if cat.get("gemini_active") else "dim")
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
    reg_post = data.get("regime_posterior") or {}
    if regime_raw:
        reg_short = (
            regime_raw.replace("TRENDING_HIGH_VOL", "TREND")
            .replace("MEAN_REVERTING_CHOP", "CHOP")
            .replace("LIQUIDITY_CASCADE", "CASCADE")
        )
        reg_style = "bold red" if reg_short == "CASCADE" else ("cyan" if reg_short == "TREND" else "yellow")
        p_map = {"TREND": reg_post.get("p_trend"), "CHOP": reg_post.get("p_chop"), "CASCADE": reg_post.get("p_cascade")}
        dom_p = p_map.get(reg_short)
        c_vel = float(reg_post.get("cascade_velocity") or 0.0)
        vel_tag = "▲" if c_vel >= 0.15 else ""
        reg_disp = f"{reg_short}({float(dom_p) * 100:.0f}%{vel_tag})" if dom_p is not None else reg_short
        h.append(" | Reg:", style="dim")
        h.append(reg_disp, style=reg_style)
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
    cx = m_intel.get("cross_exchange") if isinstance(m_intel.get("cross_exchange"), dict) else None
    if cx:
        if cx.get("coinbase_premium_bps") is not None:
            cbp = float(cx["coinbase_premium_bps"])
            h.append(" | CB:", style="dim")
            h.append(f"{cbp:+.1f}bp", style="green" if cbp >= 2.0 else ("red" if cbp <= -5.0 else "dim"))
        if cx.get("eth_btc_regime"):
            eb = str(cx["eth_btc_regime"])
            eb_lbl = "ALT" if eb == "ALT_SEASON" else ("BTC.D" if eb == "BTC_DOMINANCE" else "NEUT")
            h.append(" | ETH/BTC:", style="dim")
            h.append(eb_lbl, style="green" if eb == "ALT_SEASON" else ("yellow" if eb == "BTC_DOMINANCE" else "dim"))
        if cx.get("fear_greed_value") is not None:
            fg = int(cx["fear_greed_value"])
            h.append(" | F&G:", style="dim")
            h.append(f"{fg}", style="red" if fg <= 20 else ("green" if fg >= 75 else "dim"))
        iv_slope = float(cx.get("btc_iv_term_slope") or 0.0)
        put_skew = float(cx.get("btc_put_call_skew_25d") or 0.0)
        if iv_slope <= -3.0 or put_skew >= 5.0:
            h.append(" | Opt:STRESS(0.65x)", style="yellow")
        if cx.get("depeg_alert"):
            h.append(" | USDC DEPEG!", style="bold red")
    stbl = m_intel.get("stablecoins") if isinstance(m_intel.get("stablecoins"), dict) else None
    if stbl and stbl.get("total_b"):
        d7 = float(stbl.get("delta_7d_b") or 0.0)
        s_reg = str(stbl.get("regime") or "NEUTRAL")
        s_col = "green" if s_reg == "INFLOW_EXPANSION" else ("yellow" if s_reg == "LIQUIDITY_DRAIN" else "dim")
        h.append(" | Stbl7d:", style="dim")
        h.append(f"{d7:+.1f}B", style=s_col)
    macro = data.get("macro_shield") or {}
    if isinstance(macro, dict) and macro.get("enabled"):
        if macro.get("blackout"):
            h.append(" | MACRO:", style="dim")
            h.append(str(macro.get("reason", "BLACKOUT")).replace("MACRO_BLACKOUT: ", ""), style="bold yellow")
        elif macro.get("next_event") and macro.get("minutes_to_next") is not None:
            mins = float(macro["minutes_to_next"])
            if mins <= 24 * 60:
                nm = str((macro.get("next_event") or {}).get("name", "?"))
                h.append(" | Next Macro:", style="dim")
                h.append(f"{nm} in {int(mins // 60)}h{int(mins % 60):02d}m", style="yellow" if mins <= 120 else "dim")
    bh = data.get("beta_hedge") or {}
    if isinstance(bh, dict) and bh.get("hedge_active"):
        h.append(" | HEDGE:", style="dim")
        h.append(f"BTC ${float(bh.get('current_hedge_usd', 0.0)):+.0f}", style="bold magenta")
    h.append("\n")

    # Line 3: Microstructure & Execution Telemetry (with StateDB fallback if in-memory reset)
    l2_live = int(l2.get("live", 0))
    l2_total = int(l2.get("total", data["watchlist_count"]))
    l2_stale = int(l2.get("stale", 0))
    l2_style = "bold red" if l2_stale > 0 else ("cyan" if l2_live > 0 else "dim")
    l2_txt = f"{l2_live}/{l2_total} LIVE" if l2_stale == 0 else f"{l2_live}/{l2_total} ({l2_stale} STALE)"

    # Fallback maker % from SQLite fills (or filled orders table) if in-memory counter reset on restart
    m_ratio = float(ex.get("maker_fill_ratio", 0.0)) * 100.0
    if m_ratio == 0.0 and data["strategy_fills"]:
        typed_fills = [f for f in data["strategy_fills"] if f.get("order_type")]
        if typed_fills:
            lim_cnt = sum(1 for f in typed_fills if str(f.get("order_type") or "").upper() == "LIMIT")
            m_ratio = (lim_cnt / len(typed_fills)) * 100.0
    if m_ratio == 0.0 and data["orders"]:
        filled_ords = [o for o in data["orders"] if str(o.get("status") or "").upper() == "FILLED" and o.get("order_type")]
        if filled_ords:
            lim_cnt = sum(1 for o in filled_ords if str(o.get("order_type") or "").upper() == "LIMIT")
            m_ratio = (lim_cnt / len(filled_ords)) * 100.0

    lat_sig = ex.get("tick_to_signal_ms") or {}
    avg_ofi = float(l2.get("avg_ofi", 0.0))
    max_hwk = float(l2.get("max_hawkes", 0.0))
    h.append("L2: ", style="dim")
    h.append(f"{l2_txt} ", style=l2_style)
    h.append(
        f"(OBI:{float(l2.get('avg_obi', 0.0)):+.2f} OFI:{avg_ofi:+.2f} Hwk:{max_hwk:.2f} "
        f"Tox:{float(l2.get('avg_tox', 0.0)):.2f} LL:{float(l2.get('max_ll_bps', 0.0)):+.1f}bp) | "
        f"Maker:{m_ratio:.0f}% Amends:{int(ex.get('amends', 0))} Pulls:{int(ex.get('pulls', 0))} | "
        f"Lat p50/95:{float(lat_sig.get('p50', 0.0)):.1f}/{float(lat_sig.get('p95', 0.0)):.1f}ms | "
        f"MkOut 1/5/30s:{float(ex.get('markout_1s_bps', 0.0)):+.1f}/{float(ex.get('markout_5s_bps', 0.0)):+.1f}/{float(ex.get('markout_30s_bps', 0.0)):+.1f}bp | "
        f"Fees:${report.total_commissions:.4f} Up:{report.uptime_pct:.1f}%",
        style="dim",
    )
    header_panel = Panel(h, border_style="cyan", padding=(0, 1))

    # Conditional Alert Banner (active STATE_DRIFT, Catalyst Guard veto/halt, stale L2 feed, or Kill Switch >= 75%)
    alerts: list[str] = []
    active_drift = data.get("active_drift") or []
    if active_drift:
        drift_summary = ", ".join(
            f"{d.get('symbol')} (local={d.get('local_qty')} vs broker={d.get('broker_qty')})"
            for d in active_drift[:3]
        )
        alerts.append(f"STATE_DRIFT ACTIVE: {drift_summary}")
    if isinstance(cat, dict):
        if cat.get("global_pause"):
            alerts.append("CATALYST HALT ACTIVE: Exchange-wide entry pause engaged")
        elif cat.get("vetoed_symbols"):
            alerts.append(f"CATALYST VETO ACTIVE: {', '.join(str(s) for s in cat['vetoed_symbols'][:5])}")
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
    entry_ts_map: dict[tuple[str, str], datetime] = data.get("entry_ts_by_sym_side") or {}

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
    t.add_column("Liq", justify="right", no_wrap=True)
    t.add_column("Age/F8h", justify="right", style="dim", no_wrap=True)
    t.add_column("UPL", justify="right", no_wrap=True)
    t.add_column("OBI/OFI", justify="right", no_wrap=True)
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
            ofi_val = m_info.get("ofi")
            tox_val = m_info.get("tox")

            if obi_val is not None:
                c_obi = "green" if obi_val > 0.15 else ("red" if obi_val < -0.15 else "dim")
                if ofi_val is not None:
                    c_ofi = "green" if ofi_val > 0.15 else ("red" if ofi_val < -0.15 else "dim")
                    obi_str = f"[{c_obi}]{obi_val:+.2f}[/]/[{c_ofi}]{ofi_val:+.2f}[/]"
                else:
                    obi_str = f"[{c_obi}]{obi_val:+.2f}[/]"
            else:
                obi_str = "[dim]-[/dim]"
            tox_str = (
                f"[{'bold red' if tox_val > 0.65 else ('yellow' if tox_val > 0.45 else 'dim')}]{tox_val:.2f}[/]"
                if tox_val is not None
                else "[dim]-[/dim]"
            )
            f8h = funding_map.get(sym_full)
            pos_ts = p.updated_at
            db_entry_ts = entry_ts_map.get((sym_full.upper(), "BUY" if is_long else "SELL"))
            if db_entry_ts is not None and (
                pos_ts is None or abs((datetime.now(timezone.utc) - pos_ts).total_seconds()) < 15.0
            ):
                pos_ts = db_entry_ts
            age_fund = f"{_fmt_age(pos_ts)}/{f8h:+.3f}%" if f8h is not None else _fmt_age(pos_ts)

            if p.liq_price and p.liq_price > 0:
                liq_dist = (
                    abs(p.market_price - p.liq_price) / p.market_price * 100.0
                    if p.market_price > 0
                    else 99.0
                )
                liq_col = "bold red" if liq_dist < 8.0 else ("yellow" if liq_dist < 18.0 else "dim")
                liq_str = f"[{liq_col}]{_fmt_price(p.liq_price)}[/{liq_col}]"
            else:
                liq_str = "[green]SAFE[/green]"

            row_style = "on grey15" if ((tox_val is not None and tox_val > 0.65) or dist_pct < 0.8) else ""
            t.add_row(
                sym_short,
                side_txt,
                f"{abs(p.quantity):.4g}",
                _fmt_price(p.avg_entry_price),
                _fmt_price(p.market_price),
                f"${notional:,.1f}({eq_share:.0f}%)",
                sl_str,
                liq_str,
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
        elif ev_type == "MACRO_BE_LOCK":
            badge = "[yellow]MACRO_BE[/yellow]"
        elif ev_type == "CATALYST_GUARD":
            badge = "[bold magenta]CAT_VETO[/bold magenta]"
        elif ev_type == "CATALYST_BE_LOCK":
            badge = "[magenta]CAT_BE[/magenta]"
        elif ev_type == "BETA_HEDGE":
            badge = "[magenta]BETA_HDG[/magenta]"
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
    adx_thr = float(m.get("adx_thr") or 20.0)
    flip_pct = m.get("flip_pct")
    note = str(m.get("note") or "").strip()

    if htf_trend and htf_adx is not None:
        adx_f = float(htf_adx)
        if adx_f < adx_thr:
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

    if note == "CATALYST":
        return htf_s, fl_s, "[bold magenta]🛡 CAT VETO[/bold magenta]", 1, fl_f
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
        return htf_s, fl_s, f"[dim]CHOP(ADX<{adx_thr:.0f})[/dim]", 4, fl_f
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
    t.add_column("OFI", justify="right", no_wrap=True)
    if full_width:
        t.add_column("Hwk", justify="right", no_wrap=True)
        t.add_column("CVD", justify="right", no_wrap=True)
    t.add_column("Tox", justify="right", no_wrap=True)
    if full_width:
        t.add_column("LL", justify="right", no_wrap=True)
    t.add_column("F8h", justify="right", style="dim", no_wrap=True)

    cat_vetoes = set((data.get("catalyst_guard") or {}).get("vetoed_symbols") or [])

    if enriched:
        for _, _, _, sym, m, htf_s, fl_s, state_s in enriched[:max_rows]:
            if sym in cat_vetoes:
                state_s = "[bold magenta]🛡 CAT VETO[/bold magenta]"
            sprd = f"{m['sprd']:.1f}" if "sprd" in m else "-"
            obi = m.get("obi") if "obi" in m else legacy_obi.get(sym)
            obi_s = f"[{'green' if obi > 0.15 else ('red' if obi < -0.15 else 'dim')}]{obi:+.2f}[/]" if obi is not None else "[dim]-[/dim]"
            ofi = m.get("ofi")
            ofi_s = f"[{'green' if ofi > 0.15 else ('red' if ofi < -0.15 else 'dim')}]{ofi:+.2f}[/]" if ofi is not None else "[dim]-[/dim]"
            tox = m.get("tox")
            tox_s = f"[{'bold red' if tox > 0.65 else ('yellow' if tox > 0.45 else 'dim')}]{tox:.2f}[/]" if tox is not None else "[dim]-[/dim]"
            f8h = funding_map.get(sym)
            f8h_s = f"{f8h:+.3f}%" if f8h is not None else "-"
            hot_tag = str(m.get("hot_tag") or "")
            sym_disp = f"{sym.replace('USDT', '')}[bold yellow]*[/bold yellow]" if hot_tag else sym.replace("USDT", "")
            if hot_tag and ("MID-TREND" in state_s or state_s == "[dim]-[/dim]"):
                chg_p = float(m.get("chg_24h_pct") or 0.0)
                tag_col = "green" if "SURGE" in hot_tag else ("red" if "DUMP" in hot_tag else "yellow")
                state_s = f"[{tag_col}]{hot_tag[:6]} {chg_p:+.0f}%[/{tag_col}]"
            if full_width:
                hwk = m.get("hawkes")
                if m.get("hawkes_exh"):
                    hwk_s = "[bold green]⚡EXH[/bold green]"
                elif hwk is not None:
                    hwk_s = f"[{'bold red' if hwk >= 2.5 else ('yellow' if hwk >= 1.5 else 'dim')}]{hwk:.2f}[/]"
                else:
                    hwk_s = "[dim]-[/dim]"
                cvd = m.get("cvd")
                cvd_s = f"{cvd:+.0f}" if cvd is not None else "-"
                ll = m.get("ll")
                ll_s = f"{ll:+.1f}" if ll is not None else "-"
                t.add_row(sym_disp, htf_s, fl_s, state_s, sprd, obi_s, ofi_s, hwk_s, cvd_s, tox_s, ll_s, f8h_s)
            else:
                t.add_row(sym_disp, htf_s, fl_s, state_s, sprd, obi_s, ofi_s, tox_s, f8h_s)
    else:
        t.add_row("[dim]No watchlist loaded[/dim]", *(["-"] * (11 if full_width else 8)))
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

    # Compute maker ratio & lookup table per strategy from StateDB fills
    def _short_sid(raw: str) -> str:
        s = (raw or "supertrend_adx").strip().lower()
        if "multipod" in s:
            return "multipod"
        if "chandelier" in s:
            return "chand"
        if "liq" in s:
            return "liqsniper"
        return s.replace("_adx", "").replace("supertrend", "strend").replace("_meta", "")[:10]

    strat_fees: dict[str, float] = defaultdict(float)
    strat_total_fills: dict[str, int] = defaultdict(int)
    strat_maker_fills: dict[str, int] = defaultdict(int)
    sym_strat_times: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for f in fills:
        raw_sid = str(f.get("strategy_id") or "")
        if not raw_sid:
            continue
        short = _short_sid(raw_sid)
        strat_fees[short] += float(f.get("commission") or 0.0)
        strat_total_fills[short] += 1
        if str(f.get("order_type") or "").upper() == "LIMIT":
            strat_maker_fills[short] += 1
        sym_k = str(f.get("symbol") or "").upper()
        if sym_k and f.get("timestamp"):
            try:
                ts_s = datetime.fromisoformat(str(f["timestamp"]).replace("Z", "+00:00")).timestamp()
                sym_strat_times[sym_k].append((ts_s, short))
            except Exception:
                pass
    for lst in sym_strat_times.values():
        lst.sort(key=lambda x: x[0])

    if closed_rows:
        grouped_pnls: dict[str, list[float]] = defaultdict(list)
        for r in closed_rows:
            sym_k = str(r.get("symbol") or "").upper()
            pnl_v = float(r.get("closedPnl") or 0.0)
            c_ms = float(r.get("createdTime") or 0.0)
            c_s = c_ms / 1000.0 if c_ms > 1e11 else c_ms
            matched = "strend"
            for f_ts, s_lbl in sym_strat_times.get(sym_k, ()):
                if c_s <= 0 or f_ts <= c_s + 5.0:
                    matched = s_lbl
            if sym_k not in sym_strat_times and strat_total_fills:
                matched = next(iter(strat_total_fills.keys()))
            grouped_pnls[matched].append(pnl_v)

        for s_lbl, pnls in grouped_pnls.items():
            wins = [x for x in pnls if x > 0]
            losses = [x for x in pnls if x <= 0]
            wr = len(wins) / len(pnls) * 100.0
            avg_w = (sum(wins) / len(wins)) if wins else 0.0
            avg_l = (sum(losses) / len(losses)) if losses else 0.0
            net = sum(pnls)
            col = "green" if net >= 0 else "red"
            mkr_pct = (
                strat_maker_fills[s_lbl] / strat_total_fills[s_lbl] * 100.0
                if strat_total_fills.get(s_lbl, 0) > 0
                else 0.0
            )
            fee_val = strat_fees[s_lbl] if strat_fees.get(s_lbl, 0.0) > 0 else report.total_commissions
            t.add_row(
                s_lbl,
                str(len(pnls)),
                f"{wr:.0f}%",
                f"+{avg_w:.2f}/-{abs(avg_l):.2f}",
                f"[{col}]${net:+.2f}[/{col}]",
                f"{mkr_pct:.0f}%",
                f"${fee_val:.3f}",
            )
    else:
        fallback_lbl = _short_sid(str(data.get("active_strategy") or "multipod"))
        t.add_row(fallback_lbl, "0", "-", "-", "$0.00", "-", f"${report.total_commissions:.3f}")

    # 2. 24h Equity Sparkline + Authoritative All-Time Peak / DD + $250 Goal Progress
    rrs = data.get("risk_runtime_state") or {}
    eq_txt = Text("\n24h Equity Curve: ", style="dim")
    eq_txt.append(_sparkline(eq_series, width=32), style="cyan")
    cur_eq = eq_series[-1] if eq_series else float(report.latest_equity or 0.0)
    auth_peak = max(float(rrs.get("peak_equity") or 0.0), max(eq_series) if eq_series else 0.0, cur_eq)
    if auth_peak > 0:
        cur_dd = max(0.0, (auth_peak - cur_eq) / auth_peak * 100.0)
        eq_txt.append(f"\nPeak: ${auth_peak:,.2f} | Now: ${cur_eq:,.2f} | DD: ", style="dim")
        eq_txt.append(f"{cur_dd:.2f}%", style="yellow" if cur_dd >= 5.0 else "white")
        eq_txt.append(" | $250 Goal: ", style="dim")
        eq_txt.append_text(_progress_bar(cur_eq, 250.0, width=8))
    else:
        eq_txt.append("\nPeak: N/A  |  Waiting for heartbeats...", style="dim")

    shadow = data.get("shadow_leaderboard") or []
    if shadow:
        eq_txt.append("\nShadow Arena: ", style="dim")
        for idx, row in enumerate(shadow[:3]):
            sid = (
                str(row.get("strategy_id", ""))
                .replace("chandelier_trend", "chand")
                .replace("supertrend_ensemble", "ens")
                .replace("liq_exhaustion_sniper", "liq")[:8]
            )
            ret_p = float(row.get("return_pct", 0.0))
            tr_c = int(row.get("trades", 0))
            b_wt = row.get("bandit_mult")
            wt_s = f"•{float(b_wt):.2f}x" if b_wt is not None else ""
            col = "green" if ret_p > 0 else ("red" if ret_p < 0 else "dim")
            if idx > 0:
                eq_txt.append(" | ", style="dim")
            eq_txt.append(f"{sid} {ret_p:+.1f}%({tr_c}t{wt_s})", style=col)

    decay_state = data.get("alpha_decay_state") or {}
    if isinstance(decay_state, dict):
        throttled_syms = [
            s.replace("USDT", "")
            for s, info in (decay_state.get("symbols") or {}).items()
            if isinstance(info, dict) and info.get("throttled")
        ]
        if throttled_syms:
            eq_txt.append(f"\nCUSUM Throttled(25%): {', '.join(throttled_syms[:5])}", style="yellow")

    return Panel(Group(t, eq_txt), border_style="cyan", padding=(0, 1))


def _build_intel_and_pods_panel(data: dict[str, Any]) -> Layout:
    """View [4]: Deep Quant Intelligence (Student-t HMM, Cross-Exchange, Catalyst Guard & Thompson Bandit)."""
    left_t = Table(title="HMM Regime Posterior, Cross-Exchange & Shields", expand=True, box=None, pad_edge=False, padding=(0, 1))
    left_t.add_column("Signal / Layer", style="bold white", no_wrap=True)
    left_t.add_column("Live Reading", no_wrap=True)
    left_t.add_column("Quant Interpretation", style="dim")

    reg = str(data.get("market_regime") or "UNKNOWN")
    rp = data.get("regime_posterior") or {}
    if rp:
        left_t.add_row(
            "Student-t HMM",
            f"[cyan]TREND {float(rp.get('p_trend', 0)) * 100:.1f}%[/cyan] | "
            f"[yellow]CHOP {float(rp.get('p_chop', 0)) * 100:.1f}%[/yellow] | "
            f"[red]CASC {float(rp.get('p_cascade', 0)) * 100:.1f}%[/red]",
            f"Vel:{float(rp.get('cascade_velocity', 0)):+.2f} Ent:{float(rp.get('entropy', 0)):.2f}",
        )
    else:
        left_t.add_row("Market Regime", reg, "Waiting for HMM posterior heartbeat")

    l2 = data.get("l2_telemetry") or {}
    left_t.add_row(
        "L2 OFI & Hawkes",
        f"OBI:{float(l2.get('avg_obi', 0)):+.2f} | OFI:{float(l2.get('avg_ofi', 0)):+.2f} | Hwk:{float(l2.get('max_hawkes', 0)):.2f}",
        "Pulls resting quotes if Hwk>=2.5 or adverse OFI>=0.70",
    )

    mi = data.get("market_intel") or {}
    cx = mi.get("cross_exchange") if isinstance(mi.get("cross_exchange"), dict) else {}
    dv = mi.get("dvol") if isinstance(mi.get("dvol"), dict) else {}
    if cx:
        eb = str(cx.get("eth_btc_regime") or "NEUTRAL")
        left_t.add_row(
            "ETH/BTC 4h Regime",
            f"[{'green' if eb == 'ALT_SEASON' else ('yellow' if eb == 'BTC_DOMINANCE' else 'white')}]{eb}[/]",
            "0.5x alt-LONG sizer active during BTC_DOMINANCE",
        )
        cbp = cx.get("coinbase_premium_bps")
        if cbp is not None:
            left_t.add_row("Coinbase Spot Prem", f"{float(cbp):+.2f} bps", "US institutional spot buying vs perp")
        iv_slope = cx.get("btc_iv_term_slope")
        skew_25 = cx.get("btc_put_call_skew_25d")
        dvol_v = dv.get("dvol")
        left_t.add_row(
            "Deribit Options IV",
            f"DVOL:{float(dvol_v):.1f}" if dvol_v else "DVOL:-",
            f"7d-30d Slope:{float(iv_slope or 0):+.1f} | 25d Put Skew:{float(skew_25 or 0):+.1f}",
        )
        usdc = cx.get("usdc_peg")
        fg = cx.get("fear_greed_value")
        left_t.add_row(
            "USDC Peg & F&G",
            f"USDC:${float(usdc):.4f}" if usdc else "USDC:-",
            f"Fear & Greed: {fg if fg is not None else '-'} ({cx.get('fear_greed_label') or '-'})",
        )

    alt_v = mi.get("alt_venues") if isinstance(mi.get("alt_venues"), dict) else {}
    if alt_v:
        hl_m = float(alt_v.get("hl_watchlist_oi_m") or 0.0)
        sb = ", ".join(alt_v.get("spot_backed") or []) or "None"
        pf = ", ".join(alt_v.get("perp_froth") or []) or "None"
        left_t.add_row(
            "Hyperliquid & Spot",
            f"[cyan]HL OI: ${hl_m:,.1f}M[/cyan] | SpotLead: {sb}",
            f"Perp-Froth Trim(0.65x): {pf}",
        )

    stbl_i = mi.get("stablecoins") if isinstance(mi.get("stablecoins"), dict) else {}
    if stbl_i and stbl_i.get("total_b"):
        s_reg = str(stbl_i.get("regime") or "NEUTRAL")
        sc = "green" if s_reg == "INFLOW_EXPANSION" else ("yellow" if s_reg == "LIQUIDITY_DRAIN" else "white")
        left_t.add_row(
            "USDT+USDC Fuel",
            f"[{sc}]${float(stbl_i['total_b']):.1f}B ({float(stbl_i.get('delta_7d_b', 0)):+.2f}B/7d)[/{sc}]",
            f"30d: {float(stbl_i.get('delta_30d_b', 0)):+.2f}B | Regime: {s_reg}",
        )

    ul_i = mi.get("token_unlocks") if isinstance(mi.get("token_unlocks"), dict) else {}
    if ul_i:
        act_u = ", ".join(ul_i.get("active_long_vetoes") or [])
        up_u = ", ".join(ul_i.get("upcoming_5d") or []) or "None"
        u_st = f"[bold yellow]LONG VETO({act_u})[/bold yellow]" if act_u else "[green]CLEAR[/green]"
        left_t.add_row("VC Cliff Unlocks", u_st, f"Upcoming 5d Cliffs: {up_u}")

    sess_i = mi.get("session") if isinstance(mi.get("session"), dict) else {}
    if sess_i:
        left_t.add_row(
            "Session & Funding",
            f"{sess_i.get('name', '-')} ({float(sess_i.get('mult', 1.0)):.2f}x)",
            f"Next 8h Funding Snapshot in {float(sess_i.get('mins_to_funding', 0)):.0f}m",
        )

    macro = data.get("macro_shield") or {}
    if isinstance(macro, dict):
        m_st = "[bold yellow]BLACKOUT[/bold yellow]" if macro.get("blackout") else "[green]CLEAR[/green]"
        nxt = (macro.get("next_event") or {}).get("name", "None")
        mins = macro.get("minutes_to_next")
        m_desc = f"Next: {nxt} ({int(float(mins)//60)}h{int(float(mins)%60):02d}m)" if mins is not None else "Calendar active"
        left_t.add_row("Macro Event Shield", m_st, m_desc)

    cat = data.get("catalyst_guard") or {}
    if isinstance(cat, dict):
        v_syms = cat.get("vetoed_symbols") or []
        c_st = (
            "[bold red]GLOBAL PAUSE[/bold red]"
            if cat.get("global_pause")
            else (f"[bold magenta]VETO({', '.join(v_syms)})[/bold magenta]" if v_syms else "[green]CLEAR[/green]")
        )
        left_t.add_row("Catalyst Veto Guard", c_st, f"Engine: {cat.get('model', 'deterministic_fallback')}")

    urot = data.get("universe_rotation") or {}
    if isinstance(urot, dict) and urot:
        leaders = urot.get("leaders") or []
        coiled = urot.get("coiled") or []
        ld_txt = (
            f"[green]Lead: {', '.join(leaders)}[/green]"
            if leaders
            else (f"[cyan]Coiled: {', '.join(coiled[:5])}[/cyan]" if coiled else "[dim]Lead: None[/dim]")
        )
        bn = ", ".join(urot.get("benched") or []) or "None"
        left_t.add_row("Universe Rotator", ld_txt, f"Exhaustion Benched(ER>0.355): {bn}")

    dyn_info = data.get("dynamic_universe") or {}
    if isinstance(dyn_info, dict) and dyn_info.get("enabled"):
        d_act = dyn_info.get("dynamic_active") or []
        d_max = int(dyn_info.get("max_dynamic_pairs") or 15)
        d_scan = int(dyn_info.get("scanned_perps") or 0)
        preview = ", ".join(
            f"{str(it.get('symbol', '')).replace('USDT', '')}({float(it.get('chg_24h_pct', 0)):+.0f}%)"
            for it in d_act[:6]
        ) or "Scanning..."
        left_t.add_row(
            "Dynamic Hot Radar",
            f"[bold yellow]{len(d_act)}/{d_max} HOT[/bold yellow] ({d_scan} scanned)",
            preview,
        )

    evo = data.get("evolution_manifest") or {}
    if isinstance(evo, dict) and isinstance(evo.get("incumbent"), dict):
        inc = evo["incumbent"]
        prom = bool(evo.get("shadow_promotion_recommended"))
        ev_badge = "[bold yellow]PROMOTE SHADOW[/bold yellow]" if prom else "[cyan]CHAMPION HELD[/cyan]"
        left_t.add_row(
            "Nightly Evolution",
            ev_badge,
            f"3Y:{float(inc.get('full_return_pct', 0)):+.1f}% OOS:{float(inc.get('oos_return_pct', 0)):+.1f}% "
            f"Shp:{float(inc.get('full_sharpe', 0)):.2f} DSR:{float(inc.get('deflated_sharpe', 0)):.3f}",
        )

    right_t = Table(title="Thompson Sampling Bandit & Shadow Arena Pods", expand=True, box=None, pad_edge=False, padding=(0, 1))
    right_t.add_column("Pod / Challenger", style="bold white", no_wrap=True)
    right_t.add_column("Ret%", justify="right", no_wrap=True)
    right_t.add_column("MaxDD", justify="right", no_wrap=True)
    right_t.add_column("PF", justify="right", no_wrap=True)
    right_t.add_column("Opn/Tr", justify="right", no_wrap=True)
    right_t.add_column("Bandit Wt", justify="right", no_wrap=True)

    bandit_map = {str(b.get("arm_id")): b for b in (data.get("bandit_summary") or []) if isinstance(b, dict)}
    shadow_rows = data.get("shadow_leaderboard") or []
    seen_arms: set[str] = set()
    for r in shadow_rows:
        aid = str(r.get("strategy_id", ""))
        seen_arms.add(aid)
        ret_p = float(r.get("return_pct", 0.0))
        wt = float(r.get("bandit_mult") or (bandit_map.get(aid) or {}).get("multiplier") or 1.0)
        opn_c = int(r.get("open_positions", 0))
        trd_c = int(r.get("trades", 0))
        rc = "green" if ret_p > 0 else ("red" if ret_p < 0 else "dim")
        wc = "bold green" if wt >= 1.05 else ("yellow" if wt <= 0.90 else "cyan")
        right_t.add_row(
            aid[:22],
            f"[{rc}]{ret_p:+.2f}%[/{rc}]",
            f"{float(r.get('max_dd_pct', 0.0)):.1f}%",
            f"{float(r.get('profit_factor', 0.0)):.2f}",
            f"{opn_c}/{trd_c}",
            f"[{wc}]{wt:.2f}x[/{wc}]",
        )
    for aid, b in bandit_map.items():
        if aid in seen_arms:
            continue
        wt = float(b.get("multiplier", 1.0))
        wc = "bold green" if wt >= 1.05 else ("yellow" if wt <= 0.90 else "cyan")
        right_t.add_row(
            aid[:22],
            f"[dim]{float(b.get('mean_bps', 0.0)):+.0f}bp/tr[/dim]",
            "-",
            f"W:{float(b.get('win_prob', 0.5)) * 100:.0f}%",
            f"-/{int(b.get('trades', 0))}",
            f"[{wc}]{wt:.2f}x[/{wc}]",
        )
    if not shadow_rows and not bandit_map:
        right_t.add_row("[dim]No shadow/bandit telemetry yet[/dim]", "-", "-", "-", "-", "-")

    pane = Layout(name="intel_body")
    pane.split_row(
        Layout(Panel(left_t, border_style="cyan", padding=(0, 1)), name="intel_left", ratio=3),
        Layout(Panel(right_t, border_style="magenta", padding=(0, 1)), name="intel_right", ratio=2),
    )
    return pane


def _build_footer(data: dict[str, Any], view_mode: str) -> Text:
    utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    loc_str = datetime.now().strftime("%H:%M:%S Local")
    f = Text()
    f.append(f" {utc_str} | {loc_str} | StateDB: {data.get('db_last_write', 'N/A')}  |  ", style="dim")
    for key, label in (("1", "Overview"), ("2", "Watchlist"), ("3", "Orders"), ("4", "Intel & Pods")):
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
        max_rows=max(40, int(data.get("watchlist_count") or 33)) if view_mode == "2" else 13,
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
    elif view_mode == "4":
        rows.append(Layout(_build_intel_and_pods_panel(data), name="body", ratio=1))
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



render_dashboard = _render_dashboard
