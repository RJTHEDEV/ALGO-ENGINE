"""Strictly Read-Only Async Web Cockpit Server (HTTP + SSE + Live TradingView Candlesticks).

Exposes ``data_store/trades.db`` (WAL) and read-only broker market snapshots over
``http://127.0.0.1:8501`` with zero order-mutating methods—100% compliant with
Non-Negotiable Invariant #5 (Read-Only UI decoupled from ``LiveRunner``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd

from config.settings import Settings, get_settings
from core.models import AssetClass, Instrument, Position, bars_to_dataframe, ensure_utc, utc_now
from data.store import ParquetBarStore
from strategy.crypto_algos import compute_atr_series, compute_supertrend
from ui.data_loader import (
    _get_dashboard_bybit_adapter,
    deduplicate_decisions,
    fetch_dashboard_data,
    silence_tui_background_loggers,
)

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,24}$")
_VALID_TFS = {"15m": timedelta(minutes=15), "1h": timedelta(hours=1), "4h": timedelta(hours=4)}
_CANDLE_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


def _json_bytes(payload: Any) -> bytes:
    if _orjson is not None:
        return _orjson.dumps(payload)
    return json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")


def _next_hour_seconds(now: datetime | None = None) -> int:
    cur = now or datetime.now(timezone.utc)
    nxt = (cur + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
    return max(0, int((nxt - cur).total_seconds()))


def _short_pod_label(raw_pod: str) -> str:
    s = (raw_pod or "").strip().lower()
    if "scalper" in s:
        return "Scalper v2"
    if "chandelier" in s:
        return "Chandelier"
    if "supertrend" in s:
        return "Supertrend"
    if "liq" in s:
        return "Liq Sniper"
    if "multipod" in s:
        return "MultiPod v2"
    return raw_pod or "MultiPod v2"


def _scan_priority(scan_state: str, note: str, stale: bool) -> int:
    if stale:
        return 0
    if note == "CATALYST":
        return 1
    return {
        "IN_LONG": 0,
        "IN_SHORT": 0,
        "READY_LONG": 1,
        "READY_SHORT": 1,
        "WAIT_LONG": 2,
        "WAIT_SHORT": 2,
        "MID_TREND": 3,
        "CHOP": 4,
    }.get(scan_state, 5)


def build_web_snapshot(
    data: dict[str, Any],
    settings: Settings,
    *,
    goal_usd: float = 250.0,
) -> dict[str, Any]:
    """Transform ``fetch_dashboard_data`` output into a rich JSON view-model for the Web Cockpit."""
    now_utc = datetime.now(timezone.utc)
    report = data["report"]
    hb = data.get("heartbeat")
    l2 = data.get("l2_telemetry") or {}
    ex = data.get("exec_metrics") or {}
    mf = data.get("meta_filter") or {}
    ib = data.get("ibkr_status") or {}
    btc = data.get("btc_macro")
    m_intel = data.get("market_intel") or {}
    cat = data.get("catalyst_guard") or {}
    macro = data.get("macro_shield") or {}
    urot = data.get("universe_rotation") or {}
    dyn_u = data.get("dynamic_universe") or {}
    owner_map = data.get("strategy_owner_state") or {}
    ts_state = data.get("trailing_stop_state") or {}
    ptp_state = data.get("partial_tp_state") or {}

    hb_status = "IDLE"
    hb_age_s = -1
    if hb:
        hb_status = str(hb.get("status") or "IDLE")
        try:
            hb_dt = ensure_utc(hb["timestamp"])
            hb_age_s = max(0, int((now_utc - hb_dt).total_seconds()))
        except Exception:
            hb_age_s = -1

    positions_raw: list[Position] = list(data.get("positions") or [])
    eq = float(report.latest_equity or 0.0)
    total_upl = sum(float(p.unrealized_pnl) for p in positions_raw)
    total_notional = sum(float(p.notional_value) for p in positions_raw)
    used_lev = (total_notional / eq) if eq > 0 else 0.0

    rrs = data.get("risk_runtime_state") or {}
    today_utc = now_utc.date().isoformat()
    d_start = float(rrs.get("daily_start_equity") or 0.0) if rrs.get("utc_day") == today_utc else 0.0
    if d_start > 0 and eq > 0:
        daily_dd_pct = max(0.0, (d_start - eq) / d_start) * 100.0
    else:
        daily_dd_pct = max(0.0, -float(report.equity_change_pct))

    peak_eq = max(float(rrs.get("peak_equity") or 0.0), eq)
    peak_dd_pct = ((peak_eq - eq) / peak_eq * 100.0) if (peak_eq > 0 and eq > 0) else 0.0

    rt_parts = str(data.get("risk_throttle") or "FULL|1.00|0.0000").split("|")
    risk_mode = rt_parts[0] if rt_parts else "FULL"
    risk_scale = float(rt_parts[1]) if len(rt_parts) > 1 else 1.0

    # Maker fill ratio with SQLite fallback
    m_ratio_pct = float(ex.get("maker_fill_ratio") or 0.0) * 100.0
    if m_ratio_pct == 0.0 and data.get("strategy_fills"):
        typed = [f for f in data["strategy_fills"] if f.get("order_type")]
        if typed:
            m_ratio_pct = sum(1 for f in typed if str(f.get("order_type", "")).upper() == "LIMIT") / len(typed) * 100.0
    if m_ratio_pct == 0.0 and data.get("orders"):
        filled_o = [o for o in data["orders"] if str(o.get("status", "")).upper() == "FILLED" and o.get("order_type")]
        if filled_o:
            m_ratio_pct = sum(1 for o in filled_o if str(o.get("order_type", "")).upper() == "LIMIT") / len(filled_o) * 100.0

    per_sym: dict[str, dict[str, Any]] = l2.get("per_sym") or {}
    per_sym_obi: dict[str, float] = l2.get("per_sym_obi") or {}
    funding_map: dict[str, float] = data.get("funding_by_sym") or {}
    dyn_active_map: dict[str, dict[str, Any]] = {
        str(it["symbol"]): it
        for it in (dyn_u.get("dynamic_active") or [])
        if isinstance(it, dict) and it.get("symbol")
    }

    # 1. Serialize Open Positions with exact R-Multiple geometry
    pos_cards: list[dict[str, Any]] = []
    open_pos_side_by_sym: dict[str, str] = {}
    ptp_r_map = (ptp_state.get("initial_r") or {}) if isinstance(ptp_state, dict) else {}
    ptp_stages = (ptp_state.get("scaled_stage") or {}) if isinstance(ptp_state, dict) else {}

    for p in sorted(positions_raw, key=lambda x: x.unrealized_pnl, reverse=True):
        sym = p.instrument.symbol
        side = "LONG" if p.quantity > 0 else "SHORT"
        open_pos_side_by_sym[sym] = side
        entry_px = float(p.avg_entry_price)
        mark_px = float(p.market_price or entry_px)
        sl_px = float(p.stop_loss) if p.stop_loss and p.stop_loss > 0 else None

        be_locked = bool(
            sl_px is not None
            and ((p.quantity > 0 and sl_px >= entry_px) or (p.quantity < 0 and sl_px <= entry_px))
        )

        # Anchor initial 1R price distance from persisted state or current SL (if not yet trailed past entry)
        init_r = float(ts_state.get(sym) or ptp_r_map.get(sym) or 0.0)
        if init_r <= 0.0 and sl_px is not None and not be_locked:
            init_r = abs(entry_px - sl_px)
        if init_r <= 0.0:
            init_r = max(entry_px * 0.035, 1e-8)

        sign = 1.0 if p.quantity > 0 else -1.0
        cur_r = sign * (mark_px - entry_px) / max(init_r, 1e-12)
        sl_r = (sign * (sl_px - entry_px) / max(init_r, 1e-12)) if sl_px is not None else -1.0
        be_px = entry_px + sign * 1.5 * init_r
        tp1_px = entry_px + sign * float(settings.partial_tp_r_multiple) * init_r
        tp2_px = entry_px + sign * float(settings.partial_tp_stage2_r_multiple) * init_r

        age_s = max(0.0, (now_utc - ensure_utc(p.updated_at)).total_seconds())
        age_h = int(age_s // 3600)
        age_m = int((age_s % 3600) // 60)
        age_lbl = f"{age_h // 24}d{age_h % 24:02d}h" if age_h >= 48 else f"{age_h:02d}h{age_m:02d}m"

        liq_px = float(p.liq_price) if (p.liq_price and p.liq_price > 0) else None
        liq_dist_pct = (abs(mark_px - liq_px) / mark_px * 100.0) if (liq_px and mark_px > 0) else None

        sym_m = per_sym.get(sym) or {}
        ptp_stage = int(ptp_stages.get(sym) or 0)
        upl_pct = (sign * (mark_px - entry_px) / max(entry_px, 1e-12)) * 100.0

        pos_cards.append(
            {
                "symbol": sym,
                "short_symbol": sym.replace("USDT", ""),
                "side": side,
                "quantity": abs(float(p.quantity)),
                "entry_price": entry_px,
                "mark_price": mark_px,
                "stop_loss": sl_px,
                "liq_price": liq_px,
                "liq_dist_pct": round(liq_dist_pct, 2) if liq_dist_pct is not None else None,
                "is_liq_safe": liq_px is None,
                "notional_usd": round(float(p.notional_value), 2),
                "equity_share_pct": round((float(p.notional_value) / eq * 100.0), 1) if eq > 0 else 0.0,
                "upl_usd": round(float(p.unrealized_pnl), 2),
                "upl_pct": round(upl_pct, 2),
                "age_label": age_lbl,
                "age_hours": round(age_s / 3600.0, 2),
                "be_locked": be_locked,
                "current_r": round(cur_r, 2),
                "sl_r": round(sl_r, 2),
                "initial_r": init_r,
                "be_trigger_price": be_px,
                "tp1_price": tp1_px,
                "tp2_price": tp2_px,
                "tp1_done": ptp_stage >= 1,
                "tp2_done": ptp_stage >= 2,
                "owner_pod": _short_pod_label(str(owner_map.get(sym) or data.get("active_strategy") or "multipod")),
                "obi": float(sym_m.get("obi", per_sym_obi.get(sym, 0.0)) or 0.0),
                "ofi": float(sym_m.get("ofi", 0.0) or 0.0),
                "toxicity": float(sym_m.get("tox", 0.0) or 0.0),
                "funding_8h_pct": round(float(funding_map.get(sym, 0.0)), 4) if sym in funding_map else None,
                "is_hot": sym in dyn_active_map or bool(sym_m.get("hot_tag")),
            }
        )

    # 2. Serialize Full Watchlist & Dynamic Hot-Mover Matrix
    cat_vetoes = set((cat.get("vetoed_symbols") or []) if isinstance(cat, dict) else [])
    syms = list(data.get("watchlist_symbols") or sorted(per_sym.keys() or per_sym_obi.keys()))
    watchlist_rows: list[dict[str, Any]] = []
    cocked_cnt = 0
    hot_cnt = 0

    for sym in syms:
        m = dict(per_sym.get(sym) or {})
        dyn_meta = dyn_active_map.get(sym) or {}
        if sym in open_pos_side_by_sym and not str(m.get("scan_state", "")).startswith("IN_"):
            m["scan_state"] = f"IN_{open_pos_side_by_sym[sym]}"
        st = str(m.get("scan_state") or "-")
        if st in {"READY_LONG", "READY_SHORT", "WAIT_LONG", "WAIT_SHORT"}:
            cocked_cnt += 1

        hot_tag = str(m.get("hot_tag") or dyn_meta.get("tag") or "")
        is_hot = bool(hot_tag)
        if is_hot:
            hot_cnt += 1
        note = "CATALYST" if sym in cat_vetoes else str(m.get("note") or "").strip()
        stale = bool(m.get("stale", False))
        flip_val = float(m["flip_pct"]) if m.get("flip_pct") is not None else 99.9
        adx_val = float(m["htf_adx"]) if m.get("htf_adx") is not None else 0.0

        watchlist_rows.append(
            {
                "symbol": sym,
                "short_symbol": sym.replace("USDT", ""),
                "is_hot": is_hot,
                "hot_tag": hot_tag,
                "vol_24h_m": float(m.get("vol_24h_m") or dyn_meta.get("vol_24h_m") or 0.0),
                "chg_24h_pct": float(m.get("chg_24h_pct") or dyn_meta.get("chg_24h_pct") or 0.0),
                "htf_trend": str(m.get("htf_trend") or "-"),
                "htf_adx": round(adx_val, 1),
                "adx_threshold": float(m.get("adx_thr") or 28.0),
                "flip_pct": round(flip_val, 2),
                "scan_state": st,
                "note": note,
                "spread_bps": round(float(m["sprd"]), 2) if "sprd" in m else None,
                "obi": round(float(m.get("obi", per_sym_obi.get(sym))), 2) if ("obi" in m or sym in per_sym_obi) else None,
                "ofi": round(float(m["ofi"]), 2) if "ofi" in m else None,
                "hawkes": round(float(m["hawkes"]), 2) if "hawkes" in m else None,
                "hawkes_exh": bool(m.get("hawkes_exh", False)),
                "cvd": round(float(m["cvd"]), 0) if "cvd" in m else None,
                "toxicity": round(float(m["tox"]), 2) if "tox" in m else None,
                "lead_lag_bps": round(float(m["ll"]), 1) if "ll" in m else None,
                "funding_8h_pct": round(float(funding_map[sym]), 4) if sym in funding_map else None,
                "stale": stale,
                "priority": _scan_priority(st, note, stale),
            }
        )

    watchlist_rows.sort(key=lambda r: (r["priority"], r["flip_pct"], -r["htf_adx"]))

    # 3. Equity & Drawdown History
    eq_timeline = list(data.get("equity_timeline") or [])
    if not eq_timeline and eq > 0:
        eq_timeline = [{"ts": now_utc.isoformat(), "equity": round(eq, 4)}]
    run_peak = 0.0
    enriched_eq: list[dict[str, Any]] = []
    for pt in eq_timeline:
        val = float(pt["equity"])
        run_peak = max(run_peak, val)
        dd_p = ((run_peak - val) / run_peak * 100.0) if run_peak > 0 else 0.0
        try:
            unix_s = int(ensure_utc(pt["ts"]).timestamp())
        except Exception:
            unix_s = int(now_utc.timestamp())
        enriched_eq.append({"time": unix_s, "ts": pt["ts"], "equity": round(val, 2), "drawdown_pct": round(dd_p, 2)})

    # 4. Closed Trades & Strategy Scorecard
    closed_rows: list[dict[str, Any]] = list(data.get("closed_pnl_rows") or [])
    closed_clean: list[dict[str, Any]] = []
    wins_usd = 0.0
    losses_usd = 0.0
    win_cnt = 0
    for r in closed_rows[:40]:
        pnl = float(r.get("closedPnl") or 0.0)
        if pnl > 0:
            win_cnt += 1
            wins_usd += pnl
        else:
            losses_usd += abs(pnl)
        raw_t = r.get("updatedTime") or r.get("createdTime")
        ts_iso = ""
        if raw_t:
            try:
                ts_iso = ensure_utc(int(raw_t)).strftime("%m-%d %H:%M")
            except Exception:
                ts_iso = str(raw_t)[:16]
        closed_clean.append(
            {
                "symbol": str(r.get("symbol") or ""),
                "side": str(r.get("side") or ""),
                "qty": float(r.get("qty") or r.get("closedSize") or 0.0),
                "entry_price": float(r.get("avgEntryPrice") or 0.0),
                "exit_price": float(r.get("avgExitPrice") or 0.0),
                "pnl_usd": round(pnl, 3),
                "time_utc": ts_iso,
            }
        )

    tot_closed = len(closed_clean)
    closed_summary = {
        "trades": tot_closed,
        "wins": win_cnt,
        "losses": max(0, tot_closed - win_cnt),
        "win_rate_pct": round((win_cnt / tot_closed * 100.0), 1) if tot_closed > 0 else 0.0,
        "net_pnl_usd": round(wins_usd - losses_usd, 2),
        "profit_factor": round(wins_usd / losses_usd, 2) if losses_usd > 1e-6 else (9.99 if wins_usd > 0 else 0.0),
        "recent": closed_clean[:20],
    }

    # 5. Recent Orders & Deduplicated Risk/System Events
    orders_clean: list[dict[str, Any]] = []
    for o in (data.get("orders") or [])[:20]:
        raw_json_str = str(o.get("raw_json") or "")
        pull_reason = ""
        if "pull_reason" in raw_json_str:
            try:
                rj = json.loads(raw_json_str)
                pull_reason = str(rj.get("pull_reason") or "")
            except Exception:
                pass
        st_o = f"SHIELD: {pull_reason.split('(')[0]}" if pull_reason else str(o.get("status") or "")
        orders_clean.append(
            {
                "time": str(o.get("timestamp") or "")[11:19],
                "symbol": str(o.get("symbol") or "").replace("USDT", ""),
                "side": str(o.get("side") or ""),
                "order_type": str(o.get("order_type") or ""),
                "qty": float(o.get("filled_qty") or o.get("quantity") or 0.0),
                "price": float(o.get("avg_fill_price") or o.get("limit_price") or 0.0),
                "status": st_o,
                "strategy_id": _short_pod_label(str(o.get("strategy_id") or "")),
            }
        )

    risk_events: list[dict[str, Any]] = []
    for ev in (data.get("recent_events") or [])[:8]:
        if isinstance(ev, dict):
            risk_events.append(
                {
                    "time": str(ev.get("ts") or "")[-5:],
                    "symbol": str(ev.get("symbol") or "").replace("USDT", ""),
                    "badge": str(ev.get("type") or "EVENT"),
                    "severity": "info" if ev.get("type") in {"TRAILING_SL", "PARTIAL_TP", "HOT_RADAR"} else "warn",
                    "detail": str(ev.get("detail") or ""),
                }
            )
    for d in deduplicate_decisions(list(data.get("decisions") or []))[:14]:
        approved = bool(d["approved"])
        cnt = int(d["count"])
        risk_events.append(
            {
                "time": str(d["newest_ts"])[11:19],
                "symbol": f"{len(d['symbols'])} SYMS" if len(d["symbols"]) > 1 else str(d["symbol"]).replace("USDT", ""),
                "badge": "PASS" if approved else (f"BLOCK x{cnt}" if cnt > 1 else "BLOCK"),
                "severity": "ok" if approved else "warn",
                "detail": str(d["reason"] or ""),
            }
        )

    # 6. Traffic-Light Macro & Shield Pills
    cx = m_intel.get("cross_exchange") if isinstance(m_intel.get("cross_exchange"), dict) else {}
    dv = m_intel.get("dvol") if isinstance(m_intel.get("dvol"), dict) else {}
    brd = m_intel.get("breadth") if isinstance(m_intel.get("breadth"), dict) else {}
    stbl = m_intel.get("stablecoins") if isinstance(m_intel.get("stablecoins"), dict) else {}
    alt_v = m_intel.get("alt_venues") if isinstance(m_intel.get("alt_venues"), dict) else {}
    ul_i = m_intel.get("token_unlocks") if isinstance(m_intel.get("token_unlocks"), dict) else {}
    sess_i = m_intel.get("session") if isinstance(m_intel.get("session"), dict) else {}

    shields = [
        {
            "name": "Macro Event Shield",
            "status": "BLACKOUT" if macro.get("blackout") else "CLEAR",
            "tone": "warn" if macro.get("blackout") else "ok",
            "detail": (
                f"Next: {(macro.get('next_event') or {}).get('name', 'None')} "
                f"({int(float(macro['minutes_to_next']) // 60)}h{int(float(macro['minutes_to_next']) % 60):02d}m)"
                if macro.get("minutes_to_next") is not None
                else "FOMC / CPI / NFP calendar active"
            ),
        },
        {
            "name": "Catalyst Veto Guard",
            "status": (
                "GLOBAL HALT"
                if cat.get("global_pause")
                else (f"VETO ({len(cat_vetoes)})" if cat_vetoes else "CLEAR")
            ),
            "tone": "danger" if cat.get("global_pause") else ("warn" if cat_vetoes else "ok"),
            "detail": f"Engine: {cat.get('model', 'deterministic_fallback')}",
        },
        {
            "name": "ETH/BTC 4h Regime",
            "status": str(cx.get("eth_btc_regime") or "NEUTRAL"),
            "tone": "ok" if cx.get("eth_btc_regime") == "ALT_SEASON" else ("warn" if cx.get("eth_btc_regime") == "BTC_DOMINANCE" else "neutral"),
            "detail": "0.5x alt-LONG sizer active in BTC_DOMINANCE",
        },
        {
            "name": "Cross-Market Breadth",
            "status": f"{brd.get('regime', 'ROTATION')} ({int(brd.get('bull', 0))}B/{int(brd.get('bear', 0))}S)" if brd else "WAITING",
            "tone": "ok" if brd.get("regime") == "RISK_ON" else ("danger" if brd.get("regime") == "RISK_OFF" else "neutral"),
            "detail": f"Coinbase Prem: {float(cx['coinbase_premium_bps']):+.2f} bps" if cx.get("coinbase_premium_bps") is not None else "US spot vs perp spread",
        },
        {
            "name": "Deribit Options DVOL",
            "status": f"{float(dv['dvol']):.1f} ({dv.get('regime', 'CALM')})" if dv.get("dvol") else "N/A",
            "tone": "danger" if dv.get("regime") == "TAIL_STRESS" else ("warn" if dv.get("regime") == "ELEVATED" else "ok"),
            "detail": f"Slope: {float(cx.get('btc_iv_term_slope') or 0):+.1f} | 25d Put Skew: {float(cx.get('btc_put_call_skew_25d') or 0):+.1f}",
        },
        {
            "name": "Hyperliquid Whale OI",
            "status": f"${float(alt_v.get('hl_watchlist_oi_m') or 0):,.1f}M" if alt_v else "N/A",
            "tone": "info",
            "detail": f"Spot-Led: {', '.join((alt_v.get('spot_backed') or [])[:5]) or 'None'}",
        },
        {
            "name": "USDT+USDC 7d Fuel",
            "status": f"${float(stbl.get('total_b') or 0):.1f}B ({float(stbl.get('delta_7d_b') or 0):+.2f}B)" if stbl.get("total_b") else "N/A",
            "tone": "ok" if stbl.get("regime") == "INFLOW_EXPANSION" else ("warn" if stbl.get("regime") == "LIQUIDITY_DRAIN" else "neutral"),
            "detail": f"Regime: {stbl.get('regime', 'NEUTRAL')} | F&G: {cx.get('fear_greed_value', '-')}",
        },
        {
            "name": "VC Cliff Unlocks",
            "status": f"VETO ({', '.join(ul_i['active_long_vetoes'])})" if ul_i.get("active_long_vetoes") else "CLEAR",
            "tone": "warn" if ul_i.get("active_long_vetoes") else "ok",
            "detail": f"Upcoming 5d: {', '.join(ul_i.get('upcoming_5d') or []) or 'None'}",
        },
        {
            "name": "Session & 8h Funding",
            "status": f"{sess_i.get('name', 'CORE')} ({float(sess_i.get('mult', 1.0)):.2f}x)" if sess_i else "ACTIVE",
            "tone": "ok",
            "detail": f"Next funding snapshot in {float(sess_i.get('mins_to_funding') or 0):.0f}m",
        },
        {
            "name": "Dynamic Hot Radar",
            "status": f"{len(dyn_active_map)}/{int(dyn_u.get('max_dynamic_pairs') or 15)} HOT",
            "tone": "info" if dyn_active_map else "neutral",
            "detail": f"Scanned {int(dyn_u.get('scanned_perps') or 0)} pure-crypto Bybit perps",
        },
        {
            "name": "Universe Rotator",
            "status": f"Lead: {', '.join((urot.get('leaders') or [])[:3]) or 'Coiling'}",
            "tone": "ok",
            "detail": f"Exhaustion Benched (ER>0.355): {', '.join((urot.get('benched') or [])[:3]) or 'None'}",
        },
    ]

    # 7. Shadow Arena & Thompson Sampling Bandit
    bandit_map = {str(b.get("arm_id")): b for b in (data.get("bandit_summary") or []) if isinstance(b, dict)}
    decay_map = data.get("alpha_decay_state") or {}
    shadow_list: list[dict[str, Any]] = []
    seen_arms: set[str] = set()
    for sr in data.get("shadow_leaderboard") or []:
        aid = str(sr.get("strategy_id") or "")
        seen_arms.add(aid)
        wt = float(sr.get("bandit_mult") or (bandit_map.get(aid) or {}).get("multiplier") or 1.0)
        shadow_list.append(
            {
                "id": aid,
                "label": _short_pod_label(aid) if aid not in {"supertrend_ensemble", "supertrend_adx_volcloc"} else aid.replace("_", " "),
                "is_shadow": True,
                "return_pct": round(float(sr.get("return_pct") or 0.0), 2),
                "max_dd_pct": round(float(sr.get("max_drawdown_pct") or 0.0), 2),
                "profit_factor": round(float(sr.get("profit_factor") or 0.0), 2),
                "open_positions": int(sr.get("open_positions") or 0),
                "trades": int(sr.get("trades") or 0),
                "bandit_mult": round(wt, 2),
                "cusum_throttled": bool((decay_map.get(aid) or {}).get("throttled", False)),
            }
        )
    for aid, b_info in bandit_map.items():
        if aid in seen_arms:
            continue
        shadow_list.append(
            {
                "id": aid,
                "label": f"{_short_pod_label(aid)} (Live Arm)",
                "is_shadow": False,
                "return_pct": round(float(b_info.get("ewma_return_bps") or 0.0) / 100.0, 2),
                "max_dd_pct": 0.0,
                "profit_factor": round(float(b_info.get("win_prob") or 0.5) * 2.0, 2),
                "open_positions": 0,
                "trades": int(b_info.get("effective_n") or 0),
                "bandit_mult": round(float(b_info.get("multiplier") or 1.0), 2),
                "cusum_throttled": bool((decay_map.get(aid) or {}).get("throttled", False)),
            }
        )

    # 8. Active Alert Banners
    alerts: list[str] = []
    if data.get("active_drift"):
        alerts.append(
            "STATE DRIFT: "
            + ", ".join(f"{d.get('symbol')} ({d.get('local_qty')} vs {d.get('broker_qty')})" for d in data["active_drift"][:3])
        )
    if cat.get("global_pause"):
        alerts.append("CATALYST HALT: Exchange-wide entry pause active")
    elif cat_vetoes:
        alerts.append(f"CATALYST VETO: {', '.join(sorted(cat_vetoes)[:5])}")
    l2_stale = int(l2.get("stale") or 0)
    l2_tot = int(l2.get("total") or len(syms))
    if l2_stale > 0:
        alerts.append(f"L2 FEED STALE: {l2_stale}/{l2_tot} symbols resyncing")
    ks_lim_pct = float(settings.risk_max_daily_drawdown_pct) * 100.0
    if daily_dd_pct >= ks_lim_pct * 0.75:
        alerts.append(f"KILL SWITCH WARNING: {daily_dd_pct:.1f}% / {ks_lim_pct:.0f}% daily drawdown utilized")

    reg_raw = str(data.get("market_regime") or "UNKNOWN")
    reg_short = (
        reg_raw.replace("TRENDING_HIGH_VOL", "TREND")
        .replace("MEAN_REVERTING_CHOP", "CHOP")
        .replace("LIQUIDITY_CASCADE", "CASCADE")
    )
    rp = data.get("regime_posterior") or {}
    lat_sig = ex.get("tick_to_signal_ms") or {}

    default_chart_sym = (
        pos_cards[0]["symbol"]
        if pos_cards
        else (watchlist_rows[0]["symbol"] if watchlist_rows else "SOLUSDT")
    )

    return {
        "generated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "default_chart_symbol": default_chart_sym,
        "alerts": alerts,
        "system": {
            "mode": "LIVE" if settings.is_live else "PAPER",
            "status": hb_status,
            "heartbeat_age_s": hb_age_s,
            "next_hour_seconds": _next_hour_seconds(now_utc),
            "strategy": _short_pod_label(str(data.get("active_strategy") or "multipod")),
            "total_pairs": len(syms),
            "core_pairs": int(data.get("core_watchlist_count") or max(0, len(syms) - hot_cnt)),
            "hot_pairs": hot_cnt,
            "cocked_pairs": cocked_cnt,
            "telegram_on": bool(mf.get("tg_enabled")) or bool(
                settings.telegram_bot_token.get_secret_value().strip() and settings.telegram_chat_id.strip()
            ),
            "ibkr_connected": bool(ib.get("connected")),
            "ibkr_equity": round(float(ib.get("equity") or 0.0), 2),
            "db_last_write": str(data.get("db_last_write") or "N/A"),
            "live_pos_error": data.get("live_pos_error"),
        },
        "kpis": {
            "equity": round(eq, 2),
            "equity_change_24h_pct": round(float(report.equity_change_pct or 0.0), 2),
            "goal_usd": goal_usd,
            "goal_progress_pct": round(min(100.0, (eq / max(goal_usd, 1e-6)) * 100.0), 1) if eq > 0 else 0.0,
            "open_upl": round(total_upl, 2),
            "total_commissions": round(float(report.total_commissions or 0.0), 4),
            "uptime_pct": round(float(report.uptime_pct or 0.0), 1),
            "open_slots": len(pos_cards),
            "max_open_slots": int(settings.risk_max_open_positions),
            "long_count": sum(1 for c in pos_cards if c["side"] == "LONG"),
            "short_count": sum(1 for c in pos_cards if c["side"] == "SHORT"),
            "max_dir_slots": settings.risk_max_same_direction_positions,
            "pending_orders": int(data.get("pending_orders_count") or 0),
            "used_leverage": round(used_lev, 2),
            "max_leverage": round(float(settings.risk_max_portfolio_leverage), 2),
            "daily_drawdown_pct": round(daily_dd_pct, 2),
            "kill_switch_limit_pct": round(ks_lim_pct, 1),
            "peak_drawdown_pct": round(peak_dd_pct, 2),
            "soft_throttle_limit_pct": round(float(settings.risk_soft_drawdown_throttle_pct) * 100.0, 1),
            "risk_mode": risk_mode,
            "risk_scale_pct": round(risk_scale * 100.0, 0),
            "regime": reg_short,
            "p_trend_pct": round(float(rp.get("p_trend") or 0.0) * 100.0, 1),
            "p_chop_pct": round(float(rp.get("p_chop") or 0.0) * 100.0, 1),
            "p_cascade_pct": round(float(rp.get("p_cascade") or 0.0) * 100.0, 1),
            "cascade_velocity": round(float(rp.get("cascade_velocity") or 0.0), 2),
            "btc_price": round(float(btc["price"]), 1) if btc else None,
            "btc_change_24h_pct": round(float(btc["change_24h_pct"]), 2) if btc else None,
            "maker_fill_pct": round(m_ratio_pct, 1),
            "amends": int(ex.get("amends") or 0),
            "pulls": int(ex.get("pulls") or 0),
            "lat_p50_ms": round(float(lat_sig.get("p50") or 0.0), 2),
            "lat_p95_ms": round(float(lat_sig.get("p95") or 0.0), 2),
            "markout_5s_bps": round(float(ex.get("markout_5s_bps") or 0.0), 2),
            "l2_live": int(l2.get("live") or 0),
            "l2_total": l2_tot,
            "l2_stale": l2_stale,
            "avg_obi": round(float(l2.get("avg_obi") or 0.0), 2),
            "avg_ofi": round(float(l2.get("avg_ofi") or 0.0), 2),
            "max_hawkes": round(float(l2.get("max_hawkes") or 0.0), 2),
            "avg_toxicity": round(float(l2.get("avg_tox") or 0.0), 2),
        },
        "positions": pos_cards,
        "watchlist": watchlist_rows,
        "equity_history": enriched_eq,
        "closed_summary": closed_summary,
        "orders": orders_clean,
        "risk_events": risk_events[:18],
        "shields": shields,
        "shadow_arena": shadow_list,
    }


async def fetch_symbol_candles(
    symbol: str,
    tf: str,
    settings: Settings,
    *,
    web_snapshot: dict[str, Any] | None = None,
    fetch_live: bool = True,
) -> dict[str, Any]:
    """Fetch read-only OHLCV candlesticks + causal Supertrend/EMA20 overlays and active position price lines."""
    sym_u = (symbol or "SOLUSDT").strip().upper()
    if not sym_u.endswith("USDT") and _SYMBOL_RE.match(f"{sym_u}USDT"):
        sym_u = f"{sym_u}USDT"
    if not _SYMBOL_RE.match(sym_u):
        raise ValueError(f"Invalid symbol: {symbol!r}")
    tf_clean = tf.strip().lower() if tf in _VALID_TFS else "1h"

    cache_key = (sym_u, tf_clean)
    now_m = time.monotonic()
    cached = _CANDLE_CACHE.get(cache_key)
    df = pd.DataFrame()
    if cached is not None and (now_m - cached[0]) < 12.0:
        base_payload = dict(cached[1])
    else:
        inst = Instrument(symbol=sym_u, exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
        if fetch_live:
            try:
                bybit = _get_dashboard_bybit_adapter(settings)
                end_dt = utc_now()
                start_dt = end_dt - _VALID_TFS[tf_clean] * 180
                bars = await bybit.fetch_historical_bars(inst, tf_clean, start_dt, end_dt)
                if bars:
                    df = bars_to_dataframe(bars)
            except Exception as exc:
                logger.debug("Live candle fetch fallback for %s (%s): %s", sym_u, tf_clean, exc)

        if df.empty:
            for p_dir in (settings.data_parquet_dir, Path("data_store/parquet_3y")):
                if Path(p_dir).exists():
                    df = ParquetBarStore(p_dir).load_dataframe(inst, tf_clean)
                    if not df.empty:
                        df = df.tail(180).reset_index(drop=True)
                        break

        candles: list[dict[str, Any]] = []
        st_series: list[dict[str, Any]] = []
        ema_series: list[dict[str, Any]] = []

        if not df.empty:
            close_arr = df["close"].to_numpy(dtype=float)
            ema20 = pd.Series(close_arr).ewm(span=20, adjust=False).mean().to_numpy(dtype=float)
            st_line, st_dir = (
                compute_supertrend(df, 10, 3.5)
                if len(df) >= 14
                else (close_arr, np.ones(len(df), dtype=int))
            )
            atr14 = compute_atr_series(df, 14) if len(df) >= 15 else np.zeros(len(df), dtype=float)
            last_atr = float(atr14[-1]) if len(atr14) > 0 else 0.0

            # Deduplicate strictly increasing UNIX timestamps for Lightweight Charts
            seen_t: set[int] = set()
            for idx, row in enumerate(df.itertuples(index=False)):
                ts_s = int(ensure_utc(row.timestamp).timestamp())
                if ts_s in seen_t:
                    continue
                seen_t.add(ts_s)
                candles.append(
                    {
                        "time": ts_s,
                        "open": float(row.open),
                        "high": float(row.high),
                        "low": float(row.low),
                        "close": float(row.close),
                        "volume": float(row.volume),
                    }
                )
                st_series.append(
                    {
                        "time": ts_s,
                        "value": float(st_line[idx]),
                        "dir": int(st_dir[idx]),
                    }
                )
                ema_series.append({"time": ts_s, "value": float(ema20[idx])})
        else:
            last_atr = 0.0

        base_payload = {
            "symbol": sym_u,
            "timeframe": tf_clean,
            "candles": candles,
            "supertrend": st_series,
            "ema20": ema_series,
            "atr14": last_atr,
        }
        if candles:
            _CANDLE_CACHE[cache_key] = (now_m, base_payload)

    pos_overlay = None
    if web_snapshot is not None:
        for pc in web_snapshot.get("positions") or []:
            if pc.get("symbol") == sym_u:
                pos_overlay = pc
                break
    base_payload["position"] = pos_overlay
    return base_payload


class WebCockpitServer:
    """Zero-dependency async HTTP/1.1 + Server-Sent Events server for the Read-Only Web Cockpit."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        db_path: Path | None = None,
        host: str = "127.0.0.1",
        port: int = 8501,
        refresh_seconds: float = 2.5,
        goal_usd: float = 250.0,
        fetch_live: bool = True,
    ) -> None:
        silence_tui_background_loggers()
        self._settings = settings or get_settings()
        self._db_path = db_path or self._settings.execution_sqlite_path
        self._host = host
        self._port = port
        self._refresh_s = max(1.0, float(refresh_seconds))
        self._goal_usd = goal_usd
        self._fetch_live = fetch_live

        self._server: asyncio.AbstractServer | None = None
        self._poll_task: asyncio.Task[None] | None = None
        self._running = False
        self._latest_snapshot: dict[str, Any] | None = None
        self._latest_bytes: bytes = b"{}"
        self._subscribers: set[asyncio.Queue[bytes]] = set()
        self._refresh_lock = asyncio.Lock()

    @property
    def port(self) -> int:
        if self._server and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self._port

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self.port}"

    async def refresh_once(self) -> dict[str, Any]:
        async with self._refresh_lock:
            raw = await fetch_dashboard_data(
                self._db_path,
                self._settings,
                hours=24,
                fetch_live=self._fetch_live,
            )
            snap = build_web_snapshot(raw, self._settings, goal_usd=self._goal_usd)
            payload = _json_bytes(snap)
            self._latest_snapshot = snap
            self._latest_bytes = payload
            for q in list(self._subscribers):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(payload)
                except asyncio.QueueFull:
                    pass
            return snap

    async def _poll_loop(self) -> None:
        while self._running:
            try:
                await self.refresh_once()
            except Exception as exc:
                logger.debug("WebCockpitServer refresh iteration error: %s", exc)
            await asyncio.sleep(self._refresh_s)

    async def start(self) -> None:
        self._running = True
        try:
            await self.refresh_once()
        except Exception as exc:
            logger.debug("Initial WebCockpitServer snapshot warning: %s", exc)
        self._server = await asyncio.start_server(self._handle_client, self._host, self._port)
        self._poll_task = asyncio.create_task(self._poll_loop(), name="web_cockpit_poller")

    async def stop(self) -> None:
        self._running = False
        if self._poll_task is not None:
            self._poll_task.cancel()
            await asyncio.gather(self._poll_task, return_exceptions=True)
            self._poll_task = None
        for q in list(self._subscribers):
            try:
                q.put_nowait(b"")
            except Exception:
                pass
        self._subscribers.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        status: str,
        content_type: str,
        body: bytes,
    ) -> None:
        headers = (
            f"HTTP/1.1 {status}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Cache-Control: no-store, max-age=0\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(headers + body)
        await writer.drain()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not req_line:
                return
            # Consume remaining HTTP headers
            while True:
                hline = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not hline or hline in (b"\r\n", b"\n"):
                    break

            parts = req_line.decode("latin-1", errors="replace").strip().split()
            if len(parts) < 2:
                return
            method, target = parts[0].upper(), parts[1]
            if method != "GET":
                await self._send_response(writer, "405 Method Not Allowed", "text/plain; charset=utf-8", b"GET only")
                return

            parsed = urlsplit(target)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                html_bytes = (STATIC_DIR / "index.html").read_bytes()
                await self._send_response(writer, "200 OK", "text/html; charset=utf-8", html_bytes)
                return

            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                candidate = (STATIC_DIR / rel).resolve()
                if not str(candidate).startswith(str(STATIC_DIR.resolve())) or not candidate.is_file():
                    await self._send_response(writer, "404 Not Found", "text/plain; charset=utf-8", b"Not Found")
                    return
                mime, _ = mimetypes.guess_type(str(candidate))
                ctype = f"{mime}; charset=utf-8" if mime in {"text/css", "application/javascript", "text/javascript"} else (mime or "application/octet-stream")
                await self._send_response(writer, "200 OK", ctype, candidate.read_bytes())
                return

            if path == "/api/health":
                await self._send_response(
                    writer,
                    "200 OK",
                    "application/json; charset=utf-8",
                    _json_bytes({"ok": True, "mode": "read_only"}),
                )
                return

            if path == "/api/snapshot":
                if self._latest_snapshot is None:
                    await self.refresh_once()
                await self._send_response(writer, "200 OK", "application/json; charset=utf-8", self._latest_bytes)
                return

            if path == "/api/candles":
                sym = (qs.get("symbol") or ["SOLUSDT"])[0]
                tf = (qs.get("tf") or ["1h"])[0]
                try:
                    c_payload = await fetch_symbol_candles(
                        sym,
                        tf,
                        self._settings,
                        web_snapshot=self._latest_snapshot,
                        fetch_live=self._fetch_live,
                    )
                    await self._send_response(writer, "200 OK", "application/json; charset=utf-8", _json_bytes(c_payload))
                except ValueError as exc:
                    await self._send_response(
                        writer,
                        "400 Bad Request",
                        "application/json; charset=utf-8",
                        _json_bytes({"error": str(exc)}),
                    )
                return

            if path == "/api/stream":
                sse_headers = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache, no-transform\r\n"
                    "Connection: keep-alive\r\n"
                    "X-Accel-Buffering: no\r\n\r\n"
                ).encode("ascii")
                writer.write(sse_headers)
                if self._latest_snapshot is not None:
                    writer.write(b"data: " + self._latest_bytes + b"\n\n")
                await writer.drain()

                q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)
                self._subscribers.add(q)
                try:
                    while self._running:
                        try:
                            chunk = await asyncio.wait_for(q.get(), timeout=15.0)
                            if not chunk:
                                break
                            writer.write(b"data: " + chunk + b"\n\n")
                        except asyncio.TimeoutError:
                            writer.write(b": keepalive\n\n")
                        await writer.drain()
                except (ConnectionError, OSError, asyncio.CancelledError):
                    pass
                finally:
                    self._subscribers.discard(q)
                return

            await self._send_response(writer, "404 Not Found", "text/plain; charset=utf-8", b"Not Found")
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
