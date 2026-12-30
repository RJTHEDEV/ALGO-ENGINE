"""Strictly Read-Only Async Web Cockpit Server (HTTP + SSE + Candlesticks + L2 Depth + Safe Queue).

Exposes ``data_store/trades.db`` (WAL) and read-only broker market snapshots over
``http://127.0.0.1:8501`` with zero broker order-mutating methods—100% compliant with
Non-Negotiable Invariant #5 (UI decoupled from broker execution; optional desktop operator
intents queue into ``StateDB.operator_commands`` for ``LiveRunner`` + ``RiskManager`` execution).
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import math
import mimetypes
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd

from config.settings import Settings, get_settings
from core.models import AssetClass, Instrument, OrderBookSnapshot, Position, bars_to_dataframe, ensure_utc, utc_now
from data.etf_flows import EtfFlowClient
from data.store import ParquetBarStore
from execution.state_db import StateDB
from strategy.crypto_algos import compute_adx_series, compute_atr_series, compute_supertrend
from strategy.universe_rotator import jit_efficiency_ratio_series, jit_multiscale_hurst_series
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
_ALLOWED_OPERATOR_CMD_RE = re.compile(
    r"^(?:/(?:lockbe|close50|close)\s+[A-Z0-9]{2,24}|/(?:pause|resume)|/flatten\s+CONFIRM)$"
)
_VALID_TFS = {
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}
_CANDLE_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_DEPTH_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_ETF_FLOW_CLIENT = EtfFlowClient(ttl_seconds=900.0)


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
    if "volcloc" in s:
        return "VolClock ST"
    if "ensemble" in s:
        return "ST Ensemble"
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


def serialize_orderbook_depth(snap: OrderBookSnapshot, *, levels: int = 20) -> dict[str, Any]:
    """Build cumulative USD liquidity ladder & bid/ask wall diagnostics from an ``OrderBookSnapshot``."""
    bids_raw = list(snap.bids[:levels])
    asks_raw = list(snap.asks[:levels])
    mid = snap.mid_price if snap.mid_price > 0 else 1.0

    bid_rows: list[dict[str, float]] = []
    cum_bid_usd = 0.0
    max_bid_lvl_usd = 0.0
    bid_wall_px = 0.0
    for lvl in bids_raw:
        usd = float(lvl.price * lvl.size)
        cum_bid_usd += usd
        if usd > max_bid_lvl_usd:
            max_bid_lvl_usd = usd
            bid_wall_px = float(lvl.price)
        bid_rows.append(
            {
                "price": float(lvl.price),
                "size": float(lvl.size),
                "usd": round(usd, 2),
                "cum_usd": round(cum_bid_usd, 2),
            }
        )

    ask_rows: list[dict[str, float]] = []
    cum_ask_usd = 0.0
    max_ask_lvl_usd = 0.0
    ask_wall_px = 0.0
    for lvl in asks_raw:
        usd = float(lvl.price * lvl.size)
        cum_ask_usd += usd
        if usd > max_ask_lvl_usd:
            max_ask_lvl_usd = usd
            ask_wall_px = float(lvl.price)
        ask_rows.append(
            {
                "price": float(lvl.price),
                "size": float(lvl.size),
                "usd": round(usd, 2),
                "cum_usd": round(cum_ask_usd, 2),
            }
        )

    max_cum = max(cum_bid_usd, cum_ask_usd, 1.0)
    for r in bid_rows:
        r["depth_pct"] = round(r["cum_usd"] / max_cum * 100.0, 1)
    for r in ask_rows:
        r["depth_pct"] = round(r["cum_usd"] / max_cum * 100.0, 1)

    tot_usd = cum_bid_usd + cum_ask_usd
    imb_pct = ((cum_bid_usd - cum_ask_usd) / tot_usd * 100.0) if tot_usd > 0 else 0.0

    return {
        "symbol": snap.symbol,
        "mid_price": mid,
        "spread_bps": round(snap.spread_bps, 2),
        "bid_total_usd": round(cum_bid_usd, 2),
        "ask_total_usd": round(cum_ask_usd, 2),
        "imbalance_pct": round(imb_pct, 1),
        "bid_wall": {"price": bid_wall_px, "usd": round(max_bid_lvl_usd, 2)} if bid_wall_px > 0 else None,
        "ask_wall": {"price": ask_wall_px, "usd": round(max_ask_lvl_usd, 2)} if ask_wall_px > 0 else None,
        "bids": bid_rows[:14],
        "asks": ask_rows[:14],
    }


def build_web_snapshot(
    data: dict[str, Any],
    settings: Settings,
    *,
    goal_usd: float = 250.0,
    action_token: str = "",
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
    ticker_map: dict[str, dict[str, float]] = data.get("ticker_by_sym") or {}
    raw_working_orders: list[dict[str, Any]] = list(data.get("working_orders") or [])
    raw_stop_orders: list[dict[str, Any]] = list(data.get("server_stop_orders") or [])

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

    # Index exchange-verified server-side stop orders by symbol
    verified_stops_by_sym: dict[str, dict[str, Any]] = {}
    exchange_stops_clean: list[dict[str, Any]] = []
    for so in raw_stop_orders:
        s_sym = str(so.get("symbol") or "").upper()
        trig = float(so.get("triggerPrice") or 0.0)
        if s_sym and trig > 0:
            item_s = {
                "symbol": s_sym,
                "short_symbol": s_sym.replace("USDT", ""),
                "side": str(so.get("side") or ""),
                "qty": float(so.get("qty") or 0.0),
                "trigger_price": trig,
                "stop_type": str(so.get("stopOrderType") or "StopLoss"),
            }
            verified_stops_by_sym[s_sym] = item_s
            exchange_stops_clean.append(item_s)

    working_quotes_clean: list[dict[str, Any]] = []
    for wo in raw_working_orders:
        w_sym = str(wo.get("symbol") or "").upper()
        working_quotes_clean.append(
            {
                "symbol": w_sym,
                "short_symbol": w_sym.replace("USDT", ""),
                "side": str(wo.get("side") or ""),
                "order_type": str(wo.get("orderType") or "Limit"),
                "tif": str(wo.get("timeInForce") or ""),
                "qty": float(wo.get("qty") or 0.0),
                "price": float(wo.get("price") or 0.0),
                "reduce_only": bool(wo.get("reduceOnly", False)),
            }
        )

    # 1. Serialize Open Positions with exact R-Multiple, SL Lock Pin & Guaranteed/At-Risk Dollar Floor
    pos_cards: list[dict[str, Any]] = []
    open_pos_side_by_sym: dict[str, str] = {}
    ptp_r_map = (ptp_state.get("initial_r") or {}) if isinstance(ptp_state, dict) else {}
    ptp_stages = (ptp_state.get("scaled_stage") or {}) if isinstance(ptp_state, dict) else {}

    portfolio_stop_pnl_usd = 0.0
    protected_positions_count = 0

    for p in sorted(positions_raw, key=lambda x: x.unrealized_pnl, reverse=True):
        sym = p.instrument.symbol
        side = "LONG" if p.quantity > 0 else "SHORT"
        open_pos_side_by_sym[sym] = side
        qty_abs = abs(float(p.quantity))
        mult = float(p.instrument.contract_multiplier or 1.0)
        entry_px = float(p.avg_entry_price)
        mark_px = float(p.market_price or entry_px)
        v_stop = verified_stops_by_sym.get(sym)
        sl_px = (
            float(p.stop_loss)
            if (p.stop_loss and p.stop_loss > 0)
            else (float(v_stop["trigger_price"]) if v_stop else None)
        )
        sl_verified = bool(v_stop is not None or (sl_px is not None and sl_px > 0))
        if sl_px is not None and sl_px > 0:
            protected_positions_count += 1

        be_locked = bool(
            sl_px is not None
            and ((p.quantity > 0 and sl_px >= entry_px) or (p.quantity < 0 and sl_px <= entry_px))
        )

        init_r = float(ts_state.get(sym) or ptp_r_map.get(sym) or 0.0)
        if init_r <= 0.0 and sl_px is not None and not be_locked:
            init_r = abs(entry_px - sl_px)
        if init_r <= 0.0:
            init_r = max(entry_px * 0.035, 1e-8)

        sign = 1.0 if p.quantity > 0 else -1.0
        cur_r = sign * (mark_px - entry_px) / max(init_r, 1e-12)
        sl_r = (sign * (sl_px - entry_px) / max(init_r, 1e-12)) if sl_px is not None else -1.0

        # Exact net dollar outcome if server-side SL triggers right now (including ~6.5 bps taker stop fee)
        if sl_px is not None:
            est_stop_fee = sl_px * qty_abs * mult * 0.00065
            stop_pnl_usd = round(sign * (sl_px - entry_px) * qty_abs * mult - est_stop_fee, 2)
            portfolio_stop_pnl_usd += stop_pnl_usd
        else:
            stop_pnl_usd = None

        stop_1r_pct = (init_r / max(entry_px, 1e-12)) * 100.0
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
                "quantity": qty_abs,
                "entry_price": entry_px,
                "mark_price": mark_px,
                "stop_loss": sl_px,
                "sl_verified": sl_verified,
                "stop_pnl_usd": stop_pnl_usd,
                "stop_1r_pct": round(stop_1r_pct, 2),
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

    # 2. Serialize Full Watchlist & Dynamic Hot-Mover Matrix (with All-Pair Live Price, 24h %, 24h Vol)
    cat_vetoes = set((cat.get("vetoed_symbols") or []) if isinstance(cat, dict) else [])
    syms = list(data.get("watchlist_symbols") or sorted(per_sym.keys() or per_sym_obi.keys()))
    watchlist_rows: list[dict[str, Any]] = []
    cocked_cnt = 0
    hot_cnt = 0

    for sym in syms:
        m = dict(per_sym.get(sym) or {})
        dyn_meta = dyn_active_map.get(sym) or {}
        tkr_meta = ticker_map.get(sym) or {}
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

        live_px = float(tkr_meta.get("price") or 0.0) or None
        vol_m = float(tkr_meta.get("vol_24h_m") or m.get("vol_24h_m") or dyn_meta.get("vol_24h_m") or 0.0)
        chg_p = (
            float(tkr_meta["chg_24h_pct"])
            if "chg_24h_pct" in tkr_meta
            else float(m.get("chg_24h_pct") or dyn_meta.get("chg_24h_pct") or 0.0)
        )

        watchlist_rows.append(
            {
                "symbol": sym,
                "short_symbol": sym.replace("USDT", ""),
                "is_hot": is_hot,
                "hot_tag": hot_tag,
                "price": live_px,
                "vol_24h_m": round(vol_m, 2),
                "chg_24h_pct": round(chg_p, 2),
                "oi_m": round(float(tkr_meta.get("oi_m") or dyn_meta.get("oi_m") or 0.0), 2),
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

    # 4. Closed Trades + Per-Pod & Long/Short Breakdown
    # Map symbol -> most recent owning strategy_id from SQLite fills/orders
    sym_last_pod: dict[str, str] = {}
    for fl in reversed(list(data.get("strategy_fills") or [])):
        s_fl = str(fl.get("symbol") or "").upper()
        sid_fl = str(fl.get("strategy_id") or "")
        if s_fl and sid_fl:
            sym_last_pod[s_fl] = _short_pod_label(sid_fl)
    for od in reversed(list(data.get("orders") or [])):
        s_od = str(od.get("symbol") or "").upper()
        sid_od = str(od.get("strategy_id") or "")
        if s_od and sid_od and s_od not in sym_last_pod:
            sym_last_pod[s_od] = _short_pod_label(sid_od)

    closed_rows: list[dict[str, Any]] = list(data.get("closed_pnl_rows") or [])
    closed_clean: list[dict[str, Any]] = []
    wins_usd = 0.0
    losses_usd = 0.0
    win_cnt = 0
    pod_buckets: dict[str, dict[str, float]] = {}
    side_buckets: dict[str, dict[str, float]] = {}
    daily_buckets: dict[str, dict[str, float]] = {}

    for r in closed_rows[:50]:
        pnl = float(r.get("closedPnl") or 0.0)
        sym_c = str(r.get("symbol") or "").upper()
        # Note: in Bybit get_closed_pnl, `side` is the CLOSING order side ("Sell" closes a LONG, "Buy" closes a SHORT)
        close_side = str(r.get("side") or "").upper()
        pos_dir = "LONG" if close_side == "SELL" else ("SHORT" if close_side == "BUY" else close_side)
        pod_lbl = sym_last_pod.get(sym_c, "MultiPod v2")

        if pnl > 0:
            win_cnt += 1
            wins_usd += pnl
        else:
            losses_usd += abs(pnl)

        for bucket_map, b_key in ((pod_buckets, pod_lbl), (side_buckets, pos_dir or "ALL")):
            st_b = bucket_map.setdefault(b_key, {"trades": 0.0, "wins": 0.0, "gw": 0.0, "gl": 0.0})
            st_b["trades"] += 1.0
            if pnl > 0:
                st_b["wins"] += 1.0
                st_b["gw"] += pnl
            else:
                st_b["gl"] += abs(pnl)

        raw_t = r.get("updatedTime") or r.get("createdTime")
        ts_iso = ""
        day_key = ""
        if raw_t:
            try:
                dt_c = ensure_utc(int(raw_t))
                ts_iso = dt_c.strftime("%m-%d %H:%M")
                day_key = dt_c.strftime("%Y-%m-%d")
            except Exception:
                ts_iso = str(raw_t)[:16]
                day_key = str(raw_t)[:10]
        if day_key:
            d_b = daily_buckets.setdefault(day_key, {"pnl": 0.0, "trades": 0.0, "wins": 0.0})
            d_b["pnl"] += pnl
            d_b["trades"] += 1.0
            if pnl > 0:
                d_b["wins"] += 1.0
        closed_clean.append(
            {
                "symbol": sym_c,
                "side": pos_dir,
                "pod": pod_lbl,
                "qty": float(r.get("qty") or r.get("closedSize") or 0.0),
                "entry_price": float(r.get("avgEntryPrice") or 0.0),
                "exit_price": float(r.get("avgExitPrice") or 0.0),
                "pnl_usd": round(pnl, 3),
                "time_utc": ts_iso,
            }
        )

    def _finalize_buckets(b_map: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
        out = []
        for name, v in sorted(b_map.items(), key=lambda kv: kv[1]["gw"] - kv[1]["gl"], reverse=True):
            tr = int(v["trades"])
            wr = (v["wins"] / tr * 100.0) if tr > 0 else 0.0
            pf = (v["gw"] / v["gl"]) if v["gl"] > 1e-6 else (9.99 if v["gw"] > 0 else 0.0)
            out.append(
                {
                    "label": name,
                    "trades": tr,
                    "win_rate_pct": round(wr, 1),
                    "profit_factor": round(pf, 2),
                    "net_pnl_usd": round(v["gw"] - v["gl"], 2),
                }
            )
        return out

    daily_pnl_series = [
        {
            "date": d_k,
            "label": d_k[5:],
            "pnl_usd": round(d_v["pnl"], 2),
            "trades": int(d_v["trades"]),
            "wins": int(d_v["wins"]),
        }
        for d_k, d_v in sorted(daily_buckets.items())[-21:]
    ]

    tot_closed = len(closed_clean)
    closed_summary = {
        "trades": tot_closed,
        "wins": win_cnt,
        "losses": max(0, tot_closed - win_cnt),
        "win_rate_pct": round((win_cnt / tot_closed * 100.0), 1) if tot_closed > 0 else 0.0,
        "net_pnl_usd": round(wins_usd - losses_usd, 2),
        "profit_factor": round(wins_usd / losses_usd, 2) if losses_usd > 1e-6 else (9.99 if wins_usd > 0 else 0.0),
        "by_pod": _finalize_buckets(pod_buckets),
        "by_side": _finalize_buckets(side_buckets),
        "daily_pnl": daily_pnl_series,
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
                "id": int(o.get("id") or 0),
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
    for ev in (data.get("recent_events") or [])[:10]:
        if isinstance(ev, dict):
            ev_t = str(ev.get("type") or "EVENT")
            risk_events.append(
                {
                    "time": str(ev.get("ts") or "")[-5:],
                    "symbol": str(ev.get("symbol") or "").replace("USDT", ""),
                    "badge": ev_t,
                    "severity": "info" if ev_t in {"TRAILING_SL", "PARTIAL_TP", "HOT_RADAR", "OPERATOR"} else "warn",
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
        *(
            [
                {
                    "name": "US Spot BTC/ETH ETFs",
                    "status": (
                        f"BTC {float(((data['etf_flows'].get('btc') or {}).get('latest_reported') or {}).get('total_m') or 0):+.1f}M"
                        f" | ETH {float(((data['etf_flows'].get('eth') or {}).get('latest_reported') or {}).get('total_m') or 0):+.1f}M"
                    ),
                    "tone": (
                        "ok"
                        if data["etf_flows"].get("regime") == "INFLOW"
                        else ("warn" if data["etf_flows"].get("regime") == "OUTFLOW" else "neutral")
                    ),
                    "detail": (
                        f"5D Combined: {float(data['etf_flows'].get('combined_5d_m') or 0):+.1f}M"
                        f" • Source: {data['etf_flows'].get('source', 'Farside')}"
                    ),
                }
            ]
            if isinstance(data.get("etf_flows"), dict)
            else []
        ),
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

    # 7. Shadow Arena & Thompson Sampling Bandit (synced with _ShadowAccount.summary `max_dd_pct` & `win_rate_pct`)
    bandit_map = {str(b.get("arm_id")): b for b in (data.get("bandit_summary") or []) if isinstance(b, dict)}
    decay_map = data.get("alpha_decay_state") or {}
    shadow_list: list[dict[str, Any]] = []
    seen_arms: set[str] = set()
    for sr in data.get("shadow_leaderboard") or []:
        aid = str(sr.get("strategy_id") or "")
        seen_arms.add(aid)
        wt = float(sr.get("bandit_mult") or (bandit_map.get(aid) or {}).get("multiplier") or 1.0)
        dd_val = sr.get("max_dd_pct") if sr.get("max_dd_pct") is not None else sr.get("max_drawdown_pct", 0.0)
        shadow_list.append(
            {
                "id": aid,
                "label": _short_pod_label(aid),
                "is_shadow": True,
                "return_pct": round(float(sr.get("return_pct") or 0.0), 2),
                "max_dd_pct": round(float(dd_val or 0.0), 2),
                "win_rate_pct": round(float(sr.get("win_rate_pct") or 0.0), 1),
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
                "win_rate_pct": round(float(b_info.get("win_prob") or 0.5) * 100.0, 1),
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
    unprotected_cnt = max(0, len(pos_cards) - protected_positions_count)
    if unprotected_cnt > 0:
        alerts.append(f"STOP-LOSS WARNING: {unprotected_cnt} open position(s) missing a server-side Stop-Loss!")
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

    long_notional = sum(float(c["notional_usd"]) for c in pos_cards if c["side"] == "LONG")
    short_notional = sum(float(c["notional_usd"]) for c in pos_cards if c["side"] == "SHORT")
    net_notional = long_notional - short_notional
    est_funding_8h_usd = 0.0
    for c in pos_cards:
        fr_pct = c.get("funding_8h_pct")
        if fr_pct is not None:
            # LONG pays positive funding (+fr); SHORT receives positive funding (+fr)
            carry_sign = -1.0 if c["side"] == "LONG" else 1.0
            est_funding_8h_usd += carry_sign * float(c["notional_usd"]) * (float(fr_pct) / 100.0)

    evo_raw = data.get("evolution_manifest") or {}
    evo_info: dict[str, Any] | None = None
    if isinstance(evo_raw, dict) and isinstance(evo_raw.get("incumbent"), dict):
        inc = evo_raw["incumbent"]
        evo_info = {
            "status": "PROMOTE SHADOW" if evo_raw.get("shadow_promotion_recommended") else "CHAMPION HELD",
            "promote": bool(evo_raw.get("shadow_promotion_recommended")),
            "full_return_pct": round(float(inc.get("full_return_pct") or 0.0), 1),
            "oos_return_pct": round(float(inc.get("oos_return_pct") or 0.0), 1),
            "full_sharpe": round(float(inc.get("full_sharpe") or 0.0), 2),
            "deflated_sharpe": round(float(inc.get("deflated_sharpe") or 0.0), 3),
            "updated_at": str(evo_raw.get("updated_at_utc") or evo_raw.get("timestamp") or "")[:19],
        }

    hot_movers_list = [
        {
            "symbol": str(it.get("symbol") or ""),
            "short_symbol": str(it.get("symbol") or "").replace("USDT", ""),
            "tag": str(it.get("tag") or "HOT"),
            "chg_24h_pct": round(float(it.get("chg_24h_pct") or 0.0), 1),
            "vol_24h_m": round(float(it.get("vol_24h_m") or 0.0), 1),
        }
        for it in (dyn_u.get("dynamic_active") or [])
        if isinstance(it, dict) and it.get("symbol")
    ]

    return {
        "generated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "action_token": action_token,
        "default_chart_symbol": default_chart_sym,
        "alerts": alerts,
        "system": {
            "mode": "LIVE" if settings.is_live else "PAPER",
            "status": hb_status,
            "heartbeat_age_s": hb_age_s,
            "entries_paused": bool(mf.get("entries_paused", False)),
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
            "portfolio_stop_pnl_usd": round(portfolio_stop_pnl_usd, 2) if pos_cards else 0.0,
            "protected_positions": protected_positions_count,
            "total_commissions": round(float(report.total_commissions or 0.0), 4),
            "uptime_pct": round(float(report.uptime_pct or 0.0), 1),
            "open_slots": len(pos_cards),
            "max_open_slots": int(settings.risk_max_open_positions),
            "long_count": sum(1 for c in pos_cards if c["side"] == "LONG"),
            "short_count": sum(1 for c in pos_cards if c["side"] == "SHORT"),
            "max_dir_slots": settings.risk_max_same_direction_positions,
            "pending_orders": int(data.get("pending_orders_count") or 0),
            "server_stops_count": len(exchange_stops_clean),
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
        "exposure": {
            "long_notional_usd": round(long_notional, 2),
            "short_notional_usd": round(short_notional, 2),
            "net_notional_usd": round(net_notional, 2),
            "long_lev": round(long_notional / eq, 2) if eq > 0 else 0.0,
            "short_lev": round(short_notional / eq, 2) if eq > 0 else 0.0,
            "net_lev": round(net_notional / eq, 2) if eq > 0 else 0.0,
            "est_funding_8h_usd": round(est_funding_8h_usd, 4),
        },
        "working_orders": working_quotes_clean,
        "server_stops": exchange_stops_clean,
        "watchlist": watchlist_rows,
        "hot_movers": hot_movers_list,
        "equity_history": enriched_eq,
        "closed_summary": closed_summary,
        "orders": orders_clean,
        "risk_events": risk_events[:18],
        "shields": shields,
        "etf_flows": data.get("etf_flows"),
        "evolution": evo_info,
        "shadow_arena": shadow_list,
    }


def _compute_sizing_inspector(
    df: pd.DataFrame,
    settings: Settings,
    *,
    equity: float,
    pos_overlay: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute causal ER72 exhaustion, Hurst H, 4h ADX, realized vol, and sizing diagnostics."""
    if df.empty or len(df) < 16:
        return {}
    close_arr = df["close"].to_numpy(dtype=np.float64)
    last_px = float(close_arr[-1])
    atr14 = float(compute_atr_series(df, 14)[-1])
    atr_pct = (atr14 / max(last_px, 1e-12)) * 100.0
    er72 = float(jit_efficiency_ratio_series(close_arr, 72)[-1]) if len(close_arr) > 72 else 0.20
    hurst = float(jit_multiscale_hurst_series(close_arr, min(240, max(48, len(close_arr) - 2)))[-1]) if len(close_arr) >= 50 else 0.50
    adx_local = float(compute_adx_series(df, 14)[-1])

    rets = pd.Series(close_arr).pct_change().dropna().tail(72)
    ann_vol = float(rets.std(ddof=1) * math.sqrt(8760.0)) if len(rets) >= 12 else 0.55
    vol_mult = min(1.50, max(0.50, float(settings.risk_target_annual_vol) / max(ann_vol, 0.15)))

    stop_1r_pct = (
        float(pos_overlay["stop_1r_pct"])
        if pos_overlay and pos_overlay.get("stop_1r_pct")
        else max(0.35, 2.8 * atr_pct)
    )
    eff_eq = equity if equity > 0 else 65.0
    risk_budget = eff_eq * float(settings.risk_max_risk_per_trade_pct) * vol_mult
    raw_notional = risk_budget / max(stop_1r_pct / 100.0, 0.002)
    slot_cap = eff_eq * float(settings.risk_max_position_equity_pct)
    est_notional = min(raw_notional, slot_cap)

    tier = (
        "EXHAUSTED (>0.355)"
        if er72 > 0.355
        else ("LEADER" if hurst >= 0.56 else ("COILED" if er72 <= 0.22 else "ACTIVE"))
    )
    return {
        "last_price": last_px,
        "atr14": atr14,
        "atr_pct": round(atr_pct, 2),
        "stop_1r_pct": round(stop_1r_pct, 2),
        "er72": round(er72, 3),
        "er72_limit": 0.355,
        "hurst": round(hurst, 3),
        "local_adx": round(adx_local, 1),
        "ann_vol_pct": round(ann_vol * 100.0, 1),
        "vol_parity_mult": round(vol_mult, 2),
        "risk_budget_usd": round(risk_budget, 2),
        "est_notional_usd": round(est_notional, 2),
        "est_equity_share_pct": round((est_notional / max(eff_eq, 1e-6)) * 100.0, 1),
        "tier": tier,
    }


async def fetch_symbol_depth(
    symbol: str,
    settings: Settings,
    *,
    fetch_live: bool = True,
) -> dict[str, Any] | None:
    """Fetch read-only 50-level L2 order book snapshot (cached 3s) and serialize top bid/ask liquidity walls."""
    if not fetch_live:
        return None
    sym_u = symbol.strip().upper()
    now_m = time.monotonic()
    cached = _DEPTH_CACHE.get(sym_u)
    if cached is not None and (now_m - cached[0]) < 3.0:
        return cached[1]
    try:
        bybit = _get_dashboard_bybit_adapter(settings)
        inst = Instrument(symbol=sym_u, exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
        snap = await bybit.fetch_orderbook_snapshot(inst, depth=50)
        out = serialize_orderbook_depth(snap, levels=20)
        _DEPTH_CACHE[sym_u] = (now_m, out)
        return out
    except Exception as exc:
        logger.debug("Read-only L2 depth snapshot skipped for %s: %s", sym_u, exc)
        return None


async def fetch_symbol_candles(
    symbol: str,
    tf: str,
    settings: Settings,
    *,
    web_snapshot: dict[str, Any] | None = None,
    fetch_live: bool = True,
) -> dict[str, Any]:
    """Fetch read-only OHLCV candlesticks + Supertrend/EMA20 + L2 Depth Wall + Sizing Inspector."""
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
        df = base_payload.pop("_df", pd.DataFrame())
    else:
        inst = Instrument(symbol=sym_u, exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
        if fetch_live:
            try:
                bybit = _get_dashboard_bybit_adapter(settings)
                end_dt = utc_now()
                start_dt = end_dt - _VALID_TFS[tf_clean] * 250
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
                        df = df.tail(250).reset_index(drop=True)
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
                st_series.append({"time": ts_s, "value": float(st_line[idx]), "dir": int(st_dir[idx])})
                ema_series.append({"time": ts_s, "value": float(ema20[idx])})
        else:
            last_atr = 0.0

        base_payload = {
            "symbol": sym_u,
            "timeframe": tf_clean,
            "candles": candles[-180:],
            "supertrend": st_series[-180:],
            "ema20": ema_series[-180:],
            "atr14": last_atr,
        }
        if candles:
            _CANDLE_CACHE[cache_key] = (now_m, {**base_payload, "_df": df})

    pos_overlay = None
    eq_now = 65.0
    if web_snapshot is not None:
        eq_now = float((web_snapshot.get("kpis") or {}).get("equity") or 65.0)
        for pc in web_snapshot.get("positions") or []:
            if pc.get("symbol") == sym_u:
                pos_overlay = pc
                break

    base_payload["position"] = pos_overlay
    base_payload["inspector"] = _compute_sizing_inspector(df, settings, equity=eq_now, pos_overlay=pos_overlay)
    base_payload["depth"] = await fetch_symbol_depth(sym_u, settings, fetch_live=fetch_live)
    return base_payload


class WebCockpitServer:
    """Zero-dependency async HTTP/1.1 + SSE server for the Read-Only Web Cockpit + Safe StateDB Action Queue."""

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
        self._action_token = secrets.token_urlsafe(24)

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
    def action_token(self) -> str:
        return self._action_token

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
            if self._fetch_live and "etf_flows" not in raw:
                raw["etf_flows"] = await _ETF_FLOW_CLIENT.get_flows()
            snap = build_web_snapshot(
                raw,
                self._settings,
                goal_usd=self._goal_usd,
                action_token=self._action_token,
            )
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

    async def _handle_action_post(
        self,
        headers: dict[str, str],
        body_bytes: bytes,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Validate CSRF token + command allowlist and queue an operator intent in ``StateDB``."""
        supplied_tok = headers.get("x-cockpit-token", "")
        if not supplied_tok or not secrets.compare_digest(supplied_tok, self._action_token):
            await self._send_response(
                writer,
                "403 Forbidden",
                "application/json; charset=utf-8",
                _json_bytes({"ok": False, "error": "Invalid or missing X-Cockpit-Token"}),
            )
            return

        origin = headers.get("origin", "")
        if origin and not (
            origin.startswith("http://127.0.0.1:")
            or origin.startswith("http://localhost:")
        ):
            await self._send_response(
                writer,
                "403 Forbidden",
                "application/json; charset=utf-8",
                _json_bytes({"ok": False, "error": "Cross-origin requests forbidden"}),
            )
            return

        try:
            payload = json.loads(body_bytes.decode("utf-8"))
        except Exception:
            await self._send_response(
                writer,
                "400 Bad Request",
                "application/json; charset=utf-8",
                _json_bytes({"ok": False, "error": "Invalid JSON body"}),
            )
            return

        cmd = " ".join(str(payload.get("command") or "").strip().split())
        # Normalize symbol argument uppercase while keeping command verb lowercase
        parts = cmd.split()
        if parts:
            cmd = parts[0].lower() + (f" {parts[1].upper()}" if len(parts) > 1 else "")

        if not _ALLOWED_OPERATOR_CMD_RE.match(cmd):
            await self._send_response(
                writer,
                "400 Bad Request",
                "application/json; charset=utf-8",
                _json_bytes({"ok": False, "error": f"Disallowed operator command: {cmd!r}"}),
            )
            return

        db = StateDB(self._db_path)
        cmd_id = await db.enqueue_operator_command(cmd, source="web_cockpit")

        # Wait up to 2.2s for running LiveRunner to claim & complete the command
        final_row: dict[str, Any] | None = None
        for _ in range(11):
            await asyncio.sleep(0.2)
            row = await db.get_operator_command(cmd_id)
            if row is not None and row.get("status") in {"DONE", "ERROR", "EXPIRED"}:
                final_row = row
                break

        if final_row is not None:
            await self.refresh_once()
            await self._send_response(
                writer,
                "200 OK",
                "application/json; charset=utf-8",
                _json_bytes(
                    {
                        "ok": final_row["status"] == "DONE",
                        "id": cmd_id,
                        "status": final_row["status"],
                        "message": final_row.get("result_text") or cmd,
                    }
                ),
            )
            return

        await self._send_response(
            writer,
            "202 Accepted",
            "application/json; charset=utf-8",
            _json_bytes(
                {
                    "ok": True,
                    "id": cmd_id,
                    "status": "QUEUED",
                    "message": f"Queued {cmd} (waiting for running LiveRunner to pick up; restart run_overnight.ps1 if running older version).",
                }
            ),
        )

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not req_line:
                return
            headers: dict[str, str] = {}
            while True:
                hline = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not hline or hline in (b"\r\n", b"\n"):
                    break
                decoded_h = hline.decode("latin-1", errors="replace").strip()
                if ":" in decoded_h:
                    hk, hv = decoded_h.split(":", 1)
                    headers[hk.strip().lower()] = hv.strip()

            parts = req_line.decode("latin-1", errors="replace").strip().split()
            if len(parts) < 2:
                return
            method, target = parts[0].upper(), parts[1]
            parsed = urlsplit(target)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if method == "POST" and path == "/api/action":
                clen = min(8192, max(0, int(headers.get("content-length", "0") or 0)))
                body_b = await asyncio.wait_for(reader.readexactly(clen), timeout=5.0) if clen > 0 else b""
                await self._handle_action_post(headers, body_b, writer)
                return

            if method != "GET":
                await self._send_response(writer, "405 Method Not Allowed", "text/plain; charset=utf-8", b"Method Not Allowed")
                return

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
                    _json_bytes({"ok": True, "mode": "read_only_with_statedb_intent_queue"}),
                )
                return

            if path == "/api/snapshot":
                if self._latest_snapshot is None:
                    await self.refresh_once()
                await self._send_response(writer, "200 OK", "application/json; charset=utf-8", self._latest_bytes)
                return

            if path == "/api/export/trades.csv":
                if self._latest_snapshot is None:
                    await self.refresh_once()
                recent_trades = ((self._latest_snapshot or {}).get("closed_summary") or {}).get("recent") or []
                buf = io.StringIO()
                w_csv = csv.writer(buf)
                w_csv.writerow(["time_utc", "symbol", "side", "pod", "qty", "entry_price", "exit_price", "pnl_usd"])
                for tr in recent_trades:
                    w_csv.writerow(
                        [
                            tr.get("time_utc", ""),
                            tr.get("symbol", ""),
                            tr.get("side", ""),
                            tr.get("pod", ""),
                            tr.get("qty", 0.0),
                            tr.get("entry_price", 0.0),
                            tr.get("exit_price", 0.0),
                            tr.get("pnl_usd", 0.0),
                        ]
                    )
                await self._send_response(
                    writer,
                    "200 OK",
                    "text/csv; charset=utf-8",
                    buf.getvalue().encode("utf-8"),
                )
                return

            if path == "/api/depth":
                sym = (qs.get("symbol") or ["SOLUSDT"])[0]
                depth_obj = await fetch_symbol_depth(sym, self._settings, fetch_live=self._fetch_live)
                await self._send_response(
                    writer,
                    "200 OK",
                    "application/json; charset=utf-8",
                    _json_bytes(depth_obj or {"symbol": sym.upper(), "bids": [], "asks": []}),
                )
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
