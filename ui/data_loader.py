"""Read-only SQLite + live Bybit/IBKR telemetry data loader for the terminal cockpit."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiosqlite

logging.getLogger("ib_async").setLevel(logging.CRITICAL)
logging.getLogger("eventkit").setLevel(logging.CRITICAL)
logging.getLogger("brokers.ibkr_adapter").setLevel(logging.CRITICAL)


def silence_tui_background_loggers() -> None:
    """Prevent third-party SDKs (pybit, urllib3, ib_async) from attaching raw stderr StreamHandlers over Rich TUI."""
    if not logging.root.handlers:
        logging.root.addHandler(logging.NullHandler())
    for name in (
        "pybit",
        "pybit._http_manager",
        "pybit._websocket_stream",
        "urllib3",
        "ib_async",
        "eventkit",
        "brokers.ibkr_adapter",
    ):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.setLevel(logging.CRITICAL + 10)
        lg.propagate = False


from brokers.bybit_adapter import BybitAdapter, sync_bybit_clock
from brokers.ibkr_adapter import IBKRAdapter
from config.settings import Settings
from core.models import Position, bars_to_dataframe, ensure_utc, utc_now
from execution.runner import load_watchlist
from execution.telemetry import TelemetryAnalyzer
from strategy.crypto_algos import compute_pair_scanner_snapshot

_FALLBACK_SCAN_CACHE: tuple[float, dict[str, dict[str, Any]]] = (0.0, {})
_ENTRY_TS_CACHE: dict[tuple[str, str, float], datetime] = {}
_DASHBOARD_BYBIT_CACHE: tuple[tuple[bool, bool, str], BybitAdapter] | None = None


def _get_dashboard_bybit_adapter(settings: Settings) -> BybitAdapter:
    """Reuse a single read-only Bybit HTTP session across TUI refreshes (avoids handler leaks & TCP churn)."""
    global _DASHBOARD_BYBIT_CACHE
    key = (settings.is_live, settings.bybit_testnet, settings.bybit_api_key.get_secret_value()[:6])
    if _DASHBOARD_BYBIT_CACHE is None or _DASHBOARD_BYBIT_CACHE[0] != key:
        _DASHBOARD_BYBIT_CACHE = (key, BybitAdapter(settings))
    return _DASHBOARD_BYBIT_CACHE[1]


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
    equity_timeline: list[dict[str, Any]] = []
    strategy_fills: list[dict[str, Any]] = []
    entry_ts_by_sym_side: dict[tuple[str, str], datetime] = {}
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
                    "SELECT timestamp, equity FROM heartbeats WHERE equity > 0 ORDER BY id DESC LIMIT 240"
                )
            ).fetchall()
            rev_eq = list(reversed(eq_rows))
            equity_series = [float(r["equity"]) for r in rev_eq[-48:]]
            equity_timeline = [
                {"ts": str(r["timestamp"]), "equity": round(float(r["equity"]), 4)}
                for r in rev_eq
            ]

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

            # Authoritative entry timestamps per (symbol, side) across restarts & SL modifications:
            # Prefer exact exchange fill timestamps from `fills`, with `orders` as fallback.
            order_entry_rows = await (
                await conn.execute(
                    "SELECT UPPER(symbol) AS sym, UPPER(side) AS side, MAX(timestamp) AS entry_ts "
                    "FROM orders WHERE UPPER(status) IN ('FILLED', 'PARTIALLY_FILLED') "
                    "GROUP BY UPPER(symbol), UPPER(side)"
                )
            ).fetchall()
            for er in order_entry_rows:
                if er["sym"] and er["side"] and er["entry_ts"]:
                    try:
                        entry_ts_by_sym_side[(str(er["sym"]), str(er["side"]))] = ensure_utc(str(er["entry_ts"]))
                    except Exception:
                        pass

            fill_entry_rows = await (
                await conn.execute(
                    "SELECT UPPER(symbol) AS sym, UPPER(side) AS side, MAX(timestamp) AS entry_ts "
                    "FROM fills WHERE filled_qty > 0 GROUP BY UPPER(symbol), UPPER(side)"
                )
            ).fetchall()
            for fr in fill_entry_rows:
                if fr["sym"] and fr["side"] and fr["entry_ts"]:
                    try:
                        entry_ts_by_sym_side[(str(fr["sym"]), str(fr["side"]))] = ensure_utc(str(fr["entry_ts"]))
                    except Exception:
                        pass

            try:
                cur = await conn.execute(
                    "SELECT key, value_json FROM bot_state WHERE key IN "
                    "('risk_throttle', 'risk_runtime_state', 'l2_telemetry', 'exec_metrics', 'market_regime', "
                    "'regime_posterior', 'recent_events', 'meta_filter', 'active_drift', 'market_intel', "
                    "'macro_shield', 'catalyst_guard', 'beta_hedge', 'shadow_leaderboard', 'bandit_summary', "
                    "'alpha_decay_state', 'universe_rotation', 'dynamic_universe', 'active_strategy', "
                    "'strategy_owner_state', 'trailing_stop_state', 'partial_tp_state')"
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
    core_watchlist_count = len(watchlist_symbols)
    dyn_u = bot_kv.get("dynamic_universe") if isinstance(bot_kv.get("dynamic_universe"), dict) else {}
    for dyn_item in dyn_u.get("dynamic_active") or []:
        if isinstance(dyn_item, dict) and dyn_item.get("symbol"):
            ds = str(dyn_item["symbol"])
            if ds not in watchlist_symbols:
                watchlist_symbols.append(ds)
    l2_kv = bot_kv.get("l2_telemetry") if isinstance(bot_kv.get("l2_telemetry"), dict) else {}
    for ps_sym in (l2_kv.get("per_sym") or {}).keys():
        if ps_sym not in watchlist_symbols:
            watchlist_symbols.append(str(ps_sym))

    positions: list[Position] = []
    closed_pnl_rows: list[dict[str, Any]] = []
    btc_macro: dict[str, float] | None = None
    funding_by_sym: dict[str, float] = {}
    ticker_by_sym: dict[str, dict[str, float]] = {}
    working_orders: list[dict[str, Any]] = []
    server_stop_orders: list[dict[str, Any]] = []
    pending_orders_count: int = 0
    live_pos_error: str | None = None
    ibkr_status: dict[str, Any] = {"connected": False, "equity": 0.0, "positions": 0}

    if fetch_live and settings.bybit_api_key.get_secret_value():
        bybit = _get_dashboard_bybit_adapter(settings)
        try:
            http = bybit._ensure_http()
            await asyncio.to_thread(sync_bybit_clock, http)
            positions = await bybit.get_positions()

            # Hydrate true entry timestamp (survives bot/dashboard restarts instead of resetting to 00h00m)
            hydrated_positions: list[Position] = []
            for p in positions:
                side_key = "BUY" if p.quantity > 0 else "SELL"
                sym_u = p.instrument.symbol.upper()
                opened_dt = entry_ts_by_sym_side.get((sym_u, side_key))
                if opened_dt is None and hasattr(http, "get_executions"):
                    cache_key = (sym_u, side_key, round(p.avg_entry_price, 6))
                    opened_dt = _ENTRY_TS_CACHE.get(cache_key)
                    if opened_dt is None:
                        try:
                            ex_resp = await asyncio.to_thread(
                                http.get_executions, category="linear", symbol=sym_u, limit=20
                            )
                            rem_qty = abs(p.quantity)
                            earliest_match: datetime | None = None
                            for ex_item in (ex_resp.get("result") or {}).get("list") or []:
                                if str(ex_item.get("side") or "").upper() != side_key:
                                    break
                                ex_ts = ex_item.get("execTime")
                                if ex_ts:
                                    earliest_match = ensure_utc(int(ex_ts))
                                rem_qty -= float(ex_item.get("execQty") or 0.0)
                                if rem_qty <= 1e-8:
                                    break
                            if earliest_match is not None:
                                opened_dt = earliest_match
                                _ENTRY_TS_CACHE[cache_key] = opened_dt
                        except Exception:
                            pass
                if opened_dt is not None:
                    p = p.model_copy(update={"updated_at": opened_dt})
                hydrated_positions.append(p)
            positions = hydrated_positions

            # Single bulk ticker call gives BTC macro + live 24h price/chg/vol/OI/8h funding for every watchlist pair
            wl_set = set(watchlist_symbols)
            tick_resp = await asyncio.to_thread(http.get_tickers, category="linear")
            for item in tick_resp.get("result", {}).get("list", []) or []:
                sym = str(item.get("symbol", "")).upper()
                fr = float(item.get("fundingRate") or 0.0) * 100.0
                if sym in wl_set or sym == "BTCUSDT":
                    funding_by_sym[sym] = fr
                    ticker_by_sym[sym] = {
                        "price": float(item.get("lastPrice") or item.get("markPrice") or 0.0),
                        "chg_24h_pct": float(item.get("price24hPcnt") or 0.0) * 100.0,
                        "vol_24h_m": float(item.get("turnover24h") or 0.0) / 1_000_000.0,
                        "oi_m": float(item.get("openInterestValue") or 0.0) / 1_000_000.0,
                        "funding_8h_pct": fr,
                    }
                if sym == "BTCUSDT":
                    btc_macro = {
                        "price": float(item.get("lastPrice") or 0.0),
                        "change_24h_pct": float(item.get("price24hPcnt") or 0.0) * 100.0,
                        "funding_8h_pct": fr,
                    }

            if hasattr(http, "get_open_orders"):
                try:
                    oo_act = await asyncio.to_thread(
                        http.get_open_orders, category="linear", settleCoin="USDT", orderFilter="Order"
                    )
                    oo_stp = await asyncio.to_thread(
                        http.get_open_orders, category="linear", settleCoin="USDT", orderFilter="StopOrder"
                    )
                    working_orders = list(oo_act.get("result", {}).get("list", []) or [])
                    server_stop_orders = list(oo_stp.get("result", {}).get("list", []) or [])
                except TypeError:
                    oo_all = await asyncio.to_thread(http.get_open_orders, category="linear", settleCoin="USDT")
                    for row_o in oo_all.get("result", {}).get("list", []) or []:
                        if row_o.get("stopOrderType") or float(row_o.get("triggerPrice") or 0.0) > 0:
                            server_stop_orders.append(row_o)
                        else:
                            working_orders.append(row_o)
                pending_orders_count = len(working_orders)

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
                                is_v2 = any(
                                    tag in str(bot_kv.get("active_strategy") or "multipod_v2").lower()
                                    for tag in ("v2", "multipod")
                                )
                                snap = compute_pair_scanner_snapshot(
                                    bars_to_dataframe(b1),
                                    bars_to_dataframe(b4),
                                    in_position_qty=pos_qty_map.get(w_entry.instrument.symbol, 0.0),
                                    st_multiplier=3.5 if is_v2 else 2.5,
                                    adx_threshold=28.0 if is_v2 else 20.0,
                                )
                                return w_entry.instrument.symbol, snap
                            except Exception:
                                return w_entry.instrument.symbol, None

                    scanned = await asyncio.gather(*(_scan_one(we) for we in watchlist_entries))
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

    # Also hydrate offline / IBKR positions from StateDB order timestamps when available
    if positions and entry_ts_by_sym_side:
        positions = [
            p.model_copy(update={"updated_at": dt})
            if (dt := entry_ts_by_sym_side.get((p.instrument.symbol.upper(), "BUY" if p.quantity > 0 else "SELL"))) is not None
            else p
            for p in positions
        ]

    # Also load Nightly Evolution Lab manifest if present
    evo_manifest: dict[str, Any] = {}
    evo_path = Path("config/evolution_manifest.json")
    if evo_path.exists():
        try:
            evo_manifest = json.loads(evo_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    return {
        "report": report,
        "orders": orders,
        "decisions": decisions,
        "heartbeat": heartbeat,
        "equity_series": equity_series,
        "equity_timeline": equity_timeline,
        "strategy_fills": strategy_fills,
        "entry_ts_by_sym_side": entry_ts_by_sym_side,
        "positions": positions,
        "pending_orders_count": pending_orders_count,
        "working_orders": working_orders,
        "server_stop_orders": server_stop_orders,
        "closed_pnl_rows": closed_pnl_rows,
        "btc_macro": btc_macro,
        "funding_by_sym": funding_by_sym,
        "ticker_by_sym": ticker_by_sym,
        "watchlist_symbols": watchlist_symbols,
        "watchlist_count": len(watchlist_symbols),
        "core_watchlist_count": core_watchlist_count,
        "dynamic_universe": dyn_u,
        "live_pos_error": live_pos_error,
        "risk_throttle": str(bot_kv.get("risk_throttle") or "FULL|1.00|0.0000"),
        "risk_runtime_state": bot_kv.get("risk_runtime_state") if isinstance(bot_kv.get("risk_runtime_state"), dict) else {},
        "active_strategy": str(bot_kv.get("active_strategy") or ""),
        "l2_telemetry": bot_kv.get("l2_telemetry") if isinstance(bot_kv.get("l2_telemetry"), dict) else {},
        "exec_metrics": bot_kv.get("exec_metrics") if isinstance(bot_kv.get("exec_metrics"), dict) else {},
        "market_regime": str(bot_kv.get("market_regime") or ""),
        "regime_posterior": bot_kv.get("regime_posterior") if isinstance(bot_kv.get("regime_posterior"), dict) else {},
        "recent_events": bot_kv.get("recent_events") if isinstance(bot_kv.get("recent_events"), list) else [],
        "meta_filter": bot_kv.get("meta_filter") if isinstance(bot_kv.get("meta_filter"), dict) else {},
        "active_drift": bot_kv.get("active_drift") if isinstance(bot_kv.get("active_drift"), list) else [],
        "market_intel": bot_kv.get("market_intel") if isinstance(bot_kv.get("market_intel"), dict) else {},
        "macro_shield": bot_kv.get("macro_shield") if isinstance(bot_kv.get("macro_shield"), dict) else {},
        "catalyst_guard": bot_kv.get("catalyst_guard") if isinstance(bot_kv.get("catalyst_guard"), dict) else {},
        "beta_hedge": bot_kv.get("beta_hedge") if isinstance(bot_kv.get("beta_hedge"), dict) else {},
        "shadow_leaderboard": bot_kv.get("shadow_leaderboard") if isinstance(bot_kv.get("shadow_leaderboard"), list) else [],
        "bandit_summary": bot_kv.get("bandit_summary") if isinstance(bot_kv.get("bandit_summary"), list) else [],
        "alpha_decay_state": bot_kv.get("alpha_decay_state") if isinstance(bot_kv.get("alpha_decay_state"), dict) else {},
        "universe_rotation": bot_kv.get("universe_rotation") if isinstance(bot_kv.get("universe_rotation"), dict) else {},
        "strategy_owner_state": bot_kv.get("strategy_owner_state") if isinstance(bot_kv.get("strategy_owner_state"), dict) else {},
        "trailing_stop_state": bot_kv.get("trailing_stop_state") if isinstance(bot_kv.get("trailing_stop_state"), dict) else {},
        "partial_tp_state": bot_kv.get("partial_tp_state") if isinstance(bot_kv.get("partial_tp_state"), dict) else {},
        "evolution_manifest": evo_manifest,
        "ibkr_status": ibkr_status,
        "db_last_write": db_last_write,
    }



deduplicate_decisions = _deduplicate_decisions
fetch_dashboard_data = _fetch_dashboard_data
