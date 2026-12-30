"""Unit and async HTTP/SSE integration tests for the Read-Only Web Cockpit (``ui/web_server.py``)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from config.settings import Settings
from core.models import AssetClass, Bar, Instrument, Position
from data.store import ParquetBarStore
from execution.telemetry import TelemetryReport
from ui.web_server import WebCockpitServer, build_web_snapshot


async def _raw_http_get(host: str, port: int, path: str, *, method: str = "GET") -> tuple[str, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        req = f"{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
        writer.write(req.encode("ascii"))
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=5.0)
    finally:
        writer.close()
        await writer.wait_closed()
    head_bytes, _, body = raw.partition(b"\r\n\r\n")
    lines = head_bytes.decode("latin-1").split("\r\n")
    status_line = lines[0]
    headers: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_line, headers, body


def test_build_web_snapshot_computes_exact_r_multiples_hot_movers_and_priority_sort() -> None:
    settings = Settings(_env_file=None)
    now = datetime.now(timezone.utc)
    vvv = Instrument(symbol="VVVUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)

    # Entry = 30.0, Initial 1R = 2.0 (from persisted trailing_stop_state), SL trailed to 31.0 (BE locked), Mark = 35.0 (+2.5R)
    open_pos = Position(
        instrument=vvv,
        quantity=0.20,
        avg_entry_price=30.0,
        market_price=35.0,
        unrealized_pnl=1.00,
        stop_loss=31.0,
        liq_price=None,
        updated_at=now - timedelta(hours=14, minutes=30),
    )
    report = TelemetryReport(
        window_hours=24,
        latest_equity=68.50,
        equity_change_pct=6.20,
        total_commissions=0.0412,
        uptime_pct=100.0,
    )
    raw_data = {
        "report": report,
        "heartbeat": {"status": "OK", "timestamp": now.isoformat(), "open_positions": 1},
        "positions": [open_pos],
        "watchlist_symbols": ["SOLUSDT", "VVVUSDT", "MAGMAUSDT"],
        "core_watchlist_count": 2,
        "dynamic_universe": {
            "enabled": True,
            "max_dynamic_pairs": 15,
            "scanned_perps": 456,
            "dynamic_active": [{"symbol": "MAGMAUSDT", "tag": "SURGE", "vol_24h_m": 819.5, "chg_24h_pct": 295.0}],
        },
        "l2_telemetry": {
            "live": 3,
            "total": 3,
            "stale": 0,
            "avg_obi": 0.18,
            "avg_ofi": 0.11,
            "max_hawkes": 0.9,
            "avg_tox": 0.28,
            "per_sym": {
                "SOLUSDT": {"scan_state": "CHOP", "htf_trend": "BULL", "htf_adx": 19.0, "flip_pct": 3.4, "obi": 0.05, "tox": 0.22, "sprd": 1.2},
                "VVVUSDT": {"scan_state": "IN_LONG", "htf_trend": "BULL", "htf_adx": 38.0, "flip_pct": 0.0, "obi": 0.34, "tox": 0.25, "sprd": 2.4},
                "MAGMAUSDT": {"scan_state": "READY_LONG", "htf_trend": "BULL", "htf_adx": 44.0, "flip_pct": 0.42, "hot_tag": "SURGE", "chg_24h_pct": 295.0, "obi": 0.51, "tox": 0.31, "sprd": 2.1},
            },
        },
        "strategy_owner_state": {"VVVUSDT": "chandelier_trend_adx28"},
        "trailing_stop_state": {"VVVUSDT": 2.0},
        "partial_tp_state": {"initial_r": {"VVVUSDT": 2.0}, "scaled_stage": {"VVVUSDT": 1}},
        "regime_posterior": {"p_trend": 0.92, "p_chop": 0.06, "p_cascade": 0.02, "cascade_velocity": 0.01},
        "market_regime": "TRENDING_HIGH_VOL",
        "equity_timeline": [{"ts": now.isoformat(), "equity": 68.50}],
    }

    snap = build_web_snapshot(raw_data, settings, goal_usd=250.0)
    assert snap["system"]["hot_pairs"] == 1
    assert snap["kpis"]["equity"] == 68.50
    assert snap["kpis"]["regime"] == "TREND"

    assert len(snap["positions"]) == 1
    p0 = snap["positions"][0]
    assert p0["symbol"] == "VVVUSDT"
    assert p0["be_locked"] is True
    assert p0["tp1_done"] is True and p0["tp2_done"] is False
    assert p0["current_r"] == pytest.approx(2.5)
    assert p0["tp1_price"] == pytest.approx(30.0 + 4.0 * 2.0)
    assert p0["tp2_price"] == pytest.approx(30.0 + 7.0 * 2.0)
    assert p0["owner_pod"] == "Chandelier"

    # Watchlist sorted by priority: IN_LONG (VVV) -> READY_LONG (MAGMA hot) -> CHOP (SOL)
    wl_syms = [r["symbol"] for r in snap["watchlist"]]
    assert wl_syms == ["VVVUSDT", "MAGMAUSDT", "SOLUSDT"]
    assert snap["watchlist"][1]["is_hot"] is True


@pytest.mark.asyncio
async def test_web_cockpit_server_http_candles_sse_and_read_only_security(tmp_path: Path) -> None:
    parquet_dir = tmp_path / "parquet"
    store = ParquetBarStore(parquet_dir)
    sol = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    t0 = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    bars = [
        Bar(
            timestamp=t0 + timedelta(hours=i),
            open=180.0 + i * 0.5,
            high=181.2 + i * 0.5,
            low=179.4 + i * 0.5,
            close=180.6 + i * 0.5,
            volume=1500.0,
            instrument=sol,
            timeframe="1h",
        )
        for i in range(30)
    ]
    store.save_bars(sol, "1h", pd.DataFrame([b.model_dump() for b in bars]))

    settings = Settings(
        _env_file=None,
        execution_sqlite_path=tmp_path / "cockpit.db",
        data_parquet_dir=parquet_dir,
    )
    srv = WebCockpitServer(
        settings=settings,
        db_path=tmp_path / "cockpit.db",
        host="127.0.0.1",
        port=0,
        refresh_seconds=1.0,
        fetch_live=False,
    )
    await srv.start()
    try:
        port = srv.port
        assert port > 0

        # 1. Index HTML & Modern Web Guidance semantics
        st_html, hdr_html, body_html = await _raw_http_get("127.0.0.1", port, "/")
        assert "200 OK" in st_html
        assert "text/html" in hdr_html["content-type"]
        html_txt = body_html.decode("utf-8")
        assert 'name="color-scheme"' in html_txt
        assert 'role="tablist"' in html_txt
        assert 'command="--sort"' in html_txt

        # 2. Static assets + path traversal block
        st_js, _, _ = await _raw_http_get("127.0.0.1", port, "/static/app.js")
        assert "200 OK" in st_js
        st_trav, _, _ = await _raw_http_get("127.0.0.1", port, "/static/../../main.py")
        assert "404" in st_trav

        # 3. Strictly read-only HTTP (POST rejected with 405)
        st_post, _, _ = await _raw_http_get("127.0.0.1", port, "/api/snapshot", method="POST")
        assert "405" in st_post

        # 4. Snapshot JSON + Candles JSON (offline Parquet fallback with Supertrend & EMA20 overlays)
        st_snap, _, body_snap = await _raw_http_get("127.0.0.1", port, "/api/snapshot")
        assert "200 OK" in st_snap
        snap_obj = json.loads(body_snap)
        assert "kpis" in snap_obj and "watchlist" in snap_obj and "shields" in snap_obj

        st_cnd, _, body_cnd = await _raw_http_get("127.0.0.1", port, "/api/candles?symbol=SOL&tf=1h")
        assert "200 OK" in st_cnd
        cnd_obj = json.loads(body_cnd)
        assert cnd_obj["symbol"] == "SOLUSDT"
        assert len(cnd_obj["candles"]) == 30
        assert len(cnd_obj["supertrend"]) == 30 and len(cnd_obj["ema20"]) == 30

        # 5. Real-time Server-Sent Events (/api/stream) pushes initial data frame immediately
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(f"GET /api/stream HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode("ascii"))
            await writer.drain()
            sse_chunk = await asyncio.wait_for(reader.readuntil(b"\n\n"), timeout=4.0)
            # First \n\n ends HTTP headers; second \n\n is the initial SSE data frame
            if b"data: " not in sse_chunk:
                sse_chunk += await asyncio.wait_for(reader.readuntil(b"\n\n"), timeout=4.0)
            assert b"text/event-stream" in sse_chunk
            assert b"data: {" in sse_chunk
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await srv.stop()
