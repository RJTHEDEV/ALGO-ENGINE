"""Unit and async HTTP/SSE/Operator-Queue integration tests for the Web Cockpit (``ui/web_server.py``)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from brokers.base import BarCallback, BaseBroker
from config.settings import Settings
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    OrderBookLevel,
    OrderBookSnapshot,
    OrderRequest,
    OrderResult,
    OrderStatus,
    OrderType,
    Position,
    Side,
    Signal,
)
from data.store import ParquetBarStore
from execution.runner import LiveRunner, WatchlistEntry
from execution.state_db import StateDB
from execution.telemetry import TelemetryReport
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
from ui.web_server import WebCockpitServer, build_web_snapshot, serialize_orderbook_depth


async def _raw_http_request(
    host: str,
    port: int,
    path: str,
    *,
    method: str = "GET",
    extra_headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[str, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        hdr_lines = [
            f"{method} {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Connection: close",
        ]
        if body:
            hdr_lines.append(f"Content-Length: {len(body)}")
        for hk, hv in (extra_headers or {}).items():
            hdr_lines.append(f"{hk}: {hv}")
        raw_req = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("ascii") + body
        writer.write(raw_req)
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=6.0)
    finally:
        writer.close()
        await writer.wait_closed()
    head_bytes, _, resp_body = raw.partition(b"\r\n\r\n")
    lines = head_bytes.decode("latin-1").split("\r\n")
    status_line = lines[0]
    headers: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_line, headers, resp_body


def test_build_web_snapshot_computes_sl_floor_all_pair_tickers_triggers_and_pod_scorecard() -> None:
    settings = Settings(_env_file=None)
    now = datetime.now(timezone.utc)
    zec = Instrument(symbol="ZECUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)

    # Entry = 820.0, Initial 1R = 45.0, SL trailed to 910.0 (+2.0R locked profit), Qty = 0.01 -> Locked ~$+0.89
    open_pos = Position(
        instrument=zec,
        quantity=0.01,
        avg_entry_price=820.0,
        market_price=948.0,
        unrealized_pnl=1.28,
        stop_loss=910.0,
        liq_price=None,
        updated_at=now - timedelta(hours=32),
    )
    report = TelemetryReport(
        window_hours=24,
        latest_equity=65.11,
        equity_change_pct=1.63,
        total_commissions=0.0055,
        uptime_pct=100.0,
    )
    raw_data = {
        "report": report,
        "heartbeat": {"status": "OK", "timestamp": now.isoformat(), "open_positions": 1},
        "positions": [open_pos],
        "working_orders": [],
        "server_stop_orders": [
            {"symbol": "ZECUSDT", "side": "Sell", "qty": "0.01", "triggerPrice": "910.0", "stopOrderType": "StopLoss"}
        ],
        "pending_orders_count": 0,
        "ticker_by_sym": {
            "SOLUSDT": {"price": 182.5, "chg_24h_pct": 4.2, "vol_24h_m": 410.0, "oi_m": 220.0},
            "ZECUSDT": {"price": 948.0, "chg_24h_pct": 16.5, "vol_24h_m": 92.0, "oi_m": 38.0},
            "MAGMAUSDT": {"price": 3.79, "chg_24h_pct": 295.0, "vol_24h_m": 819.5, "oi_m": 23.7},
        },
        "watchlist_symbols": ["SOLUSDT", "ZECUSDT", "MAGMAUSDT"],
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
            "per_sym": {
                "SOLUSDT": {"scan_state": "CHOP", "htf_trend": "BULL", "htf_adx": 19.0, "flip_pct": 3.4, "obi": 0.05, "tox": 0.22, "sprd": 1.2},
                "ZECUSDT": {"scan_state": "IN_LONG", "htf_trend": "BULL", "htf_adx": 41.6, "flip_pct": 0.0, "obi": 0.45, "tox": 0.35, "sprd": 0.11},
                "MAGMAUSDT": {"scan_state": "READY_LONG", "htf_trend": "BULL", "htf_adx": 44.0, "flip_pct": 0.42, "hot_tag": "SURGE", "obi": 0.51, "tox": 0.31, "sprd": 2.1},
            },
        },
        "strategy_fills": [
            {"symbol": "ZECUSDT", "strategy_id": "supertrend_adx", "order_type": "LIMIT"},
            {"symbol": "XRPUSDT", "strategy_id": "chandelier_trend_adx28", "order_type": "LIMIT"},
        ],
        "closed_pnl_rows": [
            {"symbol": "ZECUSDT", "side": "Sell", "qty": "0.01", "avgEntryPrice": "800", "avgExitPrice": "860", "closedPnl": "0.58", "updatedTime": str(int(now.timestamp() * 1000))},
            {"symbol": "XRPUSDT", "side": "Buy", "qty": "50", "avgEntryPrice": "0.76", "avgExitPrice": "0.77", "closedPnl": "-0.52", "updatedTime": str(int(now.timestamp() * 1000))},
        ],
        "shadow_leaderboard": [
            {"strategy_id": "supertrend_adx_volclock", "return_pct": -5.72, "max_dd_pct": 8.45, "win_rate_pct": 50.0, "profit_factor": 1.12, "open_positions": 1, "trades": 4, "bandit_mult": 0.95}
        ],
        "strategy_owner_state": {"ZECUSDT": "supertrend_adx"},
        "trailing_stop_state": {"ZECUSDT": 45.0},
        "partial_tp_state": {"initial_r": {"ZECUSDT": 45.0}, "scaled_stage": {"ZECUSDT": 0}},
        "regime_posterior": {"p_trend": 0.96, "p_chop": 0.04, "p_cascade": 0.0},
        "market_regime": "TRENDING_HIGH_VOL",
        "equity_timeline": [{"ts": now.isoformat(), "equity": 65.11}],
    }

    snap = build_web_snapshot(raw_data, settings, goal_usd=250.0, action_token="tok123")
    assert snap["action_token"] == "tok123"
    assert snap["kpis"]["pending_orders"] == 0
    assert snap["kpis"]["server_stops_count"] == 1
    assert snap["kpis"]["protected_positions"] == 1
    assert snap["kpis"]["portfolio_stop_pnl_usd"] > 0.85

    p0 = snap["positions"][0]
    assert p0["sl_verified"] is True
    assert p0["sl_r"] == pytest.approx(2.0)
    assert p0["stop_pnl_usd"] > 0.85

    # Core pair SOLUSDT gets live price, 24h %, and 24h Vol from ticker_by_sym
    sol_row = next(r for r in snap["watchlist"] if r["symbol"] == "SOLUSDT")
    assert sol_row["price"] == 182.5
    assert sol_row["vol_24h_m"] == 410.0
    assert sol_row["chg_24h_pct"] == 4.2

    # Per-pod & LONG/SHORT closed breakdowns + Shadow Arena max_dd_pct & VolClock ST label
    by_pod = {b["label"]: b for b in snap["closed_summary"]["by_pod"]}
    assert "Supertrend" in by_pod and "Chandelier" in by_pod
    by_side = {b["label"]: b for b in snap["closed_summary"]["by_side"]}
    assert by_side["LONG"]["net_pnl_usd"] == pytest.approx(0.58)
    assert by_side["SHORT"]["net_pnl_usd"] == pytest.approx(-0.52)
    assert len(snap["closed_summary"]["daily_pnl"]) >= 1
    assert snap["closed_summary"]["daily_pnl"][0]["trades"] == 2

    sh0 = snap["shadow_arena"][0]
    assert sh0["label"] == "VolClock ST"
    assert sh0["max_dd_pct"] == pytest.approx(8.45)


def test_serialize_orderbook_depth_computes_cumulative_walls_and_imbalance() -> None:
    snap = OrderBookSnapshot(
        symbol="ZECUSDT",
        timestamp_utc=datetime.now(timezone.utc),
        update_id=99,
        bids=(OrderBookLevel(948.0, 2.0), OrderBookLevel(947.5, 10.0)),
        asks=(OrderBookLevel(948.5, 1.0), OrderBookLevel(949.0, 3.0)),
    )
    d = serialize_orderbook_depth(snap, levels=10)
    assert d["bid_wall"]["price"] == 947.5
    assert d["ask_wall"]["price"] == 949.0
    assert d["imbalance_pct"] > 30.0
    assert d["bids"][-1]["depth_pct"] == 100.0


@pytest.mark.asyncio
async def test_web_cockpit_server_http_candles_inspector_sse_and_operator_queue(tmp_path: Path) -> None:
    parquet_dir = tmp_path / "parquet"
    store = ParquetBarStore(parquet_dir)
    sol = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    t0 = datetime(2026, 12, 26, 0, 0, tzinfo=timezone.utc)
    bars = [
        Bar(
            timestamp=t0 + timedelta(hours=i),
            open=180.0 + i * 0.25,
            high=181.2 + i * 0.25,
            low=179.4 + i * 0.25,
            close=180.6 + i * 0.25,
            volume=1500.0,
            instrument=sol,
            timeframe="1h",
        )
        for i in range(90)
    ]
    store.save_bars(sol, "1h", pd.DataFrame([b.model_dump() for b in bars]))

    db_file = tmp_path / "cockpit.db"
    settings = Settings(
        _env_file=None,
        execution_sqlite_path=db_file,
        data_parquet_dir=parquet_dir,
    )
    db = StateDB(db_file)
    await db.initialize()

    class _MiniBroker(BaseBroker):
        @property
        def name(self) -> str:
            return "bybit"

        @property
        def supported_asset_classes(self) -> frozenset[AssetClass]:
            return frozenset({AssetClass.CRYPTO_PERP})

        async def connect(self) -> None:
            return None

        async def disconnect(self) -> None:
            return None

        async def health_check(self) -> bool:
            return True

        async def fetch_historical_bars(self, instrument, timeframe, start_utc, end_utc) -> list[Bar]:
            return []

        async def subscribe_bars(self, instrument, timeframe, callback: BarCallback) -> None:
            return None

        async def subscribe_orderbook(self, instrument, callback, *, depth=50) -> None:
            return None

        async def subscribe_trades(self, instrument, callback) -> None:
            return None

        async def subscribe_private_executions(self, callback) -> None:
            return None

        async def amend_order(self, broker_order_id, instrument, *, new_price=None, new_quantity=None) -> OrderResult:
            return OrderResult(
                client_order_id=broker_order_id,
                broker_order_id=broker_order_id,
                instrument=instrument,
                side=Side.BUY,
                order_type=OrderType.LIMIT,
                quantity=1.0,
                status=OrderStatus.SUBMITTED,
            )

        async def place_order(self, order: OrderRequest) -> OrderResult:
            return OrderResult(
                client_order_id=order.client_order_id,
                broker_order_id="OID-1",
                instrument=order.instrument,
                side=order.side,
                order_type=order.order_type,
                quantity=order.quantity,
                status=OrderStatus.FILLED,
                filled_qty=order.quantity,
                avg_fill_price=185.0,
            )

        async def cancel_all_orders(self, instrument=None, *, include_stop_orders: bool = False) -> int:
            return 0

        async def get_positions(self) -> list[Position]:
            return []

        async def get_account_balance(self) -> dict[str, Any]:
            return {"equity": 65.0, "cash": 65.0, "buying_power": 195.0}

    class _NoopStrat(BaseStrategy):
        @property
        def strategy_id(self) -> str:
            return "multipod_st_chand"

        @property
        def timeframes(self) -> tuple[str, ...]:
            return ("1h",)

        def on_bars(self, instrument, bars_by_tf, current_position=None) -> Signal | None:
            return None

    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": _MiniBroker()},
        watchlist=[WatchlistEntry(broker="bybit", instrument=sol, timeframe="1h")],
        strategy=_NoopStrat(),
        risk_manager=RiskManager(RiskConfig.from_settings(settings)),
        state_db=db,
    )

    srv = WebCockpitServer(
        settings=settings,
        db_path=db_file,
        host="127.0.0.1",
        port=0,
        refresh_seconds=1.0,
        fetch_live=False,
    )
    await srv.start()
    try:
        port = srv.port
        assert port > 0

        # 1. Index HTML includes native <dialog>, popover="manual" toast region, and Modern Web Guidance semantics
        st_html, hdr_html, body_html = await _raw_http_request("127.0.0.1", port, "/")
        assert "200 OK" in st_html
        html_txt = body_html.decode("utf-8")
        assert '<dialog id="confirm-dialog"' in html_txt
        assert 'id="toast-region"' in html_txt
        assert 'command="--sort"' in html_txt

        # 2. Candles JSON includes Sizing & Conviction Inspector (ER72, Hurst H, 1R stop %, vol-parity)
        st_cnd, _, body_cnd = await _raw_http_request("127.0.0.1", port, "/api/candles?symbol=SOL&tf=1h")
        assert "200 OK" in st_cnd
        cnd_obj = json.loads(body_cnd)
        assert len(cnd_obj["candles"]) == 90
        insp = cnd_obj["inspector"]
        assert "er72" in insp and "hurst" in insp and insp["vol_parity_mult"] >= 0.5

        # 3. POST /api/action rejects missing CSRF token (403) and disallowed commands (400)
        st_no_tok, _, _ = await _raw_http_request(
            "127.0.0.1",
            port,
            "/api/action",
            method="POST",
            extra_headers={"Content-Type": "application/json"},
            body=b'{"command":"/pause"}',
        )
        assert "403" in st_no_tok

        st_bad_cmd, _, _ = await _raw_http_request(
            "127.0.0.1",
            port,
            "/api/action",
            method="POST",
            extra_headers={"Content-Type": "application/json", "X-Cockpit-Token": srv.action_token},
            body=b'{"command":"/arbitrary_shell_cmd"}',
        )
        assert "400" in st_bad_cmd

        # 4. Valid POST /api/action queues into StateDB and LiveRunner executes it within <1s!
        async def _consume_soon() -> None:
            await asyncio.sleep(0.25)
            await runner.process_pending_operator_commands_once()

        consumer_task = asyncio.create_task(_consume_soon())
        st_ok, _, body_ok = await _raw_http_request(
            "127.0.0.1",
            port,
            "/api/action",
            method="POST",
            extra_headers={"Content-Type": "application/json", "X-Cockpit-Token": srv.action_token},
            body=b'{"command":"/pause"}',
        )
        await consumer_task
        assert "200 OK" in st_ok
        res_ok = json.loads(body_ok)
        assert res_ok["ok"] is True and "PAUSED" in res_ok["message"]
        assert runner.entries_paused is True

        # 5. CSV Export endpoint returns valid header
        st_csv, _, body_csv = await _raw_http_request("127.0.0.1", port, "/api/export/trades.csv")
        assert "200 OK" in st_csv
        assert body_csv.decode("utf-8").startswith("time_utc,symbol,side,pod,qty,entry_price,exit_price,pnl_usd")
    finally:
        await srv.stop()
        await db.close()


def test_parse_farside_etf_html_and_web_snapshot_etf_shield() -> None:
    from data.etf_flows import parse_farside_etf_html

    sample_html = """
    <table class="etf">
      <tr><th></th><th></th><th>Total</th></tr>
      <tr><th></th><th>IBIT</th><th>FBTC</th><th></th></tr>
      <tr><td>28 Dec 2026</td><td>78.1</td><td>67.6</td><td>145.7</td></tr>
      <tr><td>29 Dec 2026</td><td>(14.1)</td><td>13.5</td><td>(0.6)</td></tr>
      <tr><td>30 Dec 2026</td><td>-</td><td>-</td><td>0.0</td></tr>
      <tr><td>Total</td><td>59,722</td><td>10,041</td><td>69,763</td></tr>
    </table>
    """
    parsed = parse_farside_etf_html(sample_html, "BTC")
    assert parsed["pending_today"] == "30 Dec 2026"
    assert parsed["latest_reported"]["date"] == "2026-12-29"
    assert parsed["latest_reported"]["total_m"] == pytest.approx(-0.6)
    assert parsed["latest_reported"]["top_inflow"] == {"ticker": "FBTC", "m": 13.5}
    assert parsed["latest_reported"]["top_outflow"] == {"ticker": "IBIT", "m": -14.1}
    assert parsed["net_5d_m"] == pytest.approx(145.1)
    assert parsed["regime"] == "MIXED"
