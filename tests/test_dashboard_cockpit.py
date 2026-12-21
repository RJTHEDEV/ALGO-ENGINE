"""Smoke & unit tests for the full-viewport institutional Rich dashboard cockpit."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

from rich.console import Console
from rich.layout import Layout

from config.settings import Settings
from core.models import AssetClass, Instrument, OrderRequest, OrderResult, OrderStatus, OrderType, Position, Side
from execution.state_db import StateDB
from risk.manager import RiskDecision
from scripts.dashboard import _deduplicate_decisions, _fetch_dashboard_data, _render_dashboard


def test_deduplicate_consecutive_identical_rejections() -> None:
    decisions = [
        {"timestamp": "2026-12-16T16:00:00+00:00", "symbol": "MANAUSDT", "approved": 0, "reason": "MAX_OPEN_POSITIONS: 4 >= 3"},
        {"timestamp": "2026-12-16T16:00:00+00:00", "symbol": "SANDUSDT", "approved": 0, "reason": "MAX_OPEN_POSITIONS: 4 >= 3"},
        {"timestamp": "2026-12-16T15:00:00+00:00", "symbol": "SEIUSDT", "approved": 0, "reason": "MAX_OPEN_POSITIONS: 4 >= 3"},
        {"timestamp": "2026-12-16T15:00:00+00:00", "symbol": "LINKUSDT", "approved": 0, "reason": "MAX_OPEN_POSITIONS: 4 >= 3"},
        {"timestamp": "2026-12-16T10:00:00+00:00", "symbol": "TIAUSDT", "approved": 1, "reason": "APPROVED"},
    ]
    deduped = _deduplicate_decisions(decisions)
    assert len(deduped) == 2
    assert deduped[0]["count"] == 4
    assert len(deduped[0]["symbols"]) == 4
    assert deduped[1]["approved"] == 1 and deduped[1]["count"] == 1


def test_dashboard_cockpit_renders_full_layout_drift_banner_and_empty_db(tmp_path: Path) -> None:
    db_path = tmp_path / "cockpit.db"
    settings = Settings(_env_file=None, execution_sqlite_path=db_path)

    # 1. Fresh empty DB renders cleanly without raising
    empty_data = asyncio.run(_fetch_dashboard_data(db_path, settings, fetch_live=False))
    empty_renderable = _render_dashboard(empty_data, settings, console_width=140, console_height=42, view_mode="1")
    assert isinstance(empty_renderable, Layout)

    # 2. Populated StateDB with drift banner, deduplicated rejections, L2 matrix & open position
    async def _seed() -> None:
        db = StateDB(db_path)
        await db.initialize()
        inst = Instrument(symbol="TIAUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.0001, qty_step=0.1)
        ts = datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc)
        order = OrderRequest(instrument=inst, side=Side.SELL, order_type=OrderType.LIMIT, quantity=76.8, limit_price=0.2288, timestamp=ts)
        res = OrderResult(client_order_id=order.client_order_id, broker_order_id="B1", instrument=inst, side=Side.SELL, order_type=OrderType.LIMIT, quantity=76.8, status=OrderStatus.FILLED, filled_qty=76.8, avg_fill_price=0.2288, commission=0.0035, timestamp=ts)
        await db.log_order_update(broker="bybit", order=order, result=res, risk_reason="APPROVED")
        await db.log_fill(broker="bybit", result=res)
        for sym in ("MANAUSDT", "SANDUSDT", "SEIUSDT", "LINKUSDT"):
            rej_inst = Instrument(symbol=sym, exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
            rej_ord = OrderRequest(instrument=rej_inst, side=Side.SELL, quantity=10.0, timestamp=ts)
            await db.log_risk_decision(
                order=rej_ord,
                decision=RiskDecision(approved=False, reason="MAX_OPEN_POSITIONS: 4 >= 3"),
                equity=20.0,
                timestamp=ts,
            )
        await db.log_heartbeat(component="LiveRunner", broker="bybit", status="OK", equity=19.65, open_positions=1)
        await db.save_state("active_drift", [{"symbol": "TIAUSDT", "local_qty": 0.0, "broker_qty": -76.8}])
        await db.save_state(
            "l2_telemetry",
            {
                "live": 13,
                "total": 13,
                "stale": 0,
                "avg_obi": 0.05,
                "avg_ofi": 0.14,
                "max_hawkes": 0.82,
                "avg_tox": 0.42,
                "max_ll_bps": 4.2,
                "per_sym_obi": {"TIAUSDT": -0.25},
                "per_sym": {
                    "TIAUSDT": {
                        "sprd": 1.9,
                        "obi": -0.25,
                        "ofi": -0.31,
                        "hawkes": 0.82,
                        "hawkes_exh": False,
                        "cvd": -120.0,
                        "tox": 0.71,
                        "ll": -3.5,
                        "stale": False,
                        "note": "SHORT",
                    }
                },
            },
        )
        await db.save_state(
            "exec_metrics",
            {
                "tick_to_signal_ms": {"p50": 1.4, "p95": 3.2, "p99": 5.0},
                "signal_to_ack_ms": {"p50": 45.0, "p95": 90.0, "p99": 120.0},
                "maker_fill_ratio": 0.85,
                "amends": 4,
                "pulls": 2,
                "markout_1s_bps": 1.2,
                "markout_5s_bps": 2.4,
                "markout_30s_bps": 3.8,
            },
        )
        await db.save_state("market_regime", "TRENDING_HIGH_VOL")
        await db.save_state(
            "regime_posterior",
            {"p_chop": 0.12, "p_trend": 0.81, "p_cascade": 0.07, "cascade_velocity": 0.02, "entropy": 0.49},
        )
        await db.save_state("active_strategy", "multipod_st_chand_meta")
        await db.save_state(
            "shadow_leaderboard",
            [
                {"strategy_id": "chandelier_trend", "return_pct": 1.4, "trades": 3, "bandit_mult": 1.16},
                {"strategy_id": "liq_exhaustion_sniper", "return_pct": 0.0, "trades": 0, "bandit_mult": 0.92},
            ],
        )
        await db.save_state(
            "catalyst_guard",
            {"enabled": True, "gemini_active": True, "model": "gemini-3.5-flash-lite", "global_pause": False, "vetoed_symbols": ["EGLDUSDT"]},
        )
        await db.save_state(
            "macro_shield",
            {"enabled": True, "blackout": False, "next_event": {"name": "CPI"}, "minutes_to_next": 95.0},
        )
        await db.save_state(
            "market_intel",
            {
                "alt_venues": {"tracked_coins": 33, "hl_watchlist_oi_m": 830.7, "spot_backed": ["MNT", "BNB"], "perp_froth": ["NOT"]},
                "stablecoins": {"total_b": 239.3, "delta_7d_b": -2.71, "delta_30d_b": -4.62, "regime": "LIQUIDITY_DRAIN"},
                "token_unlocks": {"enabled": True, "active_long_vetoes": [], "upcoming_5d": ["WLD(71h)"]},
                "session": {"name": "US_INSTITUTIONAL", "mins_to_funding": 140.0, "mult": 1.0},
            },
        )

    asyncio.run(_seed())
    data = asyncio.run(_fetch_dashboard_data(db_path, settings, fetch_live=False))
    data["positions"] = [
        Position(
            instrument=Instrument(symbol="TIAUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP),
            quantity=-76.8,
            avg_entry_price=0.2288,
            market_price=0.2220,
            unrealized_pnl=0.52,
            stop_loss=0.2280,  # Profit-locked past entry -> BE✓
            liq_price=0.4760,
        ),
        Position(
            instrument=Instrument(symbol="POWERUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP),
            quantity=44.0,
            avg_entry_price=0.1263,
            market_price=0.1290,
            unrealized_pnl=0.12,
            stop_loss=0.1210,
            liq_price=None,  # <1.0x Cross-Margin -> renders SAFE
            updated_at=datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc),
        ),
    ]
    data["pending_orders_count"] = 2

    buf = StringIO()
    console = Console(file=buf, width=150, height=44, force_terminal=False)
    for mode in ("1", "2", "3", "4"):
        renderable = _render_dashboard(data, settings, console_width=150, console_height=44, view_mode=mode)
        console.print(renderable)

    output = buf.getvalue()
    assert "STATE_DRIFT ACTIVE" in output
    assert "CATALYST VETO ACTIVE: EGLDUSDT" in output
    assert "TREND(81%)" in output
    assert "OFI:+0.14" in output
    assert "Hwk:0.82" in output
    assert "$250 Goal:" in output
    assert "1.16x" in output
    assert "Student-t HMM" in output
    assert "Hyperliquid & Spot" in output
    assert "USDT+USDC Fuel" in output
    assert "VC Cliff Unlocks" in output
    assert "Thompson Sampling Bandit" in output
    assert "Pend:2" in output
    assert "×4" in output
    assert "Maker:85%" in output
    assert "Amends:4" in output
    assert "Pulls:2" in output
    assert "BE✓" in output
    assert "SAFE" in output
    assert "00h00m" not in output
    assert "Watchlist Microstructure Matrix" in output
    assert "Strategy Scorecard" in output
    assert "MultiPod+Meta" in output
    assert "Shadow Arena:" in output
    assert "Next Macro:" in output
