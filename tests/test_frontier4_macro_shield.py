"""Tests for Frontier 4: Tier-1 Macro Event Shield."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from core.models import AssetClass, Instrument, Position
from risk.macro_shield import MacroEventShield, MacroShieldConfig, load_macro_events

CPI = datetime(2027, 1, 13, 13, 30, tzinfo=timezone.utc)


def _inst() -> Instrument:
    return Instrument(symbol="SOLUSDT", exchange="BYBIT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1, min_qty=0.1)


def _shield() -> MacroEventShield:
    s = MacroEventShield(MacroShieldConfig(pre_pause_minutes=30, post_pause_minutes=15))
    s.add_event("CPI", CPI)
    return s


def test_blackout_window_edges() -> None:
    s = _shield()
    assert s.is_blackout(CPI - timedelta(minutes=31))[0] is False
    blocked, reason = s.is_blackout(CPI - timedelta(minutes=30))
    assert blocked and "CPI" in reason and "T-30m" in reason
    assert s.is_blackout(CPI + timedelta(minutes=15))[0] is True
    assert s.is_blackout(CPI + timedelta(minutes=16))[0] is False


def test_disabled_shield_never_blocks() -> None:
    s = MacroEventShield(MacroShieldConfig(enabled=False))
    s.add_event("CPI", CPI)
    assert s.is_blackout(CPI)[0] is False
    assert s.should_lock_breakeven(CPI - timedelta(minutes=10)) is None


def test_breakeven_lock_only_for_green_trades_inside_window() -> None:
    s = _shield()
    assert s.should_lock_breakeven(CPI - timedelta(minutes=46)) is None
    assert s.should_lock_breakeven(CPI - timedelta(minutes=40)) is not None
    assert s.should_lock_breakeven(CPI + timedelta(minutes=1)) is None

    now = CPI - timedelta(minutes=40)
    long_pos = Position(instrument=_inst(), quantity=1.0, avg_entry_price=100.0, market_price=103.0, stop_loss=96.0, updated_at=now)
    assert s.breakeven_stop_for(long_pos, 103.0) == 100.0  # +0.75R -> lock
    assert s.breakeven_stop_for(long_pos, 101.0) is None  # +0.25R -> no lock
    short_pos = Position(instrument=_inst(), quantity=-1.0, avg_entry_price=100.0, market_price=97.0, stop_loss=104.0, updated_at=now)
    assert s.breakeven_stop_for(short_pos, 97.0) == 100.0
    already_be = Position(instrument=_inst(), quantity=1.0, avg_entry_price=100.0, market_price=105.0, stop_loss=100.5, updated_at=now)
    assert s.breakeven_stop_for(already_be, 105.0) is None


def test_yaml_schedule_loads_and_status_reports_next_event() -> None:
    cfg, events = load_macro_events(Path("config/macro_events.yaml"))
    assert cfg.pre_pause_minutes == 30 and len(events) >= 4
    assert all(e.time_utc.tzinfo is not None for e in events)
    s = MacroEventShield(cfg, events)
    st = s.status(events[0].time_utc - timedelta(hours=3))
    assert st["blackout"] is False and st["next_event"]["name"] == events[0].name
    assert abs(st["minutes_to_next"] - 180.0) < 0.01
    assert load_macro_events(Path("config/does_not_exist.yaml"))[1] == []
