"""Frontier 4 — Tier-1 Macro Event Shield.

Pauses NEW entries during scheduled Tier-1 US macro release windows (FOMC, CPI, NFP):
    [event_time - pre_pause_minutes, event_time + post_pause_minutes]

Never blocks FLAT/EXIT signals, reduce-only orders, or server-side stop-losses.
Optionally signals a breakeven SL lock on profitable open trades shortly before the print.

Event schedule is loaded from ``config/macro_events.yaml`` (UTC ISO timestamps).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from core.models import Position, ensure_utc, utc_now


class MacroShieldConfig(BaseModel):
    enabled: bool = Field(default=True)
    pre_pause_minutes: int = Field(default=30, ge=0, le=720)
    post_pause_minutes: int = Field(default=15, ge=0, le=720)
    breakeven_lock_enabled: bool = Field(default=True)
    breakeven_lock_minutes_before: int = Field(
        default=45, ge=0, le=720, description="Window before the print where green trades get a breakeven SL lock."
    )
    min_lock_r_multiple: float = Field(
        default=0.5, ge=0.0, le=10.0, description="Minimum unrealized R-multiple before breakeven lock applies."
    )
    tiers: tuple[int, ...] = (1,)


@dataclass(frozen=True, slots=True)
class MacroEvent:
    name: str
    time_utc: datetime
    tier: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "time_utc": self.time_utc.isoformat(), "tier": self.tier}


def load_macro_events(path: Path | str = Path("config/macro_events.yaml")) -> tuple[MacroShieldConfig, list[MacroEvent]]:
    """Load shield config overrides + event list from YAML; returns defaults if missing/invalid."""
    p = Path(path)
    if not p.exists():
        return MacroShieldConfig(), []
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return MacroShieldConfig(), []
    cfg_raw = doc.get("shield") if isinstance(doc.get("shield"), dict) else {}
    cfg = MacroShieldConfig(**cfg_raw)
    events: list[MacroEvent] = []
    for row in doc.get("events") or []:
        try:
            ts = row["time_utc"]
            dt = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            events.append(MacroEvent(name=str(row["name"]), time_utc=ensure_utc(dt), tier=int(row.get("tier", 1))))
        except Exception:
            continue
    events.sort(key=lambda e: e.time_utc)
    return cfg, events


class MacroEventShield:
    """Evaluates macro blackout windows and pre-release breakeven locks."""

    def __init__(self, config: MacroShieldConfig | None = None, events: list[MacroEvent] | None = None) -> None:
        self._config = config or MacroShieldConfig()
        self._events: list[MacroEvent] = sorted(events or [], key=lambda e: e.time_utc)

    @classmethod
    def from_yaml(cls, path: Path | str = Path("config/macro_events.yaml")) -> "MacroEventShield":
        cfg, events = load_macro_events(path)
        return cls(cfg, events)

    @property
    def config(self) -> MacroShieldConfig:
        return self._config

    @property
    def events(self) -> list[MacroEvent]:
        return list(self._events)

    def add_event(self, name: str, time_utc: datetime, tier: int = 1) -> None:
        self._events.append(MacroEvent(name=name, time_utc=ensure_utc(time_utc), tier=tier))
        self._events.sort(key=lambda e: e.time_utc)

    def _relevant(self) -> list[MacroEvent]:
        return [e for e in self._events if e.tier in self._config.tiers]

    def active_event(self, now: datetime | None = None) -> MacroEvent | None:
        if not self._config.enabled:
            return None
        ts = ensure_utc(now) if now is not None else utc_now()
        pre = timedelta(minutes=self._config.pre_pause_minutes)
        post = timedelta(minutes=self._config.post_pause_minutes)
        for ev in self._relevant():
            if ev.time_utc - pre <= ts <= ev.time_utc + post:
                return ev
        return None

    def is_blackout(self, now: datetime | None = None) -> tuple[bool, str]:
        """Return ``(blocked, reason)`` for NEW entries at ``now``."""
        ev = self.active_event(now)
        if ev is None:
            return False, ""
        ts = ensure_utc(now) if now is not None else utc_now()
        mins = (ev.time_utc - ts).total_seconds() / 60.0
        when = f"T-{mins:.0f}m" if mins >= 0 else f"T+{-mins:.0f}m"
        return True, f"MACRO_BLACKOUT: {ev.name} {when}"

    def next_event(self, now: datetime | None = None) -> MacroEvent | None:
        ts = ensure_utc(now) if now is not None else utc_now()
        post = timedelta(minutes=self._config.post_pause_minutes)
        for ev in self._relevant():
            if ev.time_utc + post >= ts:
                return ev
        return None

    def should_lock_breakeven(self, now: datetime | None = None) -> MacroEvent | None:
        """Return upcoming event if we are inside the pre-release breakeven-lock window."""
        if not (self._config.enabled and self._config.breakeven_lock_enabled):
            return None
        ts = ensure_utc(now) if now is not None else utc_now()
        lead = timedelta(minutes=self._config.breakeven_lock_minutes_before)
        for ev in self._relevant():
            if ev.time_utc - lead <= ts < ev.time_utc:
                return ev
        return None

    def breakeven_stop_for(self, pos: Position, mark_price: float) -> float | None:
        """Return a tightened breakeven SL price if ``pos`` is green by >= ``min_lock_r_multiple`` R, else None."""
        if pos.is_flat or mark_price <= 0 or pos.avg_entry_price <= 0:
            return None
        entry = pos.avg_entry_price
        sl = pos.stop_loss
        if sl is None:
            return None
        risk = abs(entry - sl)
        if risk <= 0:
            return None
        if pos.quantity > 0:
            if sl >= entry:
                return None  # already at/above breakeven
            if (mark_price - entry) / risk < self._config.min_lock_r_multiple:
                return None
            return pos.instrument.round_price(entry)
        if sl <= entry:
            return None
        if (entry - mark_price) / risk < self._config.min_lock_r_multiple:
            return None
        return pos.instrument.round_price(entry)

    def status(self, now: datetime | None = None) -> dict[str, Any]:
        blocked, reason = self.is_blackout(now)
        nxt = self.next_event(now)
        ts = ensure_utc(now) if now is not None else utc_now()
        return {
            "enabled": self._config.enabled,
            "blackout": blocked,
            "reason": reason,
            "next_event": nxt.to_dict() if nxt else None,
            "minutes_to_next": round((nxt.time_utc - ts).total_seconds() / 60.0, 1) if nxt else None,
        }
