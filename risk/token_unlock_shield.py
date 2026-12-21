"""VC Cliff Token Unlock & Supply-Dilution Shield (Tier 2 Intel #5).

Tracks scheduled high-dilution token cliff unlocks (``>= min_supply_pct`` of circulating supply)
from ``config/token_unlocks.yaml`` (supports both one-off UTC dates and recurring monthly day-of-month
cliff schedules common to VC-backed perpetuals like SUI, TIA, WLD, ONDO, ENA):
- **Directional Asymmetry:** Vetoes **LONG** entries inside ``[-pre_hours, +post_hours]`` around
  a major dilution cliff (preventing buying insider exit liquidity), while **allowing SHORT**
  trend breakdown signals to profit from the supply dump!
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from core.models import Side, ensure_utc, utc_now


@dataclass(frozen=True, slots=True)
class TokenUnlockEvent:
    symbol: str
    unlock_time_utc: datetime
    pct_circulating: float
    note: str = ""


class TokenUnlockShield:
    """Asymmetric supply-dilution guard vetoing LONG entries around major cliff unlocks."""

    def __init__(
        self,
        events: list[TokenUnlockEvent] | None = None,
        monthly_cliffs: list[dict[str, Any]] | None = None,
        *,
        enabled: bool = True,
        min_supply_pct: float = 1.5,
        pre_hours: float = 24.0,
        post_hours: float = 18.0,
    ) -> None:
        self._enabled = bool(enabled)
        self._min_pct = max(0.1, float(min_supply_pct))
        self._pre_td = timedelta(hours=max(1.0, float(pre_hours)))
        self._post_td = timedelta(hours=max(1.0, float(post_hours)))
        self._events = list(events or [])
        self._monthly = list(monthly_cliffs or [])

    @property
    def enabled(self) -> bool:
        return self._enabled

    @classmethod
    def from_yaml(cls, path: Path | str = Path("config/token_unlocks.yaml")) -> "TokenUnlockShield":
        p = Path(path)
        if not p.exists():
            return cls(enabled=True)
        try:
            doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception:
            return cls(enabled=True)

        events: list[TokenUnlockEvent] = []
        for item in doc.get("events") or []:
            if not isinstance(item, dict) or not item.get("symbol") or not item.get("timestamp_utc"):
                continue
            sym = str(item["symbol"]).strip().upper()
            if not sym.endswith("USDT"):
                sym = f"{sym}USDT"
            events.append(
                TokenUnlockEvent(
                    symbol=sym,
                    unlock_time_utc=ensure_utc(str(item["timestamp_utc"])),
                    pct_circulating=float(item.get("pct_circulating", 2.0)),
                    note=str(item.get("note", "VC Cliff Unlock")),
                )
            )

        monthly: list[dict[str, Any]] = []
        for m in doc.get("monthly_recurring") or []:
            if not isinstance(m, dict) or not m.get("symbol") or not m.get("day_of_month"):
                continue
            sym = str(m["symbol"]).strip().upper()
            if not sym.endswith("USDT"):
                sym = f"{sym}USDT"
            monthly.append(
                {
                    "symbol": sym,
                    "day": max(1, min(28, int(m["day_of_month"]))),
                    "hour": max(0, min(23, int(m.get("hour_utc", 0)))),
                    "pct_circulating": float(m.get("pct_circulating", 2.0)),
                    "note": str(m.get("note", "Monthly Vesting Cliff")),
                }
            )

        return cls(
            events=events,
            monthly_cliffs=monthly,
            enabled=bool(doc.get("enabled", True)),
            min_supply_pct=float(doc.get("min_supply_pct", 1.5)),
            pre_hours=float(doc.get("pre_hours", 24.0)),
            post_hours=float(doc.get("post_hours", 18.0)),
        )

    def _active_windows_near(self, ts: datetime) -> list[TokenUnlockEvent]:
        out = [e for e in self._events if e.pct_circulating >= self._min_pct]
        # Expand recurring monthly cliffs for previous, current, and next month around ts
        for ym_offset in (-1, 0, 1):
            yr = ts.year
            mo = ts.month + ym_offset
            if mo < 1:
                yr -= 1
                mo += 12
            elif mo > 12:
                yr += 1
                mo -= 12
            for m in self._monthly:
                if float(m["pct_circulating"]) < self._min_pct:
                    continue
                dt = datetime(yr, mo, int(m["day"]), int(m["hour"]), 0, tzinfo=timezone.utc)
                out.append(
                    TokenUnlockEvent(
                        symbol=str(m["symbol"]),
                        unlock_time_utc=dt,
                        pct_circulating=float(m["pct_circulating"]),
                        note=str(m["note"]),
                    )
                )
        return out

    def check_entry(
        self,
        symbol: str,
        side: Side,
        now: datetime | None = None,
    ) -> tuple[bool, str]:
        """Return ``(is_blocked, reason)``. Blocks ONLY ``Side.BUY`` inside cliff dilution windows."""
        if not self._enabled or side != Side.BUY:
            return False, ""
        ts = ensure_utc(now or utc_now())
        sym = symbol.strip().upper()
        for ev in self._active_windows_near(ts):
            if ev.symbol != sym:
                continue
            if (ev.unlock_time_utc - self._pre_td) <= ts <= (ev.unlock_time_utc + self._post_td):
                hrs_to = (ev.unlock_time_utc - ts).total_seconds() / 3600.0
                return (
                    True,
                    f"TOKEN_UNLOCK_VETO({sym} {ev.pct_circulating:.1f}% supply cliff {hrs_to:+.1f}h)",
                )
        return False, ""

    def status(self, now: datetime | None = None) -> dict[str, Any]:
        ts = ensure_utc(now or utc_now())
        active_syms: list[str] = []
        upcoming: list[str] = []
        for ev in self._active_windows_near(ts):
            if (ev.unlock_time_utc - self._pre_td) <= ts <= (ev.unlock_time_utc + self._post_td):
                lbl = ev.symbol.replace("USDT", "")
                if lbl not in active_syms:
                    active_syms.append(lbl)
            elif timedelta(0) < (ev.unlock_time_utc - ts) <= timedelta(days=5):
                hrs = int((ev.unlock_time_utc - ts).total_seconds() // 3600)
                upcoming.append(f"{ev.symbol.replace('USDT', '')}({hrs}h)")
        return {
            "enabled": self._enabled,
            "active_long_vetoes": sorted(active_syms),
            "upcoming_5d": sorted(set(upcoming))[:5],
        }
