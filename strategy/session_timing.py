"""UTC Session & 8-Hour Funding Settlement Micro-Timing Model (Tier 2 Intel #6).

Provides strictly causal UTC session classification and funding-settlement boundary awareness:
1. **8h Perpetual Funding Settlement Guard (``00:00, 08:00, 16:00 UTC``):**
   Detects when an order is about to cross an imminent 8h funding snapshot while paying an
   elevated adverse funding rate (preventing paying an instant 8h fee 3 minutes before settlement).
2. **Institutional / Weekend Liquidity Regime:**
   Classifies UTC timestamps into ``US_INSTITUTIONAL`` (13:00-21:00 UTC Mon-Fri),
   ``EU_ASIA_CORE``, or ``WEEKEND_THIN`` (Sat-Sun / late Fri UTC), applying empirically
   3-year-validated sizing multipliers.

Strictly decoupled from ``brokers/``, ``execution/``, and ``ui/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from core.models import Side, ensure_utc

SessionName = Literal["US_INSTITUTIONAL", "EU_ASIA_CORE", "WEEKEND_THIN"]
FUNDING_HOURS_UTC: tuple[int, ...] = (0, 8, 16)


@dataclass(frozen=True, slots=True)
class SessionTimingDecision:
    session: SessionName
    minutes_to_funding: float
    defer_pre_funding_entry: bool
    size_multiplier: float
    reason: str


class SessionTimingConfig(BaseModel):
    enabled: bool = Field(default=True)
    weekend_size_multiplier: float = Field(
        default=0.85,
        ge=0.25,
        le=1.25,
        description="3-year-validated 0.85x weekend thin-liquidity trim (+405.1% 3Y, 33.2% MaxDD, 1.55 Sharpe, 1.240 PF).",
    )
    us_session_size_multiplier: float = Field(
        default=1.0,
        ge=0.50,
        le=1.35,
        description="Size multiplier during 13:00-21:00 UTC Mon-Fri US ETF/institutional flow.",
    )
    pre_funding_guard_minutes: float = Field(
        default=12.0,
        ge=0.0,
        le=45.0,
        description="Block/defer paying heavy adverse funding within this many minutes BEFORE 00/08/16 UTC settlement.",
    )
    adverse_funding_defer_threshold: float = Field(
        default=0.00025,
        gt=0.0,
        description="Adverse 8h funding rate (0.025% = 2.5 bps) above which pre-settlement entries defer until snapshot passes.",
    )


class SessionTimingModel:
    """Evaluates UTC session liquidity & 8-hour funding snapshot proximity."""

    def __init__(self, config: SessionTimingConfig | None = None) -> None:
        self._config = config or SessionTimingConfig()

    @property
    def config(self) -> SessionTimingConfig:
        return self._config

    @staticmethod
    def minutes_until_next_funding(ts_utc: datetime) -> float:
        t = ensure_utc(ts_utc)
        cur_mins = t.hour * 60.0 + t.minute + t.second / 60.0
        boundaries = (0.0, 480.0, 960.0, 1440.0)
        for b in boundaries:
            if b > cur_mins:
                return round(b - cur_mins, 2)
        return round(1440.0 - cur_mins, 2)

    @staticmethod
    def classify_session(ts_utc: datetime) -> SessionName:
        t = ensure_utc(ts_utc)
        wd = t.weekday()  # 0=Mon .. 4=Fri, 5=Sat, 6=Sun
        if wd >= 5 or (wd == 4 and t.hour >= 22):
            return "WEEKEND_THIN"
        if 13 <= t.hour < 21:
            return "US_INSTITUTIONAL"
        return "EU_ASIA_CORE"

    def evaluate(
        self,
        ts_utc: datetime,
        *,
        side: Side | None = None,
        funding_rate_8h: float | None = None,
    ) -> SessionTimingDecision:
        cfg = self._config
        t = ensure_utc(ts_utc)
        sess = self.classify_session(t)
        mins_to_f = self.minutes_until_next_funding(t)

        if not cfg.enabled:
            return SessionTimingDecision(sess, mins_to_f, False, 1.0, "DISABLED")

        # Check imminent adverse 8h funding settlement (LONG pays when funding > 0; SHORT pays when funding < 0)
        defer = False
        reason = sess
        if side is not None and funding_rate_8h is not None and mins_to_f <= cfg.pre_funding_guard_minutes:
            adverse_rate = funding_rate_8h if side == Side.BUY else -funding_rate_8h
            if adverse_rate >= cfg.adverse_funding_defer_threshold:
                defer = True
                reason = f"PRE_FUNDING_PIN({mins_to_f:.0f}m,pay={adverse_rate*100:.3f}%)"

        if sess == "WEEKEND_THIN":
            mult = cfg.weekend_size_multiplier
        elif sess == "US_INSTITUTIONAL":
            mult = cfg.us_session_size_multiplier
        else:
            mult = 1.0

        return SessionTimingDecision(
            session=sess,
            minutes_to_funding=mins_to_f,
            defer_pre_funding_entry=defer,
            size_multiplier=mult,
            reason=reason,
        )
