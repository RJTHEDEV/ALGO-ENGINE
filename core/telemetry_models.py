"""Typed Pydantic contracts for SQLite ``bot_state`` telemetry shared across Runner, Dashboard, and Telegram.

Replaces fragile loose dictionaries and pipe-delimited strings while remaining 100%
wire-compatible with existing ``bot_state`` JSON schemas.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RiskThrottleState(BaseModel):
    """Typed representation of live risk throttle / pause state."""

    mode: str = "FULL"  # FULL | THROTTLED | PAUSED
    scale: float = Field(default=1.0, ge=0.0, le=2.0)
    peak_drawdown: float = Field(default=0.0, ge=0.0)

    def to_wire_string(self) -> str:
        """Backward-compatible ``MODE|SCALE|DD`` wire format stored under ``bot_state['risk_throttle']``."""
        return f"{self.mode}|{self.scale:.2f}|{self.peak_drawdown:.4f}"

    @classmethod
    def from_wire(cls, raw: str | dict[str, Any] | None) -> "RiskThrottleState":
        if isinstance(raw, dict):
            return cls(
                mode=str(raw.get("mode", "FULL")),
                scale=float(raw.get("scale", 1.0)),
                peak_drawdown=float(raw.get("peak_drawdown", 0.0)),
            )
        parts = str(raw or "FULL|1.00|0.0000").split("|")
        mode = parts[0] if parts else "FULL"
        scale = float(parts[1]) if len(parts) > 1 else 1.0
        dd = float(parts[2]) if len(parts) > 2 else 0.0
        return cls(mode=mode, scale=scale, peak_drawdown=dd)


class L2SymbolTelemetry(BaseModel):
    """Per-symbol L2 order-book + behind-the-scenes strategy readiness snapshot."""

    sprd: float | None = None
    obi: float | None = None
    cvd: float | None = None
    tox: float | None = None
    ll: float | None = None
    stale: bool = False
    note: str = ""
    htf_trend: str | None = None
    htf_adx: float | None = None
    flip_pct: float | None = None
    scan_state: str | None = None

    def to_compact_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class L2FleetTelemetry(BaseModel):
    """Aggregated L2 feed health & per-symbol microstructure matrix."""

    live: int = 0
    total: int = 0
    stale: int = 0
    avg_obi: float = 0.0
    avg_tox: float = 0.0
    max_ll_bps: float = 0.0
    per_sym_obi: dict[str, float] = Field(default_factory=dict)
    per_sym: dict[str, dict[str, Any]] = Field(default_factory=dict)


class LatencyPercentiles(BaseModel):
    p50: float = 0.0
    p95: float = 0.0
    p99: float = 0.0


class ExecutionTelemetry(BaseModel):
    """Typed execution latency, maker fill ratio, amends, pulls & post-fill markout snapshot."""

    tick_to_signal_ms: LatencyPercentiles = Field(default_factory=LatencyPercentiles)
    signal_to_ack_ms: LatencyPercentiles = Field(default_factory=LatencyPercentiles)
    maker_fill_ratio: float = 0.0
    maker_fills: int = 0
    taker_fills: int = 0
    amends: int = 0
    pulls: int = 0
    markout_1s_bps: float = 0.0
    markout_5s_bps: float = 0.0
    markout_30s_bps: float = 0.0


class MarketIntelTelemetry(BaseModel):
    """Cross-market 23-pair breadth & Deribit DVOL stress telemetry."""

    breadth: dict[str, Any] = Field(default_factory=dict)
    dvol: dict[str, Any] | None = None
