"""Live performance telemetry & implementation shortfall analyzer backed by StateDB."""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
from pathlib import Path

import aiosqlite
import numpy as np
from pydantic import BaseModel, Field

from core.models import utc_now


class TelemetryReport(BaseModel):
    """Daily or rolling live execution telemetry digest."""

    window_hours: int
    total_signals: int = 0
    approved_decisions: int = 0
    rejected_decisions: int = 0
    rejection_breakdown: dict[str, int] = Field(default_factory=dict)
    total_orders: int = 0
    total_fills: int = 0
    avg_slippage_bps: float = 0.0
    total_commissions: float = 0.0
    start_equity: float = 0.0
    latest_equity: float = 0.0
    equity_change_pct: float = 0.0
    uptime_pct: float = 100.0

    def format_text(self) -> str:
        lines = [
            f"=== Algo-Engine Live Telemetry Digest (Last {self.window_hours}h) ===",
            f"  Equity:      ${self.latest_equity:,.2f} ({self.equity_change_pct:+.2f}% vs ${self.start_equity:,.2f})",
            f"  Uptime:      {self.uptime_pct:.1f}%",
            f"  Signals:     {self.total_signals} | Risk Approved: {self.approved_decisions} | Rejected: {self.rejected_decisions}",
            f"  Orders:      {self.total_orders} | Fills: {self.total_fills}",
            f"  Avg Slippage:{self.avg_slippage_bps:+.2f} bps | Commissions: ${self.total_commissions:.4f}",
        ]
        if self.rejection_breakdown:
            top_rej = ", ".join(f"{k}={v}" for k, v in sorted(self.rejection_breakdown.items()))
            lines.append(f"  Rejections:  {top_rej}")
        return "\n".join(lines)


class TelemetryAnalyzer:
    """Computes live vs. expected slippage, risk rejection stats, and uptime from StateDB."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)

    async def generate_report(self, *, window_hours: int = 24) -> TelemetryReport:
        if not self._db_path.exists():
            return TelemetryReport(window_hours=window_hours)

        cutoff_iso = (utc_now() - timedelta(hours=window_hours)).isoformat()

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row

            signals = await (
                await db.execute("SELECT * FROM signals WHERE timestamp >= ? ORDER BY id ASC", (cutoff_iso,))
            ).fetchall()
            decisions = await (
                await db.execute("SELECT * FROM risk_decisions WHERE timestamp >= ?", (cutoff_iso,))
            ).fetchall()
            orders = await (
                await db.execute("SELECT * FROM orders WHERE timestamp >= ?", (cutoff_iso,))
            ).fetchall()
            fills = await (
                await db.execute("SELECT * FROM fills WHERE timestamp >= ?", (cutoff_iso,))
            ).fetchall()
            heartbeats = await (
                await db.execute("SELECT * FROM heartbeats WHERE timestamp >= ? ORDER BY id ASC", (cutoff_iso,))
            ).fetchall()

        approved = sum(1 for d in decisions if d["approved"] == 1)
        rejected = sum(1 for d in decisions if d["approved"] == 0)
        rej_counts: Counter[str] = Counter()
        for d in decisions:
            if d["approved"] == 0:
                code = str(d["reason"]).split(":", 1)[0].strip()
                rej_counts[code] += 1

        # Compute implementation shortfall (live fill price vs expected signal entry_price in bps)
        latest_sig_price: dict[str, float] = {}
        for s in signals:
            if s["entry_price"]:
                latest_sig_price[str(s["symbol"])] = float(s["entry_price"])

        slippages_bps: list[float] = []
        total_comm = 0.0
        for f in fills:
            total_comm += float(f["commission"] or 0.0)
            exp = latest_sig_price.get(str(f["symbol"]))
            fill_px = float(f["avg_fill_price"] or 0.0)
            if exp and exp > 0 and fill_px > 0:
                # Positive bps = adverse slippage (paid more on BUY or received less on SELL)
                raw_diff = (fill_px - exp) / exp * 10_000.0
                adverse = raw_diff if str(f["side"]).upper() == "BUY" else -raw_diff
                slippages_bps.append(adverse)

        equities = [float(h["equity"]) for h in heartbeats if float(h["equity"] or 0.0) > 0]
        start_eq = equities[0] if equities else 0.0
        latest_eq = equities[-1] if equities else 0.0
        eq_chg = ((latest_eq - start_eq) / start_eq * 100.0) if start_eq > 0 else 0.0

        healthy_hbs = sum(1 for h in heartbeats if str(h["status"]).upper() != "DISCONNECTED")
        uptime_pct = (healthy_hbs / len(heartbeats) * 100.0) if heartbeats else 100.0

        return TelemetryReport(
            window_hours=window_hours,
            total_signals=len(signals),
            approved_decisions=approved,
            rejected_decisions=rejected,
            rejection_breakdown=dict(rej_counts),
            total_orders=len(orders),
            total_fills=len(fills),
            avg_slippage_bps=float(np.mean(slippages_bps)) if slippages_bps else 0.0,
            total_commissions=total_comm,
            start_equity=start_eq,
            latest_equity=latest_eq,
            equity_change_pct=eq_chg,
            uptime_pct=uptime_pct,
        )


class ExecutionMetricsTracker:
    """Tracks tick-to-signal / signal-to-ack latency percentiles, maker-fill ratio, and post-fill markouts."""

    def __init__(self) -> None:
        self._tick_to_signal_ms: list[float] = []
        self._signal_to_ack_ms: list[float] = []
        self._maker_fills: int = 0
        self._taker_fills: int = 0
        self._markout_1s_bps: list[float] = []
        self._markout_5s_bps: list[float] = []
        self._markout_30s_bps: list[float] = []

    def record_tick_to_signal(self, latency_ms: float) -> None:
        if latency_ms >= 0.0:
            self._tick_to_signal_ms.append(float(latency_ms))

    def record_signal_to_ack(self, latency_ms: float) -> None:
        if latency_ms >= 0.0:
            self._signal_to_ack_ms.append(float(latency_ms))

    def record_fill_type(self, *, is_maker: bool) -> None:
        if is_maker:
            self._maker_fills += 1
        else:
            self._taker_fills += 1

    def record_adverse_selection_markout(
        self,
        *,
        side: str,
        fill_price: float,
        price_1s: float | None = None,
        price_5s: float | None = None,
        price_30s: float | None = None,
    ) -> dict[str, float]:
        """Compute signed post-fill markout PnL in bps (+ = favorable move, - = adverse selection)."""
        if fill_price <= 0.0:
            return {}
        sign = 1.0 if side.upper() == "BUY" else -1.0
        out: dict[str, float] = {}
        for label, px, bucket in (
            ("1s", price_1s, self._markout_1s_bps),
            ("5s", price_5s, self._markout_5s_bps),
            ("30s", price_30s, self._markout_30s_bps),
        ):
            if px is not None and px > 0.0:
                bps = sign * ((px - fill_price) / fill_price) * 10_000.0
                bucket.append(bps)
                out[label] = bps
        return out

    @staticmethod
    def _percentiles(values: list[float]) -> dict[str, float]:
        if not values:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        arr = np.asarray(values, dtype=float)
        return {
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
        }

    @property
    def maker_fill_ratio(self) -> float:
        total = self._maker_fills + self._taker_fills
        return self._maker_fills / total if total > 0 else 0.0

    def summary(self) -> dict[str, object]:
        return {
            "tick_to_signal_ms": self._percentiles(self._tick_to_signal_ms),
            "signal_to_ack_ms": self._percentiles(self._signal_to_ack_ms),
            "maker_fill_ratio": round(self.maker_fill_ratio, 4),
            "maker_fills": self._maker_fills,
            "taker_fills": self._taker_fills,
            "markout_1s_bps": float(np.mean(self._markout_1s_bps)) if self._markout_1s_bps else 0.0,
            "markout_5s_bps": float(np.mean(self._markout_5s_bps)) if self._markout_5s_bps else 0.0,
            "markout_30s_bps": float(np.mean(self._markout_30s_bps)) if self._markout_30s_bps else 0.0,
        }
