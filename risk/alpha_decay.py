"""CUSUM / Page-Hinkley Live Alpha-Decay Detector (Stage 3).

Mathematically monitors realized per-symbol trade returns against expected edge.
When cumulative negative drift breaches the CUSUM threshold ``h``, automatically
throttles capital allocation for the decaying symbol (e.g. to 0.25x) until fresh
winning trades restore expectancy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field


class CUSUMDecayConfig(BaseModel):
    """Parameters for one-sided downward CUSUM alpha-decay detection."""

    expected_return_pct: float = Field(
        default=0.005,
        description="Expected mean net return per trade (0.005 = +0.5% per trade).",
    )
    slack_k: float = Field(
        default=0.005,
        ge=0.0,
        description="Allowance / tolerance slack before accumulating negative drift.",
    )
    threshold_h: float = Field(
        default=0.06,
        gt=0.0,
        description="Cumulative negative drift threshold triggering alpha-decay throttle (0.06 = 6% excess drag).",
    )
    decayed_size_scale: float = Field(
        default=0.25,
        gt=0.0,
        le=1.0,
        description="Position size multiplier applied to symbols currently flagged as decaying.",
    )
    recovery_ratio: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        description="Hysteresis ratio: decay clears once CUSUM statistic recovers below threshold_h * recovery_ratio.",
    )


@dataclass
class _SymbolDecayState:
    cusum_neg: float = 0.0
    trades: int = 0
    decayed: bool = False


class CUSUMAlphaDecayGuard:
    """Tracks per-symbol realized trade expectancy drift and auto-throttles decaying pairs."""

    def __init__(self, config: CUSUMDecayConfig | None = None) -> None:
        self._config = config or CUSUMDecayConfig()
        self._states: dict[str, _SymbolDecayState] = {}

    @property
    def config(self) -> CUSUMDecayConfig:
        return self._config

    def record_trade_return(self, symbol: str, return_pct: float) -> bool:
        """Update CUSUM statistic for ``symbol`` with a closed trade's net return fraction (e.g. -0.02 = -2%).

        Returns ``True`` if ``symbol`` is currently flagged as decaying.
        """
        sym = symbol.upper()
        st = self._states.setdefault(sym, _SymbolDecayState())
        cfg = self._config
        st.trades += 1

        # One-sided bounded downward CUSUM: accumulates when return_pct < expected - slack;
        # capped at 1.25x threshold_h so historical outliers never permanently lock a symbol at 0.25x.
        drift = (cfg.expected_return_pct - cfg.slack_k) - float(return_pct)
        st.cusum_neg = min(cfg.threshold_h * 1.25, max(0.0, st.cusum_neg + drift))

        if st.cusum_neg >= cfg.threshold_h:
            st.decayed = True
        elif st.decayed and st.cusum_neg <= cfg.threshold_h * cfg.recovery_ratio:
            st.decayed = False
        return st.decayed

    def is_decaying(self, symbol: str) -> bool:
        st = self._states.get(symbol.upper())
        return bool(st.decayed) if st is not None else False

    def size_multiplier(self, symbol: str) -> float:
        """Return ``decayed_size_scale`` if ``symbol`` is statistically decaying, else ``1.0``."""
        return self._config.decayed_size_scale if self.is_decaying(symbol) else 1.0

    def decaying_symbols(self) -> list[str]:
        return sorted(sym for sym, st in self._states.items() if st.decayed)

    def export_state(self) -> dict[str, dict[str, Any]]:
        return {
            sym: {
                "cusum_neg": round(st.cusum_neg, 5),
                "trades": st.trades,
                "decayed": st.decayed,
            }
            for sym, st in self._states.items()
        }

    def restore_state(self, payload: dict[str, Any] | None) -> None:
        if not isinstance(payload, dict):
            return
        cap = self._config.threshold_h * 1.25
        for sym, item in payload.items():
            if not isinstance(item, dict):
                continue
            raw_c = min(cap, max(0.0, float(item.get("cusum_neg") or 0.0)))
            self._states[str(sym).upper()] = _SymbolDecayState(
                cusum_neg=raw_c,
                trades=int(item.get("trades") or 0),
                decayed=bool(item.get("decayed", False)) and raw_c > self._config.threshold_h * self._config.recovery_ratio,
            )
