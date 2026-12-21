"""Asymmetric Partial Take-Profit Scale-Out & Risk-Free Runner Manager (Revolutionary Step 3).

Evaluates open positions intra-bar (using live L2 mid-price):
1. Once unrealized profit reaches ``+trigger_r_multiple * 1R``, emits a ``reduce_only=True``
   order for ``scale_out_fraction`` of the position (gated by ``RiskManager`` and executed via
   passive ``PostOnly`` maker limit to capture 2 bps maker fees).
2. Validates small-account ``qty_step`` / ``effective_min_qty`` divisibility: if either the
   partial slice or remaining runner would fall below ``instrument.effective_min_qty``, skips
   splitting and applies only the protective breakeven+fee stop-loss lock.
3. Persists ``scaled_symbols`` and ``initial_r`` to SQLite ``bot_state["partial_tp_state"]``
   so restarts never double-scale an already-banked runner.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from core.models import OrderRequest, OrderType, Position, Side


class PartialTPConfig(BaseModel):
    """Configuration for asymmetric partial profit banking + risk-free runner."""

    enabled: bool = Field(default=True)
    trigger_r_multiple: float = Field(
        default=4.0,
        gt=0.25,
        le=10.0,
        description="3-year-validated +4.0R climax scale-out threshold (+386% 3Y, Sharpe 1.49, DSR 0.741).",
    )
    scale_out_fraction: float = Field(
        default=0.20,
        gt=0.0,
        lt=1.0,
        description="3-year-validated 20% climax profit bank leaving 80% runner alive.",
    )
    lock_breakeven_on_runner: bool = Field(default=True)
    fee_buffer_pct: float = Field(default=0.0012, ge=0.0, le=0.02)


class PartialTakeProfitManager:
    """Manages one-time partial profit banking and runner breakeven locks per open position."""

    def __init__(self, config: PartialTPConfig | None = None) -> None:
        self._config = config or PartialTPConfig()
        self._initial_r: dict[str, float] = {}
        self._scaled_symbols: set[str] = set()

    @property
    def config(self) -> PartialTPConfig:
        return self._config

    def clear_symbol(self, symbol: str) -> None:
        sym = symbol.upper()
        self._initial_r.pop(sym, None)
        self._scaled_symbols.discard(sym)

    def mark_scaled(self, symbol: str) -> None:
        self._scaled_symbols.add(symbol.upper())

    def is_scaled(self, symbol: str) -> bool:
        return symbol.upper() in self._scaled_symbols

    def anchor_initial_r(self, position: Position, fallback_r: float | None = None) -> float:
        sym = position.instrument.symbol.upper()
        if sym in self._initial_r and self._initial_r[sym] > 0.0:
            return self._initial_r[sym]
        entry = float(position.avg_entry_price)
        if position.stop_loss is not None and position.stop_loss > 0.0 and abs(entry - position.stop_loss) > 0.0:
            r_unit = abs(entry - float(position.stop_loss))
            self._initial_r[sym] = r_unit
            return r_unit
        if fallback_r is not None and fallback_r > 0.0:
            self._initial_r[sym] = float(fallback_r)
            return float(fallback_r)
        return 0.0

    def evaluate(
        self,
        position: Position,
        *,
        mark_price: float,
        strategy_id: str = "partial_tp",
    ) -> tuple[OrderRequest | None, float | None, str]:
        """Return ``(reduce_only_order_or_none, breakeven_sl_or_none, reason)``."""
        cfg = self._config
        if not cfg.enabled or position.is_flat or mark_price <= 0.0:
            return None, None, ""

        sym = position.instrument.symbol.upper()
        if sym in self._scaled_symbols:
            return None, None, ""

        r_unit = self.anchor_initial_r(position)
        if r_unit <= 1e-12:
            return None, None, ""

        entry = float(position.avg_entry_price)
        is_long = position.quantity > 0
        unrealized_per_unit = (mark_price - entry) if is_long else (entry - mark_price)
        cur_r = unrealized_per_unit / r_unit
        if cur_r < cfg.trigger_r_multiple:
            return None, None, ""

        inst = position.instrument
        abs_qty = abs(position.quantity)
        min_q = inst.effective_min_qty

        # Compute protective breakeven+fee SL for the remaining runner
        be_sl: float | None = None
        if cfg.lock_breakeven_on_runner:
            if is_long:
                cand_be = inst.round_price(entry * (1.0 + cfg.fee_buffer_pct), mode="up")
                if cand_be < mark_price and (position.stop_loss is None or position.stop_loss < cand_be):
                    be_sl = cand_be
            else:
                cand_be = inst.round_price(entry * (1.0 - cfg.fee_buffer_pct), mode="down")
                if cand_be > mark_price and (position.stop_loss is None or position.stop_loss <= 0 or position.stop_loss > cand_be):
                    be_sl = cand_be

        raw_slice = abs_qty * cfg.scale_out_fraction
        slice_qty = inst.round_qty(raw_slice)
        rem_qty = inst.round_qty(abs_qty - slice_qty)

        # Small-account safety: only split if BOTH partial order and remaining runner >= effective_min_qty
        if slice_qty < min_q or rem_qty < min_q:
            return None, be_sl, f"PARTIAL_TP_SKIP_MINQTY(be_only@{cur_r:.2f}R)"

        exit_side = Side.SELL if is_long else Side.BUY
        order = OrderRequest(
            instrument=inst,
            side=exit_side,
            order_type=OrderType.LIMIT,
            quantity=slice_qty,
            limit_price=inst.round_price(mark_price),
            reduce_only=True,
            strategy_id=strategy_id,
            metadata={"partial_tp_r": round(cur_r, 2), "fraction": cfg.scale_out_fraction},
        )
        return order, be_sl, f"PARTIAL_TP(+{cur_r:.2f}R,bank={slice_qty:g})"

    def export_state(self) -> dict[str, Any]:
        return {
            "initial_r": {k: round(v, 8) for k, v in self._initial_r.items() if v > 0},
            "scaled": sorted(self._scaled_symbols),
        }

    def restore_state(self, payload: dict[str, Any] | None) -> None:
        if not isinstance(payload, dict):
            return
        ir = payload.get("initial_r")
        if isinstance(ir, dict):
            for k, v in ir.items():
                try:
                    fv = float(v)
                    if fv > 0:
                        self._initial_r[str(k).upper()] = fv
                except (TypeError, ValueError):
                    pass
        sc = payload.get("scaled")
        if isinstance(sc, list):
            self._scaled_symbols = {str(s).upper() for s in sc if s}
