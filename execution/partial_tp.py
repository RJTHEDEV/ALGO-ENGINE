"""Two-Stage Asymmetric Climax Take-Profit & Risk-Free Runner Manager.

Evaluates open positions intra-bar (using live L2 mid-price):
1. **Stage 1 Climax (`+4.0R` default):** Emits a ``reduce_only=True`` passive ``PostOnly`` maker
   order for ``20%`` of the open position and locks the runner's server-side stop-loss to
   fee-buffered breakeven (`+0.12%`).
2. **Stage 2 Parabolic Climax (`+7.0R` default, 3Y Sharpe 2.44 / MaxDD 25.3%):** Emits a second
   ``reduce_only=True`` maker order for ``25%`` of the remaining runner whenever both the slice
   and remaining runner clear ``instrument.effective_min_qty`` and ``stage2_min_runner_notional_usd``
   (`$5.00` default so small accounts never leave dust runners).
3. Persists ``stages`` and ``initial_r`` to SQLite ``bot_state["partial_tp_state"]`` (with full
   backward compatibility for legacy ``scaled`` lists) so restarts never double-scale a position.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from core.models import OrderRequest, OrderType, Position, Side


class PartialTPConfig(BaseModel):
    """Configuration for 2-stage asymmetric climax profit banking + risk-free runner."""

    enabled: bool = Field(default=True)
    trigger_r_multiple: float = Field(
        default=4.0,
        gt=0.25,
        le=15.0,
        description="Stage-1 climax scale-out threshold (+4.0R default).",
    )
    scale_out_fraction: float = Field(
        default=0.20,
        gt=0.0,
        lt=1.0,
        description="Stage-1 profit slice fraction (20% default, leaving 80% runner).",
    )
    stage2_enabled: bool = Field(
        default=True,
        description="Enable Stage-2 parabolic climax scale-out (+7.0R 25% -> 3Y Sharpe 2.44).",
    )
    stage2_r_multiple: float = Field(
        default=7.0,
        gt=0.5,
        le=25.0,
        description="Stage-2 parabolic climax scale-out threshold (+7.0R default).",
    )
    stage2_fraction: float = Field(
        default=0.25,
        gt=0.0,
        lt=1.0,
        description="Stage-2 profit slice fraction of remaining runner (25% default).",
    )
    stage2_min_runner_notional_usd: float = Field(
        default=5.0,
        ge=0.0,
        description="Minimum remaining runner notional ($ USD) required to split a Stage-2 slice.",
    )
    lock_breakeven_on_runner: bool = Field(default=True)
    fee_buffer_pct: float = Field(default=0.0012, ge=0.0, le=0.02)


class PartialTakeProfitManager:
    """Manages 2-stage climax profit banking and runner breakeven locks per open position."""

    def __init__(self, config: PartialTPConfig | None = None) -> None:
        self._config = config or PartialTPConfig()
        self._initial_r: dict[str, float] = {}
        self._stage_by_symbol: dict[str, int] = {}

    @property
    def config(self) -> PartialTPConfig:
        return self._config

    def clear_symbol(self, symbol: str) -> None:
        sym = symbol.upper()
        self._initial_r.pop(sym, None)
        self._stage_by_symbol.pop(sym, None)

    def current_stage(self, symbol: str) -> int:
        return self._stage_by_symbol.get(symbol.upper(), 0)

    @property
    def max_stages(self) -> int:
        cfg = self._config
        return 2 if (cfg.stage2_enabled and cfg.stage2_r_multiple > cfg.trigger_r_multiple) else 1

    def mark_scaled(self, symbol: str, *, stage: int | None = None) -> None:
        sym = symbol.upper()
        cur = self._stage_by_symbol.get(sym, 0)
        target = (cur + 1) if stage is None else max(cur, int(stage))
        self._stage_by_symbol[sym] = min(2, max(1, target))

    def is_scaled(self, symbol: str) -> bool:
        return self.current_stage(symbol) >= 1

    def is_fully_scaled(self, symbol: str) -> bool:
        """Return True only when all enabled climax scale-out stages (Stage 1 + optional Stage 2) are complete."""
        return self.current_stage(symbol) >= self.max_stages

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
        done_stage = self._stage_by_symbol.get(sym, 0)
        max_stages = 2 if (cfg.stage2_enabled and cfg.stage2_r_multiple > cfg.trigger_r_multiple) else 1
        if done_stage >= max_stages:
            return None, None, ""

        r_unit = self.anchor_initial_r(position)
        if r_unit <= 1e-12:
            return None, None, ""

        entry = float(position.avg_entry_price)
        is_long = position.quantity > 0
        unrealized_per_unit = (mark_price - entry) if is_long else (entry - mark_price)
        cur_r = unrealized_per_unit / r_unit

        if done_stage == 0:
            if cur_r < cfg.trigger_r_multiple:
                return None, None, ""
            target_stage = 1
            frac = cfg.scale_out_fraction
        else:
            if not cfg.stage2_enabled or cur_r < cfg.stage2_r_multiple:
                return None, None, ""
            target_stage = 2
            frac = cfg.stage2_fraction

        inst = position.instrument
        abs_qty = abs(position.quantity)
        min_q = inst.effective_min_qty

        # Compute protective breakeven+fee SL for the remaining runner (Stage 1)
        be_sl: float | None = None
        if cfg.lock_breakeven_on_runner and target_stage == 1:
            if is_long:
                cand_be = inst.round_price(entry * (1.0 + cfg.fee_buffer_pct), mode="up")
                if cand_be < mark_price and (position.stop_loss is None or position.stop_loss < cand_be):
                    be_sl = cand_be
            else:
                cand_be = inst.round_price(entry * (1.0 - cfg.fee_buffer_pct), mode="down")
                if cand_be > mark_price and (
                    position.stop_loss is None or position.stop_loss <= 0 or position.stop_loss > cand_be
                ):
                    be_sl = cand_be

        raw_slice = abs_qty * frac
        slice_qty = inst.round_qty(raw_slice)
        rem_qty = inst.round_qty(abs_qty - slice_qty)

        # Small-account safety: only split if BOTH partial order and remaining runner >= effective_min_qty
        if slice_qty < min_q or rem_qty < min_q:
            return None, be_sl, f"PARTIAL_TP_S{target_stage}_SKIP_MINQTY(be_only@{cur_r:.2f}R)"

        if target_stage == 2 and cfg.stage2_min_runner_notional_usd > 0.0:
            rem_notional = inst.notional_value(rem_qty, mark_price)
            if rem_notional < cfg.stage2_min_runner_notional_usd:
                return None, None, f"PARTIAL_TP_S2_SKIP_NOTIONAL(rem=${rem_notional:.2f}<${cfg.stage2_min_runner_notional_usd:.2f})"

        exit_side = Side.SELL if is_long else Side.BUY
        order = OrderRequest(
            instrument=inst,
            side=exit_side,
            order_type=OrderType.LIMIT,
            quantity=slice_qty,
            limit_price=inst.round_price(mark_price),
            reduce_only=True,
            strategy_id=strategy_id,
            metadata={
                "partial_tp_r": round(cur_r, 2),
                "partial_tp_stage": target_stage,
                "fraction": frac,
            },
        )
        return order, be_sl, f"PARTIAL_TP_S{target_stage}(+{cur_r:.2f}R,bank={slice_qty:g})"

    def export_state(self) -> dict[str, Any]:
        return {
            "initial_r": {k: round(v, 8) for k, v in self._initial_r.items() if v > 0},
            "stages": {k: int(v) for k, v in sorted(self._stage_by_symbol.items()) if v > 0},
            "scaled": sorted(k for k, v in self._stage_by_symbol.items() if v >= 1),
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
        stages = payload.get("stages")
        if isinstance(stages, dict):
            self._stage_by_symbol = {
                str(k).upper(): min(2, max(1, int(v)))
                for k, v in stages.items()
                if k and int(v) > 0
            }
        else:
            sc = payload.get("scaled")
            if isinstance(sc, list):
                self._stage_by_symbol = {str(s).upper(): 1 for s in sc if s}
