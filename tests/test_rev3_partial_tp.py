"""Unit tests for Revolutionary Step 3: Asymmetric Partial Take-Profit Scale-Out Manager."""

from __future__ import annotations

from core.models import AssetClass, Instrument, Position, Side
from execution.partial_tp import PartialTakeProfitManager, PartialTPConfig


def test_partial_tp_manager_banks_slice_locks_be_and_persists_once() -> None:
    inst = Instrument(symbol="SUIUSDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.001, qty_step=1.0, min_qty=1.0)
    mgr = PartialTakeProfitManager(PartialTPConfig(enabled=True, trigger_r_multiple=1.5, scale_out_fraction=0.40))

    # Entry=2.000, SL=1.900 -> 1R = 0.100 -> +1.5R trigger = 2.150
    pos = Position(instrument=inst, quantity=20.0, avg_entry_price=2.000, market_price=2.100, stop_loss=1.900)
    ord1, be1, _ = mgr.evaluate(pos, mark_price=2.100)
    assert ord1 is None and be1 is None

    # Reaches +1.6R (mark=2.160) -> emits reduce_only SELL for 8.0 contracts + breakeven SL > 2.000
    ord2, be2, reason = mgr.evaluate(pos, mark_price=2.160)
    assert ord2 is not None
    assert ord2.reduce_only is True
    assert ord2.side == Side.SELL
    assert ord2.quantity == 8.0
    assert be2 is not None and be2 > 2.000
    assert "PARTIAL_TP" in reason

    mgr.mark_scaled("SUIUSDT")
    # Persistence round-trip ensures restarts never double-scale the remaining 12.0 runner
    mgr2 = PartialTakeProfitManager(PartialTPConfig(enabled=True, trigger_r_multiple=1.5, scale_out_fraction=0.40))
    mgr2.restore_state(mgr.export_state())
    ord3, be3, _ = mgr2.evaluate(pos, mark_price=2.250)
    assert ord3 is None and be3 is None


def test_partial_tp_skips_order_split_when_below_min_qty_but_still_locks_be() -> None:
    inst = Instrument(symbol="LTCUSDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1, min_qty=0.5)
    mgr = PartialTakeProfitManager(PartialTPConfig(enabled=True, trigger_r_multiple=1.5, scale_out_fraction=0.50))

    # Small $68 account position: 0.6 LTC -> 50% slice = 0.3 < min_qty 0.5! Must NOT submit invalid order, only lock BE
    pos = Position(instrument=inst, quantity=0.6, avg_entry_price=44.00, market_price=47.00, stop_loss=42.50)
    order, be_sl, reason = mgr.evaluate(pos, mark_price=47.00)
    assert order is None
    assert be_sl is not None and be_sl > 44.00
    assert "SKIP_MINQTY" in reason
