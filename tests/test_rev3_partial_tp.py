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


def test_partial_tp_stage2_fires_at_7r_and_respects_5_dollar_runner_floor() -> None:
    inst = Instrument(symbol="SOLUSDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1, min_qty=0.1)
    mgr = PartialTakeProfitManager(
        PartialTPConfig(
            enabled=True,
            trigger_r_multiple=4.0,
            scale_out_fraction=0.20,
            stage2_enabled=True,
            stage2_r_multiple=7.0,
            stage2_fraction=0.25,
            stage2_min_runner_notional_usd=5.0,
        )
    )
    # Entry=100.0, SL=95.0 -> 1R=5.0 -> Stage1(+4R)=120.0, Stage2(+7R)=135.0
    pos1 = Position(instrument=inst, quantity=1.0, avg_entry_price=100.0, market_price=120.5, stop_loss=95.0)
    o1, be1, r1 = mgr.evaluate(pos1, mark_price=120.5)
    assert o1 is not None and o1.quantity == 0.2 and o1.metadata["partial_tp_stage"] == 1
    assert be1 is not None and be1 > 100.0
    assert "PARTIAL_TP_S1" in r1
    mgr.mark_scaled("SOLUSDT", stage=1)

    # At +5.5R (mark=127.5), Stage 2 must not fire yet
    pos_runner = Position(instrument=inst, quantity=0.8, avg_entry_price=100.0, market_price=127.5, stop_loss=100.12)
    assert mgr.evaluate(pos_runner, mark_price=127.5)[0] is None

    # At +7.2R (mark=136.0), Stage 2 banks 25% of 0.8 = 0.2 SOL (leaving 0.6 SOL = $81.60 >> $5.00)
    o2, be2, r2 = mgr.evaluate(pos_runner, mark_price=136.0)
    assert o2 is not None and o2.quantity == 0.2 and o2.metadata["partial_tp_stage"] == 2
    assert be2 is None
    assert "PARTIAL_TP_S2" in r2
    mgr.mark_scaled("SOLUSDT", stage=2)

    # Persist & restore stage=2 -> no Stage 3 ever fires
    mgr_restored = PartialTakeProfitManager(mgr.config)
    mgr_restored.restore_state(mgr.export_state())
    assert mgr_restored.current_stage("SOLUSDT") == 2
    assert mgr_restored.evaluate(pos_runner, mark_price=160.0)[0] is None

    # Tiny position where Stage-2 remaining runner notional would drop below $5.00 is safely skipped
    tiny_inst = Instrument(symbol="ONDOUSDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.0001, qty_step=1.0, min_qty=1.0)
    mgr_tiny = PartialTakeProfitManager(mgr.config)
    pos_tiny = Position(instrument=tiny_inst, quantity=25.0, avg_entry_price=0.18, market_price=0.25, stop_loss=0.17)
    mgr_tiny.anchor_initial_r(pos_tiny)
    mgr_tiny.mark_scaled("ONDOUSDT", stage=1)
    # 25 ONDO @ $0.25 = $6.25; 25% slice = 6 -> rem = 19 * $0.25 = $4.75 < $5.00 -> skipped!
    o_skip, _, r_skip = mgr_tiny.evaluate(pos_tiny, mark_price=0.255)
    assert o_skip is None
    assert "SKIP_NOTIONAL" in r_skip
