"""Unit tests for Stage 4 — Multi-Venue Synthetic Fair Value, Avellaneda-Stoikov Quoting & Expected-Alpha Router."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from core.models import (
    AssetClass,
    Instrument,
    MicrostructureState,
    OrderRequest,
    OrderResult,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
)
from data.lead_lag import CrossVenueLeadLagWatcher, ExternalBBO, SyntheticFairValueEngine
from execution.maker_executor import MakerExecutionConfig, MakerOrderExecutor


def _inst(sym: str = "SOLUSDT") -> Instrument:
    return Instrument(
        symbol=sym,
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.01,
        qty_step=0.1,
    )


def test_synthetic_fair_value_fusion_staleness_and_outlier_rejection() -> None:
    now = datetime(2026, 12, 16, 18, 0, 0, tzinfo=timezone.utc)
    fv = SyntheticFairValueEngine(max_quote_age_seconds=5.0, outlier_bps=150.0)

    fv.update(ExternalBBO(venue="binance", symbol="SOLUSDT", bid=100.10, ask=100.14, timestamp_utc=now))
    fv.update(ExternalBBO(venue="coinbase", symbol="SOLUSDT", bid=100.06, ask=100.10, timestamp_utc=now))

    # Weights: binance=0.50 (mid 100.12), coinbase=0.30 (mid 100.08), bybit=0.20 (local 100.00)
    # Fair = 0.50*100.12 + 0.30*100.08 + 0.20*100.00 = 100.084 -> +8.4 bps vs local 100.00
    fair, disloc, n_venues = fv.compute("SOLUSDT", local_mid=100.00, now=now)
    assert n_venues == 3
    assert abs(fair - 100.084) < 1e-6
    assert abs(disloc - 8.4) < 0.05

    # Outlier spike on coinbase (+500 bps bad tick) must be rejected when 3 venues are live
    fv.update(ExternalBBO(venue="coinbase", symbol="SOLUSDT", bid=105.00, ask=105.10, timestamp_utc=now))
    fair_clean, _, n_clean = fv.compute("SOLUSDT", local_mid=100.00, now=now)
    assert n_clean == 2
    assert fair_clean < 100.20

    # Stale quotes (> 5s old) are ignored cleanly
    fair_stale, disloc_stale, n_stale = fv.compute("SOLUSDT", local_mid=100.00, now=now + timedelta(seconds=10))
    assert n_stale == 1
    assert abs(fair_stale - 100.00) < 1e-6 and abs(disloc_stale) < 1e-6


def test_cross_venue_watcher_multi_venue_fair_price() -> None:
    now = datetime(2026, 12, 16, 18, 0, 0, tzinfo=timezone.utc)
    seen: list[tuple[str, float]] = []
    watcher = CrossVenueLeadLagWatcher(
        ["SOLUSDT"],
        local_mid_provider=lambda _s: 100.0,
        on_dislocation=lambda s, d: seen.append((s, d)),
    )
    watcher.on_external_bbo("SOLUSDT", 100.10, 100.14, now, venue="binance")
    d2 = watcher.on_external_bbo("SOLUSDT", 100.06, 100.10, now, venue="coinbase")
    assert watcher.get_fair_price("SOLUSDT") is not None
    assert abs((watcher.get_fair_price("SOLUSDT") or 0.0) - 100.084) < 1e-6
    assert abs(d2 - 8.4) < 0.05
    assert len(seen) == 2


async def test_avellaneda_stoikov_skew_and_expected_alpha_ioc_router() -> None:
    now = datetime(2026, 12, 16, 18, 0, 0, tzinfo=timezone.utc)
    inst = _inst("SOLUSDT")

    class _MockStream:
        def __init__(self, micro: MicrostructureState) -> None:
            self.micro = micro

        def get_microstructure(self, symbol: str) -> MicrostructureState:
            return self.micro

        def get_orderbook(self, symbol: str):
            return None

    class _MockBroker:
        def __init__(self) -> None:
            self.placed: list[OrderRequest] = []

        async def get_best_bid_ask(self, instrument: Instrument) -> tuple[float, float]:
            return 100.00, 100.04

        async def place_order(self, order: OrderRequest) -> OrderResult:
            self.placed.append(order)
            return OrderResult(
                client_order_id=order.client_order_id,
                broker_order_id="EX-1",
                instrument=order.instrument,
                side=order.side,
                order_type=order.order_type,
                quantity=order.quantity,
                filled_qty=order.quantity,
                avg_fill_price=100.04,
                status=OrderStatus.FILLED,
            )

    # 1. Runaway high-conviction BUY (meta_prob=0.65 -> alpha=27bps >= 2x taker cost 15bps, drift=+6.5bps) -> IOC!
    micro_runaway = MicrostructureState(
        symbol="SOLUSDT",
        timestamp_utc=now,
        spread_bps=4.0,
        micro_price_edge_bps=+2.5,
        lead_lag_dislocation_bps=+4.0,
        toxicity_score=0.30,
    )
    ex = MakerOrderExecutor(
        MakerExecutionConfig(enable_expected_alpha_ioc=True, taker_fee_bps=5.5),
        stream_manager=_MockStream(micro_runaway),
    )
    brk = _MockBroker()
    hi_conv_order = OrderRequest(
        instrument=inst,
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=1.0,
        metadata={"meta_prob": 0.65},
    )
    res = await ex.execute(brk, hi_conv_order)
    assert res.status == OrderStatus.FILLED
    assert brk.placed[0].time_in_force == TimeInForce.IOC
    assert ex._total_alpha_ioc_routes == 1

    # 2. Balanced flow with adverse micro-price (-4bps) -> stays strictly passive PostOnly skewed below bid!
    micro_adverse = MicrostructureState(
        symbol="SOLUSDT",
        timestamp_utc=now,
        spread_bps=4.0,
        micro_price_edge_bps=-4.0,
        lead_lag_dislocation_bps=0.0,
        toxicity_score=0.25,
    )
    ex2 = MakerOrderExecutor(
        MakerExecutionConfig(enable_expected_alpha_ioc=True, inventory_skew_bps=2.0),
        stream_manager=_MockStream(micro_adverse),
    )
    brk2 = _MockBroker()
    normal_order = OrderRequest(
        instrument=inst,
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=1.0,
        metadata={"meta_prob": 0.52},
    )
    await ex2.execute(brk2, normal_order)
    assert brk2.placed[0].time_in_force == TimeInForce.POST_ONLY
    assert (brk2.placed[0].limit_price or 0.0) < 100.00  # Skewed passively below best_bid
