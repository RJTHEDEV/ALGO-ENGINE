"""Unit & integration tests for Stage 2 — Pod B Beta-Neutral Cross-Sectional Stat-Arb."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from brokers.base import BaseBroker
from config.settings import Settings
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
    Side,
    SignalAction,
    standardize_ohlcv_df,
)
from execution.runner import LiveRunner, WatchlistEntry
from execution.state_db import StateDB
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
from strategy.beta_neutral_stat_arb import BetaNeutralStatArbConfig, BetaNeutralStatArbStrategy


def _inst(sym: str) -> Instrument:
    return Instrument(
        symbol=sym,
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.01,
        qty_step=0.1,
        min_qty=0.1,
    )


def _build_synthetic_universe(n: int = 160) -> tuple[dict[str, Instrument], dict[str, pd.DataFrame]]:
    rng = np.random.default_rng(7)
    base = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    ts = [base + timedelta(hours=i) for i in range(n)]
    mkt = rng.normal(0.0, 0.008, size=n)

    # 6 assets with distinct betas and distinct idiosyncratic alpha drifts
    specs = {
        "LEAD1USDT": (0.8, +0.0025),   # Low-beta strong idiosyncratic leader
        "LEAD2USDT": (1.5, +0.0022),   # High-beta strong idiosyncratic leader
        "MID1USDT": (1.0, +0.0001),
        "MID2USDT": (1.0, -0.0001),
        "LAG1USDT": (0.8, -0.0022),    # Low-beta bleeder
        "LAG2USDT": (1.5, -0.0025),    # High-beta bleeder
    }
    insts: dict[str, Instrument] = {}
    dfs: dict[str, pd.DataFrame] = {}
    for sym, (beta, alpha) in specs.items():
        rets = beta * mkt + alpha + rng.normal(0.0, 0.002, size=n)
        close = 100.0 * np.exp(np.cumsum(rets))
        df = standardize_ohlcv_df(
            pd.DataFrame(
                {
                    "timestamp": ts,
                    "open": close * 0.999,
                    "high": close * 1.003,
                    "low": close * 0.997,
                    "close": close,
                    "volume": 1000.0,
                }
            )
        )
        insts[sym] = _inst(sym)
        dfs[sym] = df
    return insts, dfs


def test_beta_neutral_ranking_beta_sizing_and_hysteresis() -> None:
    insts, dfs = _build_synthetic_universe(160)
    cfg = BetaNeutralStatArbConfig(
        momentum_lookback_bars=120,
        beta_lookback_bars=120,
        top_k=2,
        bottom_k=2,
        rank_hysteresis=1,
        rebalance_hours=12,
        target_risk_pct=0.025,
    )
    strat = BetaNeutralStatArbStrategy(cfg)
    ranked = strat.rank_universe(dfs)
    assert len(ranked) == 6
    top2 = {a.symbol for a in ranked[:2]}
    bot2 = {a.symbol for a in ranked[-2:]}
    assert top2 == {"LEAD1USDT", "LEAD2USDT"}
    assert bot2 == {"LAG1USDT", "LAG2USDT"}

    # Verify beta estimation distinguishes high-beta vs low-beta assets
    by_sym = {a.symbol: a for a in ranked}
    assert by_sym["LEAD2USDT"].beta > by_sym["LEAD1USDT"].beta

    now = datetime(2026, 1, 7, 16, 0, tzinfo=timezone.utc)
    sigs = strat.generate_rebalance_signals(
        instruments=insts,
        bars_by_symbol=dfs,
        open_positions={},
        timestamp=now,
    )
    long_sigs = {s.instrument.symbol: s for s in sigs if s.action == SignalAction.LONG}
    short_sigs = {s.instrument.symbol: s for s in sigs if s.action == SignalAction.SHORT}
    assert set(long_sigs.keys()) == {"LEAD1USDT", "LEAD2USDT"}
    assert set(short_sigs.keys()) == {"LAG1USDT", "LAG2USDT"}

    # Beta-matched sizing: low-beta LEAD1 gets larger target_risk_pct than high-beta LEAD2
    assert (long_sigs["LEAD1USDT"].target_risk_pct or 0.0) > (long_sigs["LEAD2USDT"].target_risk_pct or 0.0)

    # Hysteresis: holding MID1USDT (rank #3 = index 2, inside top_k + hysteresis = 3) must NOT exit!
    mid_sym = ranked[2].symbol
    open_pos = {
        mid_sym: Position(instrument=insts[mid_sym], quantity=5.0, avg_entry_price=100.0, market_price=100.0),
        "LAG2USDT": Position(instrument=insts["LAG2USDT"], quantity=5.0, avg_entry_price=100.0, market_price=100.0),
    }
    sigs2 = strat.generate_rebalance_signals(
        instruments=insts,
        bars_by_symbol=dfs,
        open_positions=open_pos,
        timestamp=now + timedelta(hours=12),
    )
    flat_syms = {s.instrument.symbol for s in sigs2 if s.action == SignalAction.FLAT}
    assert mid_sym not in flat_syms      # Kept by hysteresis buffer
    assert "LAG2USDT" in flat_syms       # Long on bottom-ranked bleeder is exited!


class _NoOpStrat(BaseStrategy):
    @property
    def strategy_id(self) -> str:
        return "noop"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h",)

    def on_bars(self, instrument, bars_by_tf, current_position=None):
        return None


class _StatArbMockBroker(BaseBroker):
    def __init__(self) -> None:
        self.placed: list[OrderRequest] = []

    @property
    def name(self) -> str:
        return "bybit"

    @property
    def supported_asset_classes(self) -> frozenset[AssetClass]:
        return frozenset({AssetClass.CRYPTO_PERP})

    async def connect(self) -> None:
        pass

    async def disconnect(self) -> None:
        pass

    async def health_check(self) -> bool:
        return True

    async def fetch_historical_bars(self, *args: Any, **kwargs: Any) -> list[Bar]:
        return []

    async def subscribe_bars(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def subscribe_private_executions(self, callback: Any) -> None:
        pass

    async def amend_order(self, broker_order_id, instrument, *, new_price=None, new_quantity=None) -> OrderResult:
        return OrderResult(client_order_id=broker_order_id, broker_order_id=broker_order_id, instrument=instrument, side=Side.BUY, status=OrderStatus.SUBMITTED)

    async def cancel_all_orders(self, instrument=None) -> int:
        return 0

    async def get_positions(self) -> list[Position]:
        return []

    async def get_account_balance(self) -> dict[str, Any]:
        return {"equity": 1000.0}

    async def place_order(self, order: OrderRequest) -> OrderResult:
        self.placed.append(order)
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=f"SA-{len(self.placed)}",
            instrument=order.instrument,
            side=order.side,
            quantity=order.quantity,
            filled_qty=order.quantity,
            avg_fill_price=100.0,
            status=OrderStatus.FILLED,
        )


async def test_live_runner_stat_arb_pod_routes_through_risk_manager(tmp_path: Path) -> None:
    insts, dfs = _build_synthetic_universe(160)
    brk = _StatArbMockBroker()
    watchlist = [WatchlistEntry(broker="bybit", instrument=inst, timeframe="1h") for inst in insts.values()]
    settings = Settings(_env_file=None, execution_sqlite_path=tmp_path / "sa.db")
    db = StateDB(tmp_path / "sa.db")
    await db.initialize()

    pod_b = BetaNeutralStatArbStrategy(
        BetaNeutralStatArbConfig(momentum_lookback_bars=120, beta_lookback_bars=120, top_k=1, bottom_k=1)
    )
    rm = RiskManager(RiskConfig(max_open_positions=4, max_same_direction_positions=2, max_portfolio_leverage=3.0))
    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": brk},
        watchlist=watchlist,
        strategy=_NoOpStrat(),
        risk_manager=rm,
        state_db=db,
        stat_arb_pod=pod_b,
    )
    for sym, df in dfs.items():
        runner._streams["bybit"].seed_bars(insts[sym], "1h", df)

    results = await runner._evaluate_stat_arb_pod()
    assert len(results) == 2
    sides = {r.side for r in results}
    assert sides == {Side.BUY, Side.SELL}
    # Every order logged a RiskManager decision in StateDB
    decisions = await db.get_risk_decisions()
    assert len(decisions) == 2 and all(d["approved"] == 1 for d in decisions)
    await db.close()
