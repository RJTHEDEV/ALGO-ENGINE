"""Unit & integration tests for all 5 Quant Upgrades:
1. Passive PostOnly MakerOrderExecutor
2. WalkForwardValidator (OOS rolling validation)
3. CrossSectionalMomentumStrategy & BybitSentimentClient
4. Multi-asset PortfolioBacktestEngine & EnsembleStrategy
5. Live TelemetryAnalyzer
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backtest.engine import BacktestConfig
from backtest.portfolio import EnsembleStrategy, PortfolioBacktestConfig, PortfolioBacktestEngine
from backtest.walk_forward import WalkForwardConfig, WalkForwardValidator
from config.settings import Settings
from core.models import (
    AssetClass,
    Instrument,
    OrderRequest,
    OrderResult,
    OrderStatus,
    OrderType,
    Position,
    Side,
    Signal,
    SignalAction,
    TimeInForce,
)
from data.sentiment import BybitSentimentClient
from execution.maker_executor import MakerExecutionConfig, MakerOrderExecutor
from execution.state_db import StateDB
from execution.telemetry import TelemetryAnalyzer
from risk.manager import RiskConfig, RiskDecision, RiskManager
from strategy.cross_sectional import CrossSectionalConfig, CrossSectionalMomentumStrategy
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.crypto_research import KeltnerSqueezeConfig, KeltnerSqueezeStrategy
from strategy.mtf_trend_breakout import MTFTrendBreakoutConfig, MTFTrendBreakoutStrategy


# ---------------------------------------------------------------------------
# Step 1: Passive PostOnly MakerOrderExecutor
# ---------------------------------------------------------------------------


class _MockMakerBroker:
    def __init__(self, *, fill_on_poll: bool = True) -> None:
        self.fill_on_poll = fill_on_poll
        self.placed: list[OrderRequest] = []
        self.cancelled: list[str] = []

    async def get_best_bid_ask(self, instrument: Instrument) -> tuple[float, float]:
        return 100.00, 100.10

    async def place_order(self, order: OrderRequest) -> OrderResult:
        self.placed.append(order)
        status = OrderStatus.FILLED if order.order_type == OrderType.MARKET else OrderStatus.SUBMITTED
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=f"ORD-{len(self.placed)}",
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            limit_price=order.limit_price,
            status=status,
            filled_qty=order.quantity if status == OrderStatus.FILLED else 0.0,
            avg_fill_price=order.limit_price or 100.10,
        )

    async def get_order_status(self, broker_order_id: str, instrument: Instrument) -> OrderResult:
        req = self.placed[0]
        return OrderResult(
            client_order_id=req.client_order_id,
            broker_order_id=broker_order_id,
            instrument=instrument,
            side=req.side,
            order_type=req.order_type,
            quantity=req.quantity,
            limit_price=req.limit_price,
            status=OrderStatus.FILLED if self.fill_on_poll else OrderStatus.SUBMITTED,
            filled_qty=req.quantity if self.fill_on_poll else 0.0,
            avg_fill_price=req.limit_price or 100.0,
        )

    async def cancel_order(self, broker_order_id: str, instrument: Instrument) -> bool:
        self.cancelled.append(broker_order_id)
        return True


async def test_maker_executor_posts_post_only_limit_at_best_bid_and_fills() -> None:
    broker = _MockMakerBroker(fill_on_poll=True)
    executor = MakerOrderExecutor(MakerExecutionConfig(timeout_seconds=0.05, poll_interval_seconds=0.01))
    inst = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
    req = OrderRequest(instrument=inst, side=Side.BUY, quantity=1.0, order_type=OrderType.MARKET)

    res = await executor.execute(broker, req)
    assert res.status == OrderStatus.FILLED
    assert broker.placed[0].order_type == OrderType.LIMIT
    assert broker.placed[0].time_in_force == TimeInForce.POST_ONLY
    assert broker.placed[0].limit_price == 100.00


async def test_maker_executor_cancels_and_falls_back_to_market_on_reduce_only_exit() -> None:
    broker = _MockMakerBroker(fill_on_poll=False)
    executor = MakerOrderExecutor(
        MakerExecutionConfig(
            timeout_seconds=0.03,
            poll_interval_seconds=0.01,
            fallback_to_market_on_exit=True,
            fallback_to_market_on_entry=False,
        )
    )
    inst = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
    exit_req = OrderRequest(instrument=inst, side=Side.SELL, quantity=1.0, reduce_only=True)

    res = await executor.execute(broker, exit_req)
    assert len(broker.cancelled) == 1
    assert len(broker.placed) == 2
    assert broker.placed[0].time_in_force == TimeInForce.POST_ONLY
    assert broker.placed[0].limit_price == 100.10
    assert broker.placed[1].order_type == OrderType.MARKET
    assert res.status == OrderStatus.FILLED


# ---------------------------------------------------------------------------
# Step 2: Walk-Forward OOS Validator
# ---------------------------------------------------------------------------


def test_walk_forward_validator_runs_multiple_oos_folds() -> None:
    n = 260
    ts = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    closes = 100.0 + np.cumsum(np.sin(np.linspace(0, 12, n)) * 0.8 + 0.1)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": closes - 0.1,
            "high": closes + 0.3,
            "low": closes - 0.3,
            "close": closes,
            "volume": np.full(n, 1000.0),
        }
    )
    inst = Instrument(symbol="XRPUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
    wf = WalkForwardValidator(WalkForwardConfig(train_bars=120, test_bars=60, objective="sharpe"))
    result = wf.run(
        instrument=inst,
        bars=df,
        strategy_factory=lambda p: MTFTrendBreakoutStrategy(
            MTFTrendBreakoutConfig(
                entry_timeframe="1h",
                trend_timeframe="4h",
                trend_ema_fast=4,
                trend_ema_slow=10,
                breakout_lookback=p["lb"],
                exit_lookback=5,
                atr_period=10,
            )
        ),
        param_grid=[{"lb": 10}, {"lb": 15}],
        risk_config=RiskConfig(duplicate_order_window_seconds=0),
        backtest_config=BacktestConfig(initial_capital=1000.0, max_lookback_window=100),
    )
    assert len(result.folds) == 2
    assert result.folds[0].test_start >= result.folds[0].train_end
    assert "combined_oos_return_pct" in result.summary()


# ---------------------------------------------------------------------------
# Step 3: Cross-Sectional Momentum & Funding/OI Sentiment
# ---------------------------------------------------------------------------


def test_cross_sectional_momentum_ranks_long_top_k_and_short_bottom_k() -> None:
    ts = pd.date_range("2026-01-01", periods=80, freq="1h", tz="UTC")
    def _mk(drift: float) -> pd.DataFrame:
        c = 100.0 * np.exp(np.cumsum(np.full(80, drift) + np.sin(np.arange(80)) * 0.002))
        return pd.DataFrame({"timestamp": ts, "open": c, "high": c * 1.005, "low": c * 0.995, "close": c, "volume": np.full(80, 100.0)})

    bars = {"WIN1": _mk(0.01), "WIN2": _mk(0.006), "MID": _mk(0.0), "LOSE1": _mk(-0.008), "LOSE2": _mk(-0.012)}
    insts = {
        sym: Instrument(symbol=sym, exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
        for sym in bars
    }
    strat = CrossSectionalMomentumStrategy(CrossSectionalConfig(lookback_bars=48, top_k=2, bottom_k=2))
    signals = strat.generate_rebalance_signals(
        instruments=insts,
        bars_by_symbol=bars,
        open_positions={},
        timestamp=ts[-1].to_pydatetime(),
    )
    actions = {s.instrument.symbol: s.action for s in signals}
    assert actions["WIN1"] == SignalAction.LONG
    assert actions["WIN2"] == SignalAction.LONG
    assert actions["LOSE1"] == SignalAction.SHORT
    assert actions["LOSE2"] == SignalAction.SHORT
    assert "MID" not in actions


async def test_bybit_sentiment_client_detects_crowded_funding_and_scales_size() -> None:
    class _MockHTTP:
        def get_tickers(self, **kwargs: Any) -> dict[str, Any]:
            return {"result": {"list": [{"fundingRate": "0.0008", "openInterest": "120000"}]}}

        def get_open_interest(self, **kwargs: Any) -> dict[str, Any]:
            return {"result": {"list": [{"openInterest": "120000"}, {"openInterest": "100000"}]}}

    client = BybitSentimentClient(Settings(_env_file=None), http_client=_MockHTTP())
    inst = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    snap = await client.fetch_sentiment(inst)

    assert snap.regime == "crowded_long"
    assert snap.oi_change_pct == pytest.approx(0.20)
    assert snap.size_multiplier(Side.BUY) == 0.50
    assert snap.size_multiplier(Side.SELL) == 1.15


# ---------------------------------------------------------------------------
# Step 4: Multi-Asset Portfolio Backtester & EnsembleStrategy
# ---------------------------------------------------------------------------


def test_portfolio_backtester_and_ensemble_with_correlation_scaling() -> None:
    n = 160
    ts = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    trend = 100.0 + np.linspace(0, 30, n) + np.sin(np.linspace(0, 12, n)) * 0.5
    df_a = pd.DataFrame({"timestamp": ts, "open": trend - 0.05, "high": trend + 0.15, "low": trend - 0.15, "close": trend, "volume": np.full(n, 500.0)})
    df_b = pd.DataFrame({"timestamp": ts, "open": trend * 2 - 0.1, "high": trend * 2 + 0.3, "low": trend * 2 - 0.3, "close": trend * 2, "volume": np.full(n, 500.0)})

    inst_a = Instrument(symbol="COINA", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
    inst_b = Instrument(symbol="COINB", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)

    ensemble = EnsembleStrategy(
        [
            MTFTrendBreakoutStrategy(MTFTrendBreakoutConfig(entry_timeframe="1h", trend_timeframe="4h", trend_ema_fast=4, trend_ema_slow=10, breakout_lookback=10, exit_lookback=5)),
            SupertrendADXStrategy(SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_period=8, adx_period=8, adx_threshold=15.0)),
            KeltnerSqueezeStrategy(KeltnerSqueezeConfig(entry_timeframe="1h", trend_timeframe="4h", period=12)),
        ]
    )
    rm = RiskManager(RiskConfig(max_open_positions=2, max_position_notional_usd=500.0, duplicate_order_window_seconds=0))
    cfg = PortfolioBacktestConfig(initial_capital=1000.0, max_lookback_window=100, correlated_size_scale=0.5)
    res = PortfolioBacktestEngine(ensemble, rm, cfg).run(
        instruments={"COINA": inst_a, "COINB": inst_b},
        bars_by_symbol={"COINA": df_a, "COINB": df_b},
    )
    assert len(res.equity_curve) == n
    assert res.final_equity > 0


# ---------------------------------------------------------------------------
# Step 5: Live Telemetry & Implementation Shortfall
# ---------------------------------------------------------------------------


async def test_telemetry_analyzer_computes_slippage_rejections_and_uptime(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "telemetry.db")
    await db.initialize()
    inst = Instrument(symbol="XRPUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)

    now = datetime.now(timezone.utc)
    sig = Signal(strategy_id="mtf", instrument=inst, action=SignalAction.LONG, entry_price=1.0000, timestamp=now)
    await db.log_signal(sig)

    req = OrderRequest(instrument=inst, side=Side.BUY, quantity=10.0, timestamp=now)
    await db.log_risk_decision(order=req, decision=RiskDecision(approved=True, reason="APPROVED", order=req), equity=20.0)
    await db.log_risk_decision(order=req, decision=RiskDecision(approved=False, reason="MAX_OPEN_POSITIONS: 3 >= 3"), equity=20.0)

    fill_res = OrderResult(
        client_order_id=req.client_order_id,
        broker_order_id="B1",
        instrument=inst,
        side=Side.BUY,
        quantity=10.0,
        status=OrderStatus.FILLED,
        filled_qty=10.0,
        avg_fill_price=1.0005,  # +5.0 bps adverse slippage on BUY
        commission=0.0055,
        timestamp=now,
    )
    await db.log_order_update(broker="bybit", order=req, result=fill_res)
    await db.log_fill(broker="bybit", result=fill_res)
    await db.log_heartbeat(component="LiveRunner", broker="bybit", status="OK", equity=20.0, open_positions=1, timestamp=now - timedelta(minutes=5))
    await db.log_heartbeat(component="LiveRunner", broker="bybit", status="OK", equity=20.5, open_positions=1, timestamp=now)

    report = await TelemetryAnalyzer(tmp_path / "telemetry.db").generate_report(window_hours=24)
    assert report.total_signals == 1
    assert report.approved_decisions == 1
    assert report.rejected_decisions == 1
    assert report.rejection_breakdown == {"MAX_OPEN_POSITIONS": 1}
    assert report.avg_slippage_bps == pytest.approx(5.0, abs=0.01)
    assert report.equity_change_pct == pytest.approx(2.5, abs=0.01)
    assert report.uptime_pct == 100.0
    assert "Algo-Engine Live Telemetry Digest" in report.format_text()


# ---------------------------------------------------------------------------
# Set-and-Forget Upgrades: Auto-Compounding, Server-Side SL/TP, StateDB KV
# ---------------------------------------------------------------------------


def test_percentage_auto_compounding_scales_position_size_with_equity() -> None:
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.05,
            max_position_equity_pct=0.90,
            max_position_notional_usd=10_000.0,
            max_portfolio_leverage=3.0,
        )
    )
    sol = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)

    # At $20 equity -> 90% = $18 cap -> 0.3 SOL at $50 ($15 notional)
    assert rm.effective_max_position_notional(20.0) == pytest.approx(18.0)
    qty_20 = rm.calculate_position_size(equity=20.0, entry_price=50.0, stop_loss=49.0, instrument=sol)
    assert qty_20 == pytest.approx(0.3)

    # At $200 equity -> 90% = $180 cap -> 3.6 SOL at $50 ($180 notional, 10x larger automatically!)
    assert rm.effective_max_position_notional(200.0) == pytest.approx(180.0)
    qty_200 = rm.calculate_position_size(equity=200.0, entry_price=50.0, stop_loss=49.0, instrument=sol)
    assert qty_200 == pytest.approx(3.6)

    # At $50,000 equity -> capped by hard $10,000 ceiling
    assert rm.effective_max_position_notional(50_000.0) == pytest.approx(10_000.0)


async def test_bybit_adapter_attaches_server_side_stop_loss_and_take_profit() -> None:
    from brokers.bybit_adapter import BybitAdapter

    class _SLTPMockHTTP:
        def __init__(self) -> None:
            self.placed: list[dict[str, Any]] = []

        def get_instruments_info(self, category: str, symbol: str) -> dict[str, Any]:
            return {
                "retCode": 0,
                "result": {"list": [{"priceFilter": {"tickSize": "0.01"}, "lotSizeFilter": {"qtyStep": "0.1", "minOrderQty": "0.1"}}]},
            }

        def place_order(self, **kwargs: Any) -> dict[str, Any]:
            self.placed.append(kwargs)
            return {"retCode": 0, "result": {"orderId": "SLTP-1"}}

    http = _SLTPMockHTTP()
    adapter = BybitAdapter(Settings(_env_file=None), http_client=http)
    sol = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)

    entry = OrderRequest(instrument=sol, side=Side.BUY, quantity=0.3, stop_loss=48.123, take_profit=54.987)
    await adapter.place_order(entry)
    assert http.placed[0]["stopLoss"] == "48.12"
    assert http.placed[0]["takeProfit"] == "54.99"
    assert http.placed[0]["tpslMode"] == "Full"
    assert http.placed[0]["slOrderType"] == "Market"

    # Reduce-only exit must NOT attach stopLoss/takeProfit
    exit_ord = OrderRequest(instrument=sol, side=Side.SELL, quantity=0.3, reduce_only=True, stop_loss=48.12)
    await adapter.place_order(exit_ord)
    assert "stopLoss" not in http.placed[1]
    assert http.placed[1]["reduceOnly"] is True


async def test_state_db_kv_persistence_roundtrip(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "kv.db")
    await db.initialize()
    assert await db.load_state("trailing_stops", default={}) == {}
    await db.save_state("trailing_stops", {"SOLUSDT": 51.25, "XRPUSDT": 0.71})
    assert await db.load_state("trailing_stops") == {"SOLUSDT": 51.25, "XRPUSDT": 0.71}
