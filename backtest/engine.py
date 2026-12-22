"""Event-driven bar-by-bar backtest simulator with asset-class friction, funding, and CSV export."""

from __future__ import annotations

import csv
from collections import deque
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import (
    OHLCV_COLUMNS,
    AssetClass,
    Bar,
    Instrument,
    OrderBookSnapshot,
    OrderRequest,
    OrderType,
    Position,
    Side,
    TradeTick,
    bars_to_dataframe,
    standardize_ohlcv_df,
)
from risk.manager import RiskManager
from strategy.base import BaseStrategy

_SECONDS_PER_YEAR = 365.25 * 86400.0
_EIGHT_HOURS_SECONDS = 8 * 3600


class BacktestConfig(BaseModel):
    """Simulation and asset-class execution friction parameters."""

    initial_capital: float = Field(default=100_000.0, gt=0.0)
    fill_on_next_open: bool = True
    max_lookback_window: int | None = Field(
        default=None,
        ge=1,
        description="Optional rolling window cap passed to strategy.on_bars for fast long-horizon runs.",
    )

    # Equities: per-share commission + bid-ask slippage bps
    equity_commission_per_share: float = Field(default=0.005, ge=0.0)
    equity_min_commission: float = Field(default=0.0, ge=0.0)
    equity_slippage_bps: float = Field(default=2.0, ge=0.0)

    # Futures: per-contract fee + tick slippage (scaled by contract_multiplier via fill price)
    futures_fee_per_contract: float = Field(default=0.85, ge=0.0)
    futures_slippage_ticks: float = Field(default=1.0, ge=0.0)

    # Bybit Spot & Perps: maker/taker fee tiers (bps) + slippage bps + 8h perp funding rate
    bybit_spot_maker_bps: float = Field(default=10.0, ge=0.0)
    bybit_spot_taker_bps: float = Field(default=10.0, ge=0.0)
    bybit_perp_maker_bps: float = Field(default=2.0, ge=0.0)
    bybit_perp_taker_bps: float = Field(default=5.5, ge=0.0)
    crypto_slippage_bps: float = Field(default=2.0, ge=0.0)
    perp_funding_rate_8h: float = Field(
        default=0.0001,
        description="Approximate 8-hour funding rate (0.0001 = 0.01% per 8h; positive charges longs).",
    )


class TradeRecord(BaseModel):
    """Completed round-trip trade record."""

    symbol: str
    asset_class: AssetClass
    side: Side
    quantity: float
    contract_multiplier: float = 1.0
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    gross_pnl: float
    fees: float
    funding_pnl: float = 0.0
    net_pnl: float
    exit_reason: str = "signal"


class BacktestResult(BaseModel):
    """Aggregated backtest performance summary and trade/equity history."""

    initial_capital: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    win_rate: float
    profit_factor: float
    trade_count: int
    total_fees: float
    total_funding: float = 0.0
    trades: list[TradeRecord] = Field(default_factory=list)
    equity_curve: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def total_trades(self) -> int:
        return self.trade_count

    def summary(self) -> dict[str, Any]:
        """Return a concise dictionary of key performance metrics."""
        return {
            "initial_capital": self.initial_capital,
            "final_equity": round(self.final_equity, 2),
            "total_return_pct": round(self.total_return_pct * 100.0, 4),
            "cagr_pct": round(self.cagr_pct * 100.0, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct * 100.0, 4),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "win_rate_pct": round(self.win_rate * 100.0, 2),
            "profit_factor": round(self.profit_factor, 4),
            "trade_count": self.trade_count,
            "total_fees": round(self.total_fees, 4),
            "total_funding": round(self.total_funding, 4),
        }

    def equity_dataframe(self) -> pd.DataFrame:
        if not self.equity_curve:
            return pd.DataFrame(columns=["timestamp", "equity"])
        df = pd.DataFrame(self.equity_curve)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
        return df

    def export_trade_log_csv(self, path: Path | str) -> Path:
        """Export all completed trades to a CSV file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "symbol",
            "asset_class",
            "side",
            "quantity",
            "contract_multiplier",
            "entry_time",
            "exit_time",
            "entry_price",
            "exit_price",
            "gross_pnl",
            "fees",
            "funding_pnl",
            "net_pnl",
            "exit_reason",
        ]
        with target.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for trade in self.trades:
                writer.writerow(
                    {
                        "symbol": trade.symbol,
                        "asset_class": trade.asset_class.value,
                        "side": trade.side.value,
                        "quantity": trade.quantity,
                        "contract_multiplier": trade.contract_multiplier,
                        "entry_time": trade.entry_time.isoformat(),
                        "exit_time": trade.exit_time.isoformat(),
                        "entry_price": trade.entry_price,
                        "exit_price": trade.exit_price,
                        "gross_pnl": trade.gross_pnl,
                        "fees": trade.fees,
                        "funding_pnl": trade.funding_pnl,
                        "net_pnl": trade.net_pnl,
                        "exit_reason": trade.exit_reason,
                    }
                )
        return target


class BacktestEngine:
    """Event-driven simulator that feeds stored Bars one-by-one and gates orders via RiskManager."""

    def __init__(
        self,
        strategy: BaseStrategy,
        risk_manager: RiskManager,
        config: BacktestConfig | None = None,
    ) -> None:
        self._strategy = strategy
        self._risk = risk_manager
        self._config = config or BacktestConfig()

    def _apply_slippage_and_tick(
        self,
        price: float,
        side: Side,
        instrument: Instrument,
    ) -> float:
        """Apply asset-class-specific adverse slippage and round to valid tick_size."""
        cfg = self._config
        if instrument.asset_class == AssetClass.FUTURE:
            tick_shift = cfg.futures_slippage_ticks * instrument.tick_size
            slipped = price + tick_shift if side == Side.BUY else price - tick_shift
        elif instrument.asset_class == AssetClass.EQUITY:
            mult = cfg.equity_slippage_bps / 10_000.0
            slipped = price * (1.0 + mult) if side == Side.BUY else price * (1.0 - mult)
        else:
            mult = cfg.crypto_slippage_bps / 10_000.0
            slipped = price * (1.0 + mult) if side == Side.BUY else price * (1.0 - mult)
        return instrument.round_price(max(instrument.tick_size, slipped))

    def _calculate_fee(
        self,
        qty: float,
        fill_price: float,
        instrument: Instrument,
        order_type: OrderType = OrderType.MARKET,
    ) -> float:
        """Calculate asset-class-specific trading fee."""
        cfg = self._config
        abs_qty = abs(qty)
        is_maker = order_type == OrderType.LIMIT

        if instrument.asset_class == AssetClass.EQUITY:
            return max(cfg.equity_min_commission, abs_qty * cfg.equity_commission_per_share)

        if instrument.asset_class == AssetClass.FUTURE:
            return abs_qty * cfg.futures_fee_per_contract

        notional = instrument.notional_value(abs_qty, fill_price)
        if instrument.asset_class == AssetClass.CRYPTO_SPOT:
            bps = cfg.bybit_spot_maker_bps if is_maker else cfg.bybit_spot_taker_bps
            return notional * (bps / 10_000.0)

        # CRYPTO_PERP
        bps = cfg.bybit_perp_maker_bps if is_maker else cfg.bybit_perp_taker_bps
        return notional * (bps / 10_000.0)

    @staticmethod
    def _count_8h_funding_events(prev_ts: datetime, curr_ts: datetime) -> int:
        """Count how many UTC 8-hour funding boundaries (00:00, 08:00, 16:00) lie in (prev_ts, curr_ts]."""
        prev_bucket = int(prev_ts.timestamp()) // _EIGHT_HOURS_SECONDS
        curr_bucket = int(curr_ts.timestamp()) // _EIGHT_HOURS_SECONDS
        return max(0, curr_bucket - prev_bucket)

    def run(
        self,
        instrument: Instrument,
        bars: Sequence[Bar] | pd.DataFrame,
        htf_bars: Sequence[Bar] | pd.DataFrame | None = None,
    ) -> BacktestResult:
        """Run an event-driven backtest one bar at a time (no lookahead bias)."""
        df = standardize_ohlcv_df(bars) if isinstance(bars, pd.DataFrame) else bars_to_dataframe(list(bars))
        htf_df: pd.DataFrame | None = None
        if htf_bars is not None:
            htf_df = (
                standardize_ohlcv_df(htf_bars)
                if isinstance(htf_bars, pd.DataFrame)
                else bars_to_dataframe(list(htf_bars))
            )

        entry_tf = self._strategy.timeframes[0]
        trend_tf = self._strategy.timeframes[1] if len(self._strategy.timeframes) > 1 else None

        cash = self._config.initial_capital
        position: Position | None = None
        entry_time: datetime | None = None
        entry_fee: float = 0.0
        position_funding_pnl: float = 0.0
        active_stop: float | None = None
        active_tp: float | None = None
        pending_order: OrderRequest | None = None
        prev_ts: datetime | None = None

        trades: list[TradeRecord] = []
        equity_curve: list[dict[str, Any]] = []
        total_fees = 0.0
        total_funding = 0.0

        def _close_position(
            exit_price_raw: float,
            exit_ts: datetime,
            reason: str,
            order_type: OrderType = OrderType.MARKET,
        ) -> None:
            nonlocal cash, position, entry_time, entry_fee, position_funding_pnl
            nonlocal active_stop, active_tp, total_fees
            if position is None or position.is_flat or entry_time is None:
                return

            exit_side = Side.SELL if position.quantity > 0 else Side.BUY
            fill_price = self._apply_slippage_and_tick(exit_price_raw, exit_side, instrument)
            qty = abs(position.quantity)
            exit_fee = self._calculate_fee(qty, fill_price, instrument, order_type=order_type)
            gross_pnl = instrument.pnl(position.quantity, position.avg_entry_price, fill_price)
            net_pnl = gross_pnl - entry_fee - exit_fee + position_funding_pnl
            cash += gross_pnl - exit_fee
            total_fees += exit_fee

            trades.append(
                TradeRecord(
                    symbol=instrument.symbol,
                    asset_class=instrument.asset_class,
                    side=Side.BUY if position.quantity > 0 else Side.SELL,
                    quantity=qty,
                    contract_multiplier=instrument.contract_multiplier,
                    entry_time=entry_time,
                    exit_time=exit_ts,
                    entry_price=position.avg_entry_price,
                    exit_price=fill_price,
                    gross_pnl=gross_pnl,
                    fees=entry_fee + exit_fee,
                    funding_pnl=position_funding_pnl,
                    net_pnl=net_pnl,
                    exit_reason=reason,
                )
            )
            position = None
            entry_time = None
            entry_fee = 0.0
            position_funding_pnl = 0.0
            active_stop = None
            active_tp = None

        def _execute_order(order: OrderRequest, raw_price: float, ts: datetime) -> None:
            nonlocal cash, position, entry_time, entry_fee, position_funding_pnl
            nonlocal active_stop, active_tp, total_fees
            qty = instrument.round_qty(order.quantity)
            if qty <= 0:
                return

            if order.reduce_only and position is not None and not position.is_flat:
                _close_position(raw_price, ts, reason="signal_exit", order_type=order.order_type)
                return

            if position is not None and not position.is_flat:
                return

            fill_price = self._apply_slippage_and_tick(raw_price, order.side, instrument)
            fee = self._calculate_fee(qty, fill_price, instrument, order_type=order.order_type)
            cash -= fee
            total_fees += fee
            signed_qty = qty if order.side == Side.BUY else -qty
            position = Position(
                instrument=instrument,
                quantity=signed_qty,
                avg_entry_price=fill_price,
                market_price=fill_price,
                unrealized_pnl=0.0,
                updated_at=ts,
            )
            entry_time = ts
            entry_fee = fee
            position_funding_pnl = 0.0
            raw_stop = order.metadata.get("stop_loss")
            raw_tp = order.metadata.get("take_profit")
            active_stop = instrument.round_price(raw_stop) if raw_stop is not None else None
            active_tp = instrument.round_price(raw_tp) if raw_tp is not None else None

        timestamps = [t.to_pydatetime() for t in df["timestamp"]]
        opens = df["open"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        closes = df["close"].to_numpy(dtype=float)
        window = self._config.max_lookback_window

        for i in range(len(df)):
            ts = timestamps[i]
            bar_open = float(opens[i])
            bar_high = float(highs[i])
            bar_low = float(lows[i])
            bar_close = float(closes[i])

            # 1. Execute pending order from previous bar at current bar open
            if pending_order is not None:
                _execute_order(pending_order, bar_open, ts)
                pending_order = None

            # 2. Apply 8-hour funding approximation for open Bybit perpetual positions
            if (
                instrument.asset_class == AssetClass.CRYPTO_PERP
                and position is not None
                and not position.is_flat
                and prev_ts is not None
                and self._config.perp_funding_rate_8h != 0.0
            ):
                funding_events = self._count_8h_funding_events(prev_ts, ts)
                if funding_events > 0:
                    # Positive funding rate charges longs and credits shorts
                    funding_delta = (
                        -position.quantity
                        * bar_close
                        * instrument.contract_multiplier
                        * self._config.perp_funding_rate_8h
                        * funding_events
                    )
                    cash += funding_delta
                    position_funding_pnl += funding_delta
                    total_funding += funding_delta

            # 3. Check intrabar stop-loss / take-profit triggers
            if position is not None and not position.is_flat:
                if position.quantity > 0:
                    if active_stop is not None and bar_low <= active_stop:
                        _close_position(active_stop, ts, reason="stop_loss")
                    elif active_tp is not None and bar_high >= active_tp:
                        _close_position(active_tp, ts, reason="take_profit")
                else:
                    if active_stop is not None and bar_high >= active_stop:
                        _close_position(active_stop, ts, reason="stop_loss")
                    elif active_tp is not None and bar_low <= active_tp:
                        _close_position(active_tp, ts, reason="take_profit")

            # 4. Mark-to-market equity & RiskManager daily drawdown update
            unrealized = 0.0
            if position is not None and not position.is_flat:
                unrealized = position.compute_unrealized_pnl(bar_close)
                position = position.model_copy(
                    update={"market_price": bar_close, "unrealized_pnl": unrealized, "updated_at": ts}
                )
            equity = cash + unrealized
            self._risk.update_equity(equity, now=ts)
            equity_curve.append({"timestamp": ts, "equity": equity})

            # 5. Feed ONLY bars up to index i (copy prevents mutation leaks; future bars invisible)
            start_idx = max(0, i + 1 - window) if window is not None else 0
            bars_by_tf: dict[str, pd.DataFrame] = {entry_tf: df.iloc[start_idx : i + 1].copy()}
            if trend_tf is not None and htf_df is not None:
                bars_by_tf[trend_tf] = htf_df[htf_df["timestamp"] <= df["timestamp"].iloc[i]].copy()

            signal = self._strategy.on_bars(
                instrument=instrument,
                bars_by_tf=bars_by_tf,
                current_position=position,
            )
            prev_ts = ts
            if signal is None:
                continue

            order = self._risk.build_order_from_signal(
                signal,
                equity=equity,
                mark_price=bar_close,
                current_position=position,
            )
            if order is None:
                continue

            open_positions = [position] if position is not None and not position.is_flat else []
            decision = self._risk.evaluate(
                order,
                equity=equity,
                open_positions=open_positions,
                mark_price=bar_close,
                now=ts,
            )
            if not decision.approved or decision.order is None:
                continue

            if self._config.fill_on_next_open:
                pending_order = decision.order
            else:
                _execute_order(decision.order, bar_close, ts)

        # Compute summary performance statistics
        final_equity = equity_curve[-1]["equity"] if equity_curve else self._config.initial_capital
        total_return_pct = (final_equity - self._config.initial_capital) / self._config.initial_capital

        cagr_pct = 0.0
        if len(equity_curve) >= 2 and final_equity > 0:
            elapsed_seconds = (
                equity_curve[-1]["timestamp"] - equity_curve[0]["timestamp"]
            ).total_seconds()
            if elapsed_seconds > 0:
                years = elapsed_seconds / _SECONDS_PER_YEAR
                if years >= 1.0 / 365.25:
                    cagr_pct = float((final_equity / self._config.initial_capital) ** (1.0 / years) - 1.0)
                else:
                    cagr_pct = float(total_return_pct)

        equities = np.array([pt["equity"] for pt in equity_curve], dtype=float)
        if len(equities) > 1:
            peaks = np.maximum.accumulate(equities)
            drawdowns = (peaks - equities) / np.where(peaks > 0, peaks, 1.0)
            max_drawdown_pct = float(np.max(drawdowns))
            returns = np.diff(equities) / np.where(equities[:-1] > 0, equities[:-1], 1.0)
            std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
            sharpe_ratio = float((np.mean(returns) / std) * np.sqrt(252)) if std > 0 else 0.0
        else:
            max_drawdown_pct = 0.0
            sharpe_ratio = 0.0

        wins = [t.net_pnl for t in trades if t.net_pnl > 0]
        losses = [abs(t.net_pnl) for t in trades if t.net_pnl <= 0]
        win_rate = len(wins) / len(trades) if trades else 0.0
        profit_factor = (
            (sum(wins) / sum(losses)) if losses and sum(losses) > 0 else (999.0 if wins else 0.0)
        )

        return BacktestResult(
            initial_capital=self._config.initial_capital,
            final_equity=float(final_equity),
            total_return_pct=float(total_return_pct),
            cagr_pct=float(cagr_pct),
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=sharpe_ratio,
            win_rate=float(win_rate),
            profit_factor=float(profit_factor),
            trade_count=len(trades),
            total_fees=float(total_fees),
            total_funding=float(total_funding),
            trades=trades,
            equity_curve=equity_curve,
        )

    def run_l2_replay(
        self,
        instrument: Instrument,
        snapshots: Sequence[OrderBookSnapshot],
        *,
        ticks: Sequence[TradeTick] | None = None,
        maker_queue_fill_alpha: float = 0.85,
        seed: int = 42,
        eval_interval_seconds: float = 0.0,
    ) -> BacktestResult:
        """Replay chronological L2 ``OrderBookSnapshot`` frames with maker queue-fill probability & funding accruals.

        - Feeds live ``MicrostructureState`` into strategies that expose ``on_microstructure(...)``
          or ``update_microstructure(...)``.
        - Models passive maker fills probabilistically based on resting queue depth vs order size
          and whether subsequent BBO touches/trades through the limit price.
        - Accrues 8-hour perpetual funding rates on open ``CRYPTO_PERP`` positions.
        """
        from data.streams import MicrostructureTracker

        if not snapshots:
            return BacktestResult(
                initial_capital=self._config.initial_capital,
                final_equity=self._config.initial_capital,
                total_return_pct=0.0,
                cagr_pct=0.0,
                max_drawdown_pct=0.0,
                sharpe_ratio=0.0,
                win_rate=0.0,
                profit_factor=0.0,
                trade_count=0,
                total_fees=0.0,
            )

        rng = np.random.default_rng(seed)
        sorted_snaps = sorted(snapshots, key=lambda s: (s.timestamp_utc, s.update_id))
        sorted_ticks = sorted(ticks or [], key=lambda t: t.timestamp_utc)
        tick_idx = 0

        tracker = MicrostructureTracker(instrument.symbol)
        cash = float(self._config.initial_capital)
        pos_qty = 0.0
        pos_entry_price = 0.0
        pos_entry_time = sorted_snaps[0].timestamp_utc
        pos_entry_fee = 0.0
        pos_funding_accrued = 0.0
        total_fees = 0.0
        total_funding = 0.0
        trades: list[TradeRecord] = []
        equity_curve: list[dict[str, Any]] = []
        pending_maker: OrderRequest | None = None
        last_funding_bucket: int | None = None
        last_eval_ts: datetime | None = None
        synth_rows: deque[dict[str, Any]] = deque(maxlen=60)

        for snap in sorted_snaps:
            ts = snap.timestamp_utc
            while tick_idx < len(sorted_ticks) and sorted_ticks[tick_idx].timestamp_utc <= ts:
                tracker.on_trade(sorted_ticks[tick_idx])
                tick_idx += 1
            micro = tracker.on_orderbook(snap, is_stale=False)
            mid = snap.mid_price
            if mid <= 0:
                continue

            # 1. Accrue 8h perpetual funding if crossing an 8h boundary
            if instrument.asset_class == AssetClass.CRYPTO_PERP and pos_qty != 0.0:
                bucket = int(ts.timestamp()) // _EIGHT_HOURS_SECONDS
                if last_funding_bucket is not None and bucket > last_funding_bucket:
                    periods = bucket - last_funding_bucket
                    notional = instrument.notional_value(pos_qty, mid)
                    funding_cash = (-notional if pos_qty > 0 else notional) * self._config.perp_funding_rate_8h * periods
                    cash += funding_cash
                    total_funding += funding_cash
                    pos_funding_accrued += funding_cash
                last_funding_bucket = bucket
            elif pos_qty == 0.0:
                last_funding_bucket = int(ts.timestamp()) // _EIGHT_HOURS_SECONDS

            # 2. Evaluate pending passive maker order against current BBO queue depth
            if pending_maker is not None:
                lmt = pending_maker.limit_price or mid
                touched = (
                    (pending_maker.side == Side.BUY and snap.best_ask <= lmt)
                    or (pending_maker.side == Side.SELL and snap.best_bid >= lmt)
                )
                queue_vol = snap.volume_at_price(pending_maker.side, lmt)
                fill_prob = 1.0 if touched else min(
                    0.95,
                    maker_queue_fill_alpha * (pending_maker.quantity / max(queue_vol + pending_maker.quantity, 1e-9)),
                )
                if touched or float(rng.random()) < fill_prob:
                    fill_px = instrument.round_price(lmt)
                    fee_bps = (
                        self._config.bybit_perp_maker_bps
                        if instrument.asset_class == AssetClass.CRYPTO_PERP
                        else self._config.bybit_spot_maker_bps
                    )
                    fee = instrument.notional_value(pending_maker.quantity, fill_px) * (fee_bps / 10_000.0)
                    cash -= fee
                    total_fees += fee
                    signed_delta = pending_maker.quantity if pending_maker.side == Side.BUY else -pending_maker.quantity
                    if pos_qty == 0.0:
                        pos_qty = signed_delta
                        pos_entry_price = fill_px
                        pos_entry_time = ts
                        pos_entry_fee = fee
                        pos_funding_accrued = 0.0
                    elif (pos_qty > 0 and signed_delta < 0) or (pos_qty < 0 and signed_delta > 0):
                        close_qty = min(abs(pos_qty), abs(signed_delta))
                        signed_close = close_qty if pos_qty > 0 else -close_qty
                        gross_pnl = instrument.pnl(signed_close, pos_entry_price, fill_px)
                        cash += gross_pnl
                        trades.append(
                            TradeRecord(
                                symbol=instrument.symbol,
                                asset_class=instrument.asset_class,
                                side=Side.BUY if pos_qty > 0 else Side.SELL,
                                quantity=close_qty,
                                contract_multiplier=instrument.contract_multiplier,
                                entry_time=pos_entry_time,
                                exit_time=ts,
                                entry_price=pos_entry_price,
                                exit_price=fill_px,
                                gross_pnl=gross_pnl,
                                fees=pos_entry_fee + fee,
                                funding_pnl=pos_funding_accrued,
                                net_pnl=gross_pnl - (pos_entry_fee + fee) + pos_funding_accrued,
                                exit_reason="l2_maker_fill",
                            )
                        )
                        pos_qty = 0.0
                        pos_entry_price = 0.0
                        pos_entry_fee = 0.0
                        pos_funding_accrued = 0.0
                    pending_maker = None

            synth_rows.append(
                {
                    "timestamp": ts,
                    "open": mid,
                    "high": max(mid, snap.best_ask or mid),
                    "low": min(mid, snap.best_bid or mid),
                    "close": mid,
                    "volume": snap.best_bid_size + snap.best_ask_size,
                }
            )
            unrealized = instrument.pnl(pos_qty, pos_entry_price, mid) if pos_qty != 0.0 else 0.0
            equity = cash + unrealized
            equity_curve.append({"timestamp": ts, "equity": equity, "position_qty": pos_qty})

            if len(synth_rows) < 20 or pending_maker is not None:
                continue
            if eval_interval_seconds > 0.0 and last_eval_ts is not None:
                if (ts - last_eval_ts).total_seconds() < eval_interval_seconds:
                    continue
            last_eval_ts = ts

            cur_pos = (
                Position(
                    instrument=instrument,
                    quantity=pos_qty,
                    avg_entry_price=pos_entry_price,
                    market_price=mid,
                    unrealized_pnl=unrealized,
                    updated_at=pos_entry_time,
                )
                if pos_qty != 0.0
                else None
            )
            tf = self._strategy.timeframes[0]
            window_df = pd.DataFrame(list(synth_rows), columns=list(OHLCV_COLUMNS))
            window_df["timestamp"] = pd.to_datetime(window_df["timestamp"], utc=True)
            if hasattr(self._strategy, "on_microstructure"):
                sig = self._strategy.on_microstructure(instrument, micro, {tf: window_df}, cur_pos)
            else:
                if hasattr(self._strategy, "update_microstructure"):
                    self._strategy.update_microstructure(instrument.symbol, micro, mark_price=mid)
                sig = self._strategy.on_bars(instrument, {tf: window_df}, cur_pos)

            if sig is None:
                continue
            order = self._risk.build_order_from_signal(sig, equity=equity, mark_price=mid, current_position=cur_pos)
            if order is None:
                continue
            lmt_px = snap.best_bid if order.side == Side.BUY else snap.best_ask
            order = order.model_copy(update={"order_type": OrderType.LIMIT, "limit_price": instrument.round_price(lmt_px)})
            decision = self._risk.evaluate(
                order,
                equity=equity,
                open_positions=[cur_pos] if cur_pos is not None else [],
                mark_price=mid,
                now=ts,
            )
            if decision.approved and decision.order is not None:
                pending_maker = decision.order

        final_equity = equity_curve[-1]["equity"] if equity_curve else self._config.initial_capital
        total_return_pct = (final_equity - self._config.initial_capital) / self._config.initial_capital
        equities = np.array([pt["equity"] for pt in equity_curve], dtype=float)
        if len(equities) > 1:
            peaks = np.maximum.accumulate(equities)
            max_dd = float(np.max((peaks - equities) / np.where(peaks > 0, peaks, 1.0)))
            rets = np.diff(equities) / np.where(equities[:-1] > 0, equities[:-1], 1.0)
            std = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
            sharpe = float((np.mean(rets) / std) * np.sqrt(252)) if std > 0 else 0.0
        else:
            max_dd = 0.0
            sharpe = 0.0

        wins = [t.net_pnl for t in trades if t.net_pnl > 0]
        losses = [abs(t.net_pnl) for t in trades if t.net_pnl <= 0]
        return BacktestResult(
            initial_capital=self._config.initial_capital,
            final_equity=float(final_equity),
            total_return_pct=float(total_return_pct),
            cagr_pct=float(total_return_pct),
            max_drawdown_pct=max_dd,
            sharpe_ratio=sharpe,
            win_rate=len(wins) / len(trades) if trades else 0.0,
            profit_factor=(sum(wins) / sum(losses)) if losses and sum(losses) > 0 else (999.0 if wins else 0.0),
            trade_count=len(trades),
            total_fees=float(total_fees),
            total_funding=float(total_funding),
            trades=trades,
            equity_curve=equity_curve,
        )
