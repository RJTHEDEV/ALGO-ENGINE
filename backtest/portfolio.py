"""Multi-asset portfolio backtester with shared equity, correlation-aware sizing, and multi-strategy ensembles."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field

from backtest.engine import BacktestConfig, BacktestEngine, BacktestResult, TradeRecord
from core.models import (
    AssetClass,
    Instrument,
    OrderRequest,
    OrderType,
    Position,
    Side,
    Signal,
    SignalAction,
    standardize_ohlcv_df,
)
from risk.manager import RiskManager
from risk.pipeline import OrderSizingPipeline
from strategy.base import BaseStrategy


class EnsembleStrategy(BaseStrategy):
    """Combines multiple uncorrelated ``BaseStrategy`` sleeves via union or consensus voting."""

    def __init__(
        self,
        strategies: list[BaseStrategy],
        *,
        strategy_id: str = "multi_strategy_ensemble",
        min_votes: int = 1,
    ) -> None:
        if not strategies:
            raise ValueError("EnsembleStrategy requires at least one child strategy.")
        self._strategies = strategies
        self._strategy_id = strategy_id
        self._min_votes = max(1, min(min_votes, len(strategies)))
        self._owner_sleeve: dict[str, int] = {}

    @property
    def strategy_id(self) -> str:
        return self._strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        seen: list[str] = []
        for s in self._strategies:
            for tf in s.timeframes:
                if tf not in seen:
                    seen.append(tf)
        return tuple(seen)

    @property
    def lookback_bars(self) -> int:
        return max(s.lookback_bars for s in self._strategies)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        symbol = instrument.symbol
        pos_qty = current_position.quantity if current_position is not None else 0.0

        # Manage exit via the sleeve that opened the position (or first FLAT/EXIT signal)
        if pos_qty != 0.0:
            owner_idx = self._owner_sleeve.get(symbol, 0)
            sig = self._strategies[owner_idx].on_bars(instrument, bars_by_tf, current_position)
            if sig is not None and sig.action in {SignalAction.FLAT, SignalAction.EXIT}:
                self._owner_sleeve.pop(symbol, None)
                return sig.model_copy(update={"strategy_id": self._strategy_id})
            return None

        self._owner_sleeve.pop(symbol, None)
        long_votes: list[tuple[int, Signal]] = []
        short_votes: list[tuple[int, Signal]] = []

        for idx, strat in enumerate(self._strategies):
            sig = strat.on_bars(instrument, bars_by_tf, current_position)
            if sig is None:
                continue
            if sig.action == SignalAction.LONG:
                long_votes.append((idx, sig))
            elif sig.action == SignalAction.SHORT:
                short_votes.append((idx, sig))

        # Conflicting sleeves cancel out; otherwise fire when min_votes reached
        if long_votes and short_votes:
            return None

        if len(long_votes) >= self._min_votes:
            owner_idx, chosen = long_votes[0]
            self._owner_sleeve[symbol] = owner_idx
            return chosen.model_copy(update={"strategy_id": self._strategy_id})

        if len(short_votes) >= self._min_votes:
            owner_idx, chosen = short_votes[0]
            self._owner_sleeve[symbol] = owner_idx
            return chosen.model_copy(update={"strategy_id": self._strategy_id})

        return None


class PortfolioBacktestConfig(BacktestConfig):
    """Multi-asset portfolio simulation config with correlation-aware sizing."""

    correlation_lookback: int = Field(default=48, ge=10)
    max_correlation_threshold: float = Field(default=0.75, gt=0.0, le=1.0)
    correlated_size_scale: float = Field(default=0.5, gt=0.0, le=1.0)


class PortfolioBacktestEngine:
    """Simulates multiple instruments concurrently with shared equity, RiskManager, and correlation scaling."""

    def __init__(
        self,
        strategy: BaseStrategy,
        risk_manager: RiskManager,
        config: PortfolioBacktestConfig | None = None,
    ) -> None:
        self._strategy = strategy
        self._risk = risk_manager
        self._sizing_pipeline = OrderSizingPipeline(risk_manager)
        self._config = config or PortfolioBacktestConfig()
        self._helper = BacktestEngine(strategy, risk_manager, self._config)

    def _correlation_scale(
        self,
        symbol: str,
        side: Side,
        open_positions: dict[str, Position],
        closes_by_symbol: dict[str, np.ndarray],
        idx_map: dict[str, int],
    ) -> float:
        """Scale down size when proposed trade is highly correlated with an existing same-side position."""
        lb = self._config.correlation_lookback
        cur_idx = idx_map[symbol]
        if cur_idx < lb:
            return 1.0
        target_rets = np.diff(np.log(closes_by_symbol[symbol][cur_idx - lb : cur_idx + 1]))
        if np.std(target_rets) <= 1e-12:
            return 1.0

        for other_sym, pos in open_positions.items():
            if other_sym == symbol or pos.is_flat:
                continue
            same_direction = (side == Side.BUY and pos.quantity > 0) or (side == Side.SELL and pos.quantity < 0)
            if not same_direction:
                continue
            o_idx = idx_map.get(other_sym, -1)
            if o_idx < lb:
                continue
            other_rets = np.diff(np.log(closes_by_symbol[other_sym][o_idx - lb : o_idx + 1]))
            if np.std(other_rets) <= 1e-12:
                continue
            corr = float(np.corrcoef(target_rets, other_rets)[0, 1])
            if corr >= self._config.max_correlation_threshold:
                return self._config.correlated_size_scale
        return 1.0

    def run(
        self,
        instruments: dict[str, Instrument],
        bars_by_symbol: dict[str, pd.DataFrame],
        htf_bars_by_symbol: dict[str, pd.DataFrame] | None = None,
    ) -> BacktestResult:
        """Run a synchronized multi-asset portfolio backtest with zero lookahead."""
        entry_tf = self._strategy.timeframes[0]
        trend_tf = self._strategy.timeframes[1] if len(self._strategy.timeframes) > 1 else None
        window = self._config.max_lookback_window

        std_dfs: dict[str, pd.DataFrame] = {
            sym: standardize_ohlcv_df(df) for sym, df in bars_by_symbol.items() if not df.empty
        }
        htf_dfs: dict[str, pd.DataFrame] = (
            {sym: standardize_ohlcv_df(df) for sym, df in htf_bars_by_symbol.items() if not df.empty}
            if htf_bars_by_symbol
            else {}
        )
        if not std_dfs:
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

        # Build unified sorted UTC timeline and per-symbol timestamp->row index lookup
        all_ts_set: set[datetime] = set()
        ts_to_idx: dict[str, dict[datetime, int]] = {}
        closes_arr: dict[str, np.ndarray] = {}
        opens_arr: dict[str, np.ndarray] = {}
        highs_arr: dict[str, np.ndarray] = {}
        lows_arr: dict[str, np.ndarray] = {}

        for sym, df in std_dfs.items():
            ts_list = [t.to_pydatetime() for t in df["timestamp"]]
            all_ts_set.update(ts_list)
            ts_to_idx[sym] = {t: idx for idx, t in enumerate(ts_list)}
            opens_arr[sym] = df["open"].to_numpy(dtype=float)
            highs_arr[sym] = df["high"].to_numpy(dtype=float)
            lows_arr[sym] = df["low"].to_numpy(dtype=float)
            closes_arr[sym] = df["close"].to_numpy(dtype=float)

        timeline = sorted(all_ts_set)
        cash = self._config.initial_capital
        positions: dict[str, Position] = {}
        entry_meta: dict[str, dict[str, Any]] = {}
        pending_orders: dict[str, OrderRequest] = {}
        last_seen_idx: dict[str, int] = {}
        prev_ts: datetime | None = None

        trades: list[TradeRecord] = []
        equity_curve: list[dict[str, Any]] = []
        total_fees = 0.0
        total_funding = 0.0

        def _close(sym: str, raw_price: float, ts: datetime, reason: str) -> None:
            nonlocal cash, total_fees
            pos = positions.pop(sym, None)
            meta = entry_meta.pop(sym, None)
            if pos is None or pos.is_flat or meta is None:
                return
            inst = instruments[sym]
            exit_side = Side.SELL if pos.quantity > 0 else Side.BUY
            fill_price = self._helper._apply_slippage_and_tick(raw_price, exit_side, inst)
            qty = abs(pos.quantity)
            exit_fee = self._helper._calculate_fee(qty, fill_price, inst, order_type=OrderType.MARKET)
            gross_pnl = inst.pnl(pos.quantity, pos.avg_entry_price, fill_price)
            funding_pnl = meta["funding_pnl"]
            net_pnl = gross_pnl - meta["entry_fee"] - exit_fee + funding_pnl
            cash += gross_pnl - exit_fee
            total_fees += exit_fee
            trades.append(
                TradeRecord(
                    symbol=sym,
                    asset_class=inst.asset_class,
                    side=Side.BUY if pos.quantity > 0 else Side.SELL,
                    quantity=qty,
                    contract_multiplier=inst.contract_multiplier,
                    entry_time=meta["entry_time"],
                    exit_time=ts,
                    entry_price=pos.avg_entry_price,
                    exit_price=fill_price,
                    gross_pnl=gross_pnl,
                    fees=meta["entry_fee"] + exit_fee,
                    funding_pnl=funding_pnl,
                    net_pnl=net_pnl,
                    exit_reason=reason,
                )
            )

        for ts in timeline:
            active_symbols = [sym for sym in std_dfs if ts in ts_to_idx[sym]]
            for sym in active_symbols:
                last_seen_idx[sym] = ts_to_idx[sym][ts]

            # 1. Execute pending orders at current bar open
            for sym in list(pending_orders.keys()):
                if sym not in active_symbols:
                    continue
                order = pending_orders.pop(sym)
                inst = instruments[sym]
                idx = last_seen_idx[sym]
                raw_open = float(opens_arr[sym][idx])
                if order.reduce_only and sym in positions:
                    _close(sym, raw_open, ts, "signal_exit")
                elif sym not in positions:
                    qty = inst.round_qty(order.quantity)
                    if qty <= 0:
                        continue
                    fill_price = self._helper._apply_slippage_and_tick(raw_open, order.side, inst)
                    fee = self._helper._calculate_fee(qty, fill_price, inst, order_type=order.order_type)
                    cash -= fee
                    total_fees += fee
                    signed_qty = qty if order.side == Side.BUY else -qty
                    positions[sym] = Position(
                        instrument=inst,
                        quantity=signed_qty,
                        avg_entry_price=fill_price,
                        market_price=fill_price,
                        unrealized_pnl=0.0,
                        updated_at=ts,
                    )
                    raw_stop = order.metadata.get("stop_loss")
                    raw_tp = order.metadata.get("take_profit")
                    entry_meta[sym] = {
                        "entry_time": ts,
                        "entry_fee": fee,
                        "funding_pnl": 0.0,
                        "stop": inst.round_price(raw_stop) if raw_stop is not None else None,
                        "tp": inst.round_price(raw_tp) if raw_tp is not None else None,
                    }

            # 2. Apply 8h perp funding and intrabar SL/TP checks
            for sym in list(positions.keys()):
                if sym not in active_symbols:
                    continue
                inst = instruments[sym]
                idx = last_seen_idx[sym]
                b_high = float(highs_arr[sym][idx])
                b_low = float(lows_arr[sym][idx])
                b_close = float(closes_arr[sym][idx])
                pos = positions[sym]

                if (
                    inst.asset_class == AssetClass.CRYPTO_PERP
                    and prev_ts is not None
                    and self._config.perp_funding_rate_8h != 0.0
                ):
                    events = self._helper._count_8h_funding_events(prev_ts, ts)
                    if events > 0:
                        f_delta = -pos.quantity * b_close * inst.contract_multiplier * self._config.perp_funding_rate_8h * events
                        cash += f_delta
                        entry_meta[sym]["funding_pnl"] += f_delta
                        total_funding += f_delta

                stop = entry_meta[sym]["stop"]
                tp = entry_meta[sym]["tp"]
                if pos.quantity > 0:
                    if stop is not None and b_low <= stop:
                        _close(sym, stop, ts, "stop_loss")
                    elif tp is not None and b_high >= tp:
                        _close(sym, tp, ts, "take_profit")
                else:
                    if stop is not None and b_high >= stop:
                        _close(sym, stop, ts, "stop_loss")
                    elif tp is not None and b_low <= tp:
                        _close(sym, tp, ts, "take_profit")

            # 3. Mark-to-market total portfolio equity
            total_unrealized = 0.0
            for sym, pos in list(positions.items()):
                idx = last_seen_idx[sym]
                mark = float(closes_arr[sym][idx])
                upl = pos.compute_unrealized_pnl(mark)
                positions[sym] = pos.model_copy(update={"market_price": mark, "unrealized_pnl": upl, "updated_at": ts})
                total_unrealized += upl

            equity = cash + total_unrealized
            self._risk.update_equity(equity, now=ts)
            equity_curve.append({"timestamp": ts, "equity": equity})

            # 4. Evaluate strategy for each active symbol on this bar
            for sym in active_symbols:
                inst = instruments[sym]
                idx = last_seen_idx[sym]
                start_i = max(0, idx + 1 - window) if window is not None else 0
                bars_by_tf: dict[str, pd.DataFrame] = {entry_tf: std_dfs[sym].iloc[start_i : idx + 1].copy()}
                if trend_tf is not None and sym in htf_dfs:
                    bars_by_tf[trend_tf] = htf_dfs[sym][htf_dfs[sym]["timestamp"] <= pd.Timestamp(ts)].copy()

                cur_pos = positions.get(sym)
                sig = self._strategy.on_bars(inst, bars_by_tf, cur_pos)
                if sig is None:
                    continue

                mark = float(closes_arr[sym][idx])
                cand_rets_s: pd.Series | None = None
                if sig.action in {SignalAction.LONG, SignalAction.SHORT}:
                    lb_v = min(idx, 72)
                    if lb_v >= 20:
                        win_px = closes_arr[sym][idx - lb_v : idx + 1]
                        cand_rets_s = pd.Series(np.diff(win_px) / np.where(win_px[:-1] > 0, win_px[:-1], 1.0))

                order, decision_pre, _ = self._sizing_pipeline.size_and_evaluate(
                    sig,
                    broker_equity=equity,
                    total_equity=equity,
                    mark_price=mark,
                    current_position=cur_pos,
                    open_positions=list(positions.values()),
                    now=ts,
                    candidate_returns_72h=cand_rets_s,
                )
                if order is None:
                    continue

                # Correlation-aware position sizing for new entries
                if not order.reduce_only and positions:
                    scale = self._correlation_scale(sym, order.side, positions, closes_arr, last_seen_idx)
                    if scale < 1.0:
                        scaled_qty = inst.round_qty(order.quantity * scale)
                        if scaled_qty <= 0:
                            continue
                        order = order.model_copy(update={"quantity": scaled_qty})
                        decision_pre = self._risk.evaluate(
                            order,
                            equity=equity,
                            open_positions=list(positions.values()),
                            mark_price=mark,
                            now=ts,
                        )

                decision = decision_pre
                if decision is not None and decision.approved and decision.order is not None:
                    pending_orders[sym] = decision.order

            prev_ts = ts

        # Summary metrics
        final_equity = equity_curve[-1]["equity"] if equity_curve else self._config.initial_capital
        total_return_pct = (final_equity - self._config.initial_capital) / self._config.initial_capital
        equities = np.array([pt["equity"] for pt in equity_curve], dtype=float)

        cagr_pct = 0.0
        if len(equity_curve) >= 2 and final_equity > 0:
            elapsed = (equity_curve[-1]["timestamp"] - equity_curve[0]["timestamp"]).total_seconds()
            if elapsed > 0:
                years = elapsed / (365.25 * 86400.0)
                cagr_pct = float((final_equity / self._config.initial_capital) ** (1.0 / years) - 1.0) if years >= 1 / 365.25 else total_return_pct

        if len(equities) > 1:
            peaks = np.maximum.accumulate(equities)
            drawdowns = (peaks - equities) / np.where(peaks > 0, peaks, 1.0)
            max_dd = float(np.max(drawdowns))
            rets = np.diff(equities) / np.where(equities[:-1] > 0, equities[:-1], 1.0)
            std = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
            sharpe = float((np.mean(rets) / std) * np.sqrt(252)) if std > 0 else 0.0
        else:
            max_dd, sharpe = 0.0, 0.0

        wins = [t.net_pnl for t in trades if t.net_pnl > 0]
        losses = [abs(t.net_pnl) for t in trades if t.net_pnl <= 0]
        win_rate = len(wins) / len(trades) if trades else 0.0
        pf = (sum(wins) / sum(losses)) if losses and sum(losses) > 0 else (999.0 if wins else 0.0)

        return BacktestResult(
            initial_capital=self._config.initial_capital,
            final_equity=float(final_equity),
            total_return_pct=float(total_return_pct),
            cagr_pct=float(cagr_pct),
            max_drawdown_pct=max_dd,
            sharpe_ratio=sharpe,
            win_rate=float(win_rate),
            profit_factor=float(pf),
            trade_count=len(trades),
            total_fees=float(total_fees),
            total_funding=float(total_funding),
            trades=trades,
            equity_curve=equity_curve,
        )
