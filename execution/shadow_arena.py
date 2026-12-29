"""Live Shadow Execution Arena (Stage 3) — Zero-capital live challenger benchmarking.

Evaluates challenger strategies in real time on identical live bars and live L2 order-book
spreads alongside production, tracking realistic fees, stop-loss hits, equity, MaxDD, and
Profit Factor without ever sending real broker orders.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from core.models import Bar, Instrument, MicrostructureState, OrderBookSnapshot, Position, SignalAction, ensure_utc
from execution.bandit_allocator import DiscountedThompsonBandit
from strategy.base import BaseStrategy

logger = logging.getLogger(__name__)


@dataclass
class _ShadowAccount:
    strategy_id: str
    strategy: BaseStrategy
    initial_capital: float = 1_000.0
    cash: float = 1_000.0
    peak_equity: float = 1_000.0
    max_drawdown_pct: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)
    closed_pnls: list[float] = field(default_factory=list)
    total_fees: float = 0.0

    def equity(self, marks: dict[str, float]) -> float:
        upl = 0.0
        for sym, pos in self.positions.items():
            px = marks.get(sym, pos.market_price or pos.avg_entry_price)
            upl += (px - pos.avg_entry_price) * pos.quantity * pos.instrument.contract_multiplier
        return self.cash + upl

    def summary(self, marks: dict[str, float]) -> dict[str, Any]:
        eq = self.equity(marks)
        ret_pct = ((eq - self.initial_capital) / self.initial_capital * 100.0) if self.initial_capital > 0 else 0.0
        wins = [p for p in self.closed_pnls if p > 0]
        losses = [abs(p) for p in self.closed_pnls if p <= 0]
        pf = (sum(wins) / sum(losses)) if losses and sum(losses) > 0 else (9.99 if wins else 0.0)
        wr = (len(wins) / len(self.closed_pnls) * 100.0) if self.closed_pnls else 0.0
        return {
            "strategy_id": self.strategy_id,
            "equity": round(eq, 2),
            "return_pct": round(ret_pct, 2),
            "max_dd_pct": round(self.max_drawdown_pct * 100.0, 2),
            "profit_factor": round(pf, 2),
            "win_rate_pct": round(wr, 1),
            "trades": len(self.closed_pnls),
            "open_positions": len(self.positions),
            "fees": round(self.total_fees, 4),
        }


class ShadowArena:
    """Runs multiple zero-capital shadow challenger strategies on live bars & L2 spreads."""

    def __init__(
        self,
        challengers: list[BaseStrategy],
        *,
        initial_capital: float = 1_000.0,
        fee_bps: float = 2.0,
        slot_equity_pct: float = 0.90,
        max_open_positions: int = 3,
        bandit: DiscountedThompsonBandit | None = None,
    ) -> None:
        self._accounts: dict[str, _ShadowAccount] = {
            s.strategy_id: _ShadowAccount(
                strategy_id=s.strategy_id,
                strategy=s,
                initial_capital=initial_capital,
                cash=initial_capital,
                peak_equity=initial_capital,
            )
            for s in challengers
        }
        self._fee_rate = fee_bps / 10_000.0
        self._taker_stop_fee_rate = 6.5 / 10_000.0
        self._slot_equity_pct = slot_equity_pct
        self._max_open_positions = max_open_positions
        self._latest_marks: dict[str, float] = {}
        self._last_l2_tick_mono: dict[str, float] = {}
        self._bandit: DiscountedThompsonBandit = bandit or DiscountedThompsonBandit(
            [s.strategy_id for s in challengers]
        )
        for s in challengers:
            self._bandit.register_arm(s.strategy_id)

    @property
    def bandit(self) -> DiscountedThompsonBandit:
        return self._bandit

    @property
    def total_closed_trades(self) -> int:
        return sum(len(acc.closed_pnls) for acc in self._accounts.values())

    @property
    def has_activity(self) -> bool:
        return any(acc.closed_pnls or acc.positions for acc in self._accounts.values())

    @property
    def challenger_ids(self) -> list[str]:
        return list(self._accounts.keys())

    def on_bar(
        self,
        *,
        bar: Bar,
        bars_by_tf: dict[str, pd.DataFrame],
        book: OrderBookSnapshot | None = None,
        microstructure: Any | None = None,
    ) -> None:
        """Evaluate every shadow challenger on a newly closed bar (never raises into live loop)."""
        sym = bar.instrument.symbol
        self._latest_marks[sym] = bar.close
        half_spread = ((book.spread_bps / 2.0) / 10_000.0) if (book is not None and book.spread_bps > 0) else 0.0001

        for acc in self._accounts.values():
            try:
                if getattr(acc.strategy, "supports_l2_tick", False):
                    if hasattr(acc.strategy, "seed_symbol_bars"):
                        first_df = next((df for df in bars_by_tf.values() if df is not None and not df.empty), None)
                        if first_df is not None:
                            acc.strategy.seed_symbol_bars(sym, first_df)
                    continue
                if microstructure is not None and hasattr(acc.strategy, "update_microstructure"):
                    acc.strategy.update_microstructure(sym, microstructure, bar.close)
                self._step_account(acc, bar=bar, bars_by_tf=bars_by_tf, half_spread=half_spread)
            except Exception as exc:
                logger.debug("Shadow challenger %s error on %s: %s", acc.strategy_id, sym, exc)

    def on_l2_tick(
        self,
        *,
        instrument: Instrument,
        book: OrderBookSnapshot,
        microstructure: MicrostructureState,
    ) -> None:
        """Evaluate event-driven sub-second L2 shadow challengers with VIP0 maker/taker fee asymmetry."""
        if book.best_bid <= 0.0 or book.best_ask <= 0.0:
            return
        sym = instrument.symbol
        now_m = time.monotonic()
        if (now_m - self._last_l2_tick_mono.get(sym, 0.0)) < 0.95:
            return
        self._last_l2_tick_mono[sym] = now_m
        self._latest_marks[sym] = book.mid_price

        for acc in self._accounts.values():
            if not getattr(acc.strategy, "supports_l2_tick", False):
                continue
            try:
                pos = acc.positions.get(sym)
                if pos is not None and not pos.is_flat:
                    pos.market_price = book.mid_price
                    if hasattr(acc.strategy, "compute_breakeven_stop"):
                        be_sl = acc.strategy.compute_breakeven_stop(pos, book.best_bid, book.best_ask)
                        if be_sl is not None:
                            pos.stop_loss = be_sl

                sig = acc.strategy.on_l2_tick(instrument, book, microstructure, pos)
                if sig is not None:
                    if sig.action in {SignalAction.FLAT, SignalAction.EXIT} and pos is not None:
                        is_maker_exit = bool((sig.metadata or {}).get("maker_exit", False))
                        exit_px = float(sig.entry_price or (book.best_bid if pos.quantity > 0 else book.best_ask))
                        self._close_shadow_pos(
                            acc,
                            sym,
                            exit_px,
                            fee_rate=self._fee_rate if is_maker_exit else self._taker_stop_fee_rate,
                        )
                    elif sig.action in {SignalAction.LONG, SignalAction.SHORT} and pos is None:
                        if len(acc.positions) < self._max_open_positions:
                            eq = max(acc.equity(self._latest_marks), 0.0)
                            fill_px = book.best_bid if sig.action == SignalAction.LONG else book.best_ask
                            sl_px = sig.stop_loss or (fill_px * (0.9925 if sig.action == SignalAction.LONG else 1.0075))
                            sl_dist_pct = max(abs(fill_px - sl_px) / max(fill_px, 1e-9), 0.001)
                            risk_pct = float(sig.target_risk_pct or 0.015)
                            notional = min(eq * self._slot_equity_pct, (eq * risk_pct) / sl_dist_pct)
                            if fill_px > 0 and notional > 0:
                                qty = notional / (fill_px * instrument.contract_multiplier)
                                signed_qty = qty if sig.action == SignalAction.LONG else -qty
                                fee = notional * self._fee_rate
                                acc.cash -= fee
                                acc.total_fees += fee
                                acc.positions[sym] = Position(
                                    instrument=instrument,
                                    quantity=signed_qty,
                                    avg_entry_price=fill_px,
                                    market_price=fill_px,
                                    stop_loss=sl_px,
                                    updated_at=microstructure.timestamp_utc,
                                )
                cur_eq = acc.equity(self._latest_marks)
                if cur_eq > acc.peak_equity:
                    acc.peak_equity = cur_eq
                if acc.peak_equity > 0:
                    dd = max(0.0, (acc.peak_equity - cur_eq) / acc.peak_equity)
                    if dd > acc.max_drawdown_pct:
                        acc.max_drawdown_pct = dd
            except Exception as exc:
                logger.debug("L2 shadow challenger %s error on %s: %s", acc.strategy_id, sym, exc)

    def _close_shadow_pos(
        self,
        acc: _ShadowAccount,
        sym: str,
        exit_px: float,
        *,
        fee_rate: float | None = None,
    ) -> None:
        pos = acc.positions.pop(sym, None)
        if pos is None or pos.is_flat:
            return
        eff_fee = self._fee_rate if fee_rate is None else fee_rate
        gross = (exit_px - pos.avg_entry_price) * pos.quantity * pos.instrument.contract_multiplier
        fee = abs(pos.quantity) * exit_px * pos.instrument.contract_multiplier * eff_fee
        net = gross - fee
        acc.cash += net
        acc.total_fees += fee
        acc.closed_pnls.append(net)
        entry_notional = abs(pos.quantity) * pos.avg_entry_price * pos.instrument.contract_multiplier
        if entry_notional > 1e-8:
            self._bandit.update(acc.strategy_id, net / entry_notional)

    def _step_account(
        self,
        acc: _ShadowAccount,
        *,
        bar: Bar,
        bars_by_tf: dict[str, pd.DataFrame],
        half_spread: float,
    ) -> None:
        sym = bar.instrument.symbol
        pos = acc.positions.get(sym)

        # 1. Check intrabar stop-loss hit first
        if pos is not None and not pos.is_flat and pos.stop_loss is not None:
            if pos.quantity > 0 and bar.low <= pos.stop_loss:
                self._close_shadow_pos(acc, sym, pos.stop_loss)
                pos = None
            elif pos.quantity < 0 and bar.high >= pos.stop_loss:
                self._close_shadow_pos(acc, sym, pos.stop_loss)
                pos = None

        if pos is not None:
            pos.market_price = bar.close

        # 2. Evaluate challenger strategy signal
        sig = acc.strategy.on_bars(bar.instrument, bars_by_tf, pos)
        if sig is not None:
            if sig.action in {SignalAction.FLAT, SignalAction.EXIT} and pos is not None:
                exit_px = bar.close * (1.0 - half_spread if pos.quantity > 0 else 1.0 + half_spread)
                self._close_shadow_pos(acc, sym, exit_px)
            elif sig.action in {SignalAction.LONG, SignalAction.SHORT} and pos is None:
                if len(acc.positions) < self._max_open_positions:
                    eq = max(acc.equity(self._latest_marks), 0.0)
                    fill_px = bar.close * (1.0 + half_spread if sig.action == SignalAction.LONG else 1.0 - half_spread)
                    notional = eq * self._slot_equity_pct
                    if fill_px > 0 and notional > 0:
                        qty = notional / (fill_px * bar.instrument.contract_multiplier)
                        signed_qty = qty if sig.action == SignalAction.LONG else -qty
                        fee = notional * self._fee_rate
                        acc.cash -= fee
                        acc.total_fees += fee
                        acc.positions[sym] = Position(
                            instrument=bar.instrument,
                            quantity=signed_qty,
                            avg_entry_price=fill_px,
                            market_price=fill_px,
                            stop_loss=sig.stop_loss,
                            updated_at=bar.timestamp,
                        )

        # 3. Update peak equity & max drawdown
        cur_eq = acc.equity(self._latest_marks)
        if cur_eq > acc.peak_equity:
            acc.peak_equity = cur_eq
        if acc.peak_equity > 0:
            dd = max(0.0, (acc.peak_equity - cur_eq) / acc.peak_equity)
            if dd > acc.max_drawdown_pct:
                acc.max_drawdown_pct = dd

    def leaderboard(self) -> list[dict[str, Any]]:
        """Return challenger scorecards sorted descending by return_pct."""
        mults = self._bandit.deterministic_multipliers()
        rows: list[dict[str, Any]] = []
        for acc in self._accounts.values():
            row = acc.summary(self._latest_marks)
            row["bandit_mult"] = round(mults.get(acc.strategy_id, 1.0), 2)
            rows.append(row)
        rows.sort(key=lambda r: (r["return_pct"], r["profit_factor"]), reverse=True)
        return rows

    def export_state(self) -> dict[str, Any]:
        """Serialize virtual accounts & open shadow positions for SQLite persistence across restarts."""
        accounts_out: dict[str, Any] = {}
        for sid, acc in self._accounts.items():
            pos_out = {
                sym: {
                    "quantity": pos.quantity,
                    "avg_entry_price": pos.avg_entry_price,
                    "market_price": pos.market_price,
                    "stop_loss": pos.stop_loss,
                    "updated_at": pos.updated_at.isoformat() if pos.updated_at else None,
                }
                for sym, pos in acc.positions.items()
                if not pos.is_flat
            }
            accounts_out[sid] = {
                "initial_capital": acc.initial_capital,
                "cash": round(acc.cash, 6),
                "peak_equity": round(acc.peak_equity, 6),
                "max_drawdown_pct": round(acc.max_drawdown_pct, 6),
                "closed_pnls": [round(x, 6) for x in acc.closed_pnls[-250:]],
                "total_fees": round(acc.total_fees, 6),
                "positions": pos_out,
            }
        return {"marks": {k: round(v, 8) for k, v in self._latest_marks.items()}, "accounts": accounts_out}

    def restore_state(self, payload: dict[str, Any], instruments_by_symbol: dict[str, Instrument]) -> None:
        """Restore virtual shadow accounts and open shadow positions from ``StateDB``."""
        if not isinstance(payload, dict):
            return
        marks = payload.get("marks")
        if isinstance(marks, dict):
            for k, v in marks.items():
                try:
                    self._latest_marks[str(k)] = float(v)
                except (TypeError, ValueError):
                    pass
        accs = payload.get("accounts")
        if not isinstance(accs, dict):
            return
        for sid, raw in accs.items():
            acc = self._accounts.get(str(sid))
            if acc is None or not isinstance(raw, dict):
                continue
            acc.initial_capital = float(raw.get("initial_capital", acc.initial_capital))
            acc.cash = float(raw.get("cash", acc.cash))
            acc.peak_equity = float(raw.get("peak_equity", acc.peak_equity))
            acc.max_drawdown_pct = float(raw.get("max_drawdown_pct", 0.0))
            acc.closed_pnls = [float(x) for x in (raw.get("closed_pnls") or [])]
            acc.total_fees = float(raw.get("total_fees", 0.0))
            acc.positions.clear()
            raw_pos = raw.get("positions")
            if isinstance(raw_pos, dict):
                for sym, pdata in raw_pos.items():
                    inst = instruments_by_symbol.get(str(sym))
                    if inst is None or not isinstance(pdata, dict):
                        continue
                    qty = float(pdata.get("quantity", 0.0))
                    if abs(qty) <= 1e-12:
                        continue
                    ts_raw = pdata.get("updated_at")
                    upd_dt = ensure_utc(str(ts_raw)) if ts_raw else ensure_utc(0)
                    acc.positions[str(sym)] = Position(
                        instrument=inst,
                        quantity=qty,
                        avg_entry_price=float(pdata.get("avg_entry_price", 0.0)),
                        market_price=float(pdata.get("market_price", 0.0)),
                        stop_loss=float(pdata["stop_loss"]) if pdata.get("stop_loss") is not None else None,
                        updated_at=upd_dt,
                    )

    def warm_seed_from_bars(
        self,
        *,
        instruments: dict[str, Instrument],
        ltf_by_symbol: dict[str, pd.DataFrame],
        htf_by_symbol: dict[str, pd.DataFrame | None],
        timeframe: str = "1h",
        replay_bars: int = 36,
    ) -> int:
        """Causally replay the last ``replay_bars`` seeded bars on cold start so ShadowArena & Bandit warm up immediately."""
        if self.has_activity or not ltf_by_symbol:
            return 0
        events: list[tuple[pd.Timestamp, str, int]] = []
        for sym, df in ltf_by_symbol.items():
            if sym not in instruments or df.empty or len(df) < 85:
                continue
            start_i = max(80, len(df) - max(4, int(replay_bars)))
            for idx in range(start_i, len(df)):
                events.append((df["timestamp"].iloc[idx], sym, idx))
        events.sort(key=lambda x: x[0])

        htf_dur = pd.Timedelta(hours=4)
        ltf_dur = pd.Timedelta(hours=1)
        replayed = 0
        for ts, sym, idx in events:
            df = ltf_by_symbol[sym]
            win_ltf = df.iloc[max(0, idx - 180) : idx + 1]
            row = df.iloc[idx]
            inst = instruments[sym]
            bars_map: dict[str, pd.DataFrame] = {timeframe: win_ltf}
            hdf = htf_by_symbol.get(sym)
            if hdf is not None and not hdf.empty:
                causal_h = hdf[(hdf["timestamp"] + htf_dur) <= (ts + ltf_dur)]
                if not causal_h.empty:
                    bars_map["4h"] = causal_h
            bar = Bar(
                timestamp=ts.to_pydatetime(),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
                instrument=inst,
                timeframe=timeframe,
            )
            self.on_bar(bar=bar, bars_by_tf=bars_map)
            replayed += 1
        return replayed
