"""Cross-sectional market-neutral momentum strategy (Long top-K strongest, Short bottom-K weakest)."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import Instrument, Position, Signal, SignalAction, ensure_utc
from strategy.crypto_algos import compute_atr_series


class CrossSectionalConfig(BaseModel):
    """Configuration for cross-sectional relative-strength Long/Short ranking."""

    strategy_id: str = "cross_sectional_momentum"
    timeframe: str = "1h"
    lookback_bars: int = Field(default=72, ge=12, description="Momentum & vol lookback (72h = 3 days).")
    top_k: int = Field(default=2, ge=1)
    bottom_k: int = Field(default=2, ge=1)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=2.5, gt=0.0)
    target_risk_pct: float = Field(default=0.03, gt=0.0, le=0.25)


class CrossSectionalMomentumStrategy:
    """Market-neutral cross-sectional momentum alpha.

    Ranks all coins in the universe by volatility-adjusted momentum:
        ``score_i = (close_t / close_{t-L} - 1) / std(log_returns_{t-L..t})``
    Emits ``LONG`` for the top-K coins, ``SHORT`` for the bottom-K coins, and ``FLAT``
    for any open position that falls out of the target long/short buckets.
    """

    def __init__(self, config: CrossSectionalConfig | None = None) -> None:
        self._config = config or CrossSectionalConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def config(self) -> CrossSectionalConfig:
        return self._config

    def rank_universe(
        self,
        bars_by_symbol: dict[str, pd.DataFrame],
    ) -> list[tuple[str, float]]:
        """Return ``(symbol, risk_adjusted_momentum_score)`` sorted descending."""
        cfg = self._config
        scored: list[tuple[str, float]] = []
        for sym, df in bars_by_symbol.items():
            if len(df) < cfg.lookback_bars + 2:
                continue
            closes = df["close"].to_numpy(dtype=float)
            window = closes[-cfg.lookback_bars :]
            if window[0] <= 0 or window[-1] <= 0:
                continue
            total_ret = (window[-1] / window[0]) - 1.0
            log_rets = np.diff(np.log(window))
            vol = float(np.std(log_rets, ddof=1)) if len(log_rets) > 1 else 0.0
            if vol <= 1e-12:
                continue
            scored.append((sym, float(total_ret / (vol * np.sqrt(len(log_rets))))))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored

    def generate_rebalance_signals(
        self,
        *,
        instruments: dict[str, Instrument],
        bars_by_symbol: dict[str, pd.DataFrame],
        open_positions: dict[str, Position],
        timestamp: datetime,
    ) -> list[Signal]:
        """Generate synchronized Long/Short/Flat rebalance signals across the universe."""
        cfg = self._config
        ts = ensure_utc(timestamp)
        ranked = self.rank_universe(bars_by_symbol)
        if len(ranked) < cfg.top_k + cfg.bottom_k:
            return []

        long_targets = {sym for sym, _ in ranked[: cfg.top_k]}
        short_targets = {sym for sym, _ in ranked[-cfg.bottom_k :]}
        score_map = dict(ranked)

        signals: list[Signal] = []

        # 1. Exit positions that no longer belong to their target bucket
        for sym, pos in open_positions.items():
            if pos.is_flat or sym not in instruments or sym not in bars_by_symbol:
                continue
            should_exit = (pos.quantity > 0 and sym not in long_targets) or (
                pos.quantity < 0 and sym not in short_targets
            )
            if should_exit:
                close = float(bars_by_symbol[sym]["close"].iloc[-1])
                signals.append(
                    Signal(
                        strategy_id=self.strategy_id,
                        instrument=instruments[sym],
                        action=SignalAction.FLAT,
                        timestamp=ts,
                        entry_price=close,
                        metadata={"reason": "cross_sectional_rank_exit", "score": score_map.get(sym, 0.0)},
                    )
                )

        # 2. Enter new long/short targets that are not already held in that direction
        for sym in sorted(long_targets):
            pos = open_positions.get(sym)
            if pos is not None and pos.quantity > 0:
                continue
            df = bars_by_symbol[sym]
            close = float(df["close"].iloc[-1])
            atr = float(compute_atr_series(df, cfg.atr_period)[-1])
            signals.append(
                Signal(
                    strategy_id=self.strategy_id,
                    instrument=instruments[sym],
                    action=SignalAction.LONG,
                    timestamp=ts,
                    target_risk_pct=cfg.target_risk_pct,
                    entry_price=close,
                    stop_loss_price=max(1e-8, close - atr * cfg.atr_stop_multiplier),
                    metadata={"rank_bucket": "top", "score": score_map[sym]},
                )
            )

        for sym in sorted(short_targets):
            pos = open_positions.get(sym)
            if pos is not None and pos.quantity < 0:
                continue
            df = bars_by_symbol[sym]
            close = float(df["close"].iloc[-1])
            atr = float(compute_atr_series(df, cfg.atr_period)[-1])
            signals.append(
                Signal(
                    strategy_id=self.strategy_id,
                    instrument=instruments[sym],
                    action=SignalAction.SHORT,
                    timestamp=ts,
                    target_risk_pct=cfg.target_risk_pct,
                    entry_price=close,
                    stop_loss_price=close + atr * cfg.atr_stop_multiplier,
                    metadata={"rank_bucket": "bottom", "score": score_map[sym]},
                )
            )

        return signals
