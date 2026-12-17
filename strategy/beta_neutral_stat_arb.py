"""Beta-Neutral Cross-Sectional Statistical Arbitrage Pod (Stage 2 — Pod B).

Architecture:
- Strictly decoupled from brokers/ and execution/ (lives in strategy/).
- Isolates coin-specific idiosyncratic alpha by stripping out rolling market beta:
    ``r_mkt_t = mean_i(r_{i,t})``
    ``beta_i  = Cov(r_i, r_mkt) / Var(r_mkt)``
    ``eps_i   = r_i - beta_i * r_mkt``
- Ranks the universe by a composite cross-sectional factor (z-scored):
    * Medium-term risk-adjusted residual momentum (72h–168h) — captures persistent idiosyncratic leaders/laggards.
    * Short-term blow-off/exhaustion dampener (12h residual z-score) — avoids chasing vertical spikes.
- Beta-matched sizing: scales each Long/Short leg inversely to ``clamp(beta_i, 0.5, 2.0)`` so
  ``sum(notional_long * beta_i) ≈ sum(notional_short * beta_j)`` (``net_beta ≈ 0``).
- Rank hysteresis buffer: enters top-K / bottom-K, holds until rank exits ``top_k + hysteresis``
  to slash turnover and exchange fees.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import Instrument, Position, Signal, SignalAction, ensure_utc
from strategy.crypto_algos import compute_atr_series


class BetaNeutralStatArbConfig(BaseModel):
    """Configuration for the Beta-Neutral Cross-Sectional Stat-Arb Pod (Pod B)."""

    strategy_id: str = "beta_neutral_stat_arb"
    timeframe: str = "1h"
    momentum_lookback_bars: int = Field(default=120, ge=24, description="Residual momentum lookback (120h = 5 days).")
    short_reversion_bars: int = Field(default=12, ge=3, description="Short-term overextension dampener window.")
    beta_lookback_bars: int = Field(default=120, ge=24, description="Rolling market-beta estimation window.")
    reversion_penalty_weight: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Penalty weight on 12h residual z-score to avoid chasing blow-off spikes.",
    )
    top_k: int = Field(default=2, ge=1)
    bottom_k: int = Field(default=2, ge=1)
    rank_hysteresis: int = Field(
        default=3,
        ge=0,
        description="Hold open long/short positions until rank falls outside top_k + hysteresis (reduces churn).",
    )
    rebalance_hours: int = Field(default=12, ge=1, description="Minimum hours between cross-sectional rebalances.")
    min_dispersion_z: float = Field(
        default=0.75,
        ge=0.0,
        description="Minimum cross-sectional top-minus-bottom factor z-spread required to open new legs.",
    )
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=3.0, gt=0.0)
    target_risk_pct: float = Field(default=0.025, gt=0.0, le=0.25)


@dataclass(frozen=True, slots=True)
class RankedAsset:
    """Single cross-sectionally scored & beta-estimated asset."""

    symbol: str
    composite_z: float
    residual_mom_z: float
    short_rev_z: float
    beta: float
    ann_vol: float


class BetaNeutralStatArbStrategy:
    """Market-neutral Long/Short dispersion pod pairing idiosyncratic leaders against laggards."""

    def __init__(self, config: BetaNeutralStatArbConfig | None = None) -> None:
        self._config = config or BetaNeutralStatArbConfig()
        self._last_rebalance: datetime | None = None

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def config(self) -> BetaNeutralStatArbConfig:
        return self._config

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.timeframe,)

    @property
    def lookback_bars(self) -> int:
        return max(self._config.momentum_lookback_bars, self._config.beta_lookback_bars) + 5

    def should_rebalance(self, now: datetime) -> bool:
        ts = ensure_utc(now)
        if self._last_rebalance is None:
            return True
        return (ts - self._last_rebalance) >= timedelta(hours=self._config.rebalance_hours)

    def rank_universe(self, bars_by_symbol: dict[str, pd.DataFrame]) -> list[RankedAsset]:
        """Compute rolling market beta, residual momentum, and composite z-scores across the universe."""
        cfg = self._config
        min_len = max(cfg.momentum_lookback_bars, cfg.beta_lookback_bars) + 2

        # Extract aligned trailing log-return matrix across eligible symbols
        ret_cols: dict[str, np.ndarray] = {}
        for sym, df in bars_by_symbol.items():
            if len(df) < min_len:
                continue
            closes = df["close"].to_numpy(dtype=float)[-min_len:]
            if np.any(closes <= 0) or not np.all(np.isfinite(closes)):
                continue
            ret_cols[sym] = np.diff(np.log(closes))

        if len(ret_cols) < cfg.top_k + cfg.bottom_k:
            return []

        symbols = sorted(ret_cols.keys())
        mat = np.vstack([ret_cols[s] for s in symbols])  # shape: (N, T)
        mkt_ret = np.mean(mat, axis=0)
        mkt_var = float(np.var(mkt_ret[-cfg.beta_lookback_bars :], ddof=1))

        raw_mom: list[float] = []
        raw_short: list[float] = []
        betas: list[float] = []
        ann_vols: list[float] = []

        for row in mat:
            r_beta_win = row[-cfg.beta_lookback_bars :]
            m_beta_win = mkt_ret[-cfg.beta_lookback_bars :]
            if mkt_var > 1e-12:
                cov = float(np.cov(r_beta_win, m_beta_win, ddof=1)[0, 1])
                beta = float(np.clip(cov / mkt_var, 0.40, 2.20))
            else:
                beta = 1.0

            # Idiosyncratic residual return series: eps_t = r_t - beta * r_mkt_t
            eps = row - beta * mkt_ret
            eps_mom_win = eps[-cfg.momentum_lookback_bars :]
            eps_vol = float(np.std(eps_mom_win, ddof=1))
            mom_score = float(np.sum(eps_mom_win) / (eps_vol * np.sqrt(len(eps_mom_win)))) if eps_vol > 1e-12 else 0.0

            short_win = eps[-cfg.short_reversion_bars :]
            short_score = float(np.sum(short_win) / (eps_vol * np.sqrt(len(short_win)))) if eps_vol > 1e-12 else 0.0

            ann_vol = float(np.std(r_beta_win, ddof=1) * np.sqrt(8760.0))
            raw_mom.append(mom_score)
            raw_short.append(short_score)
            betas.append(beta)
            ann_vols.append(ann_vol)

        mom_arr = np.array(raw_mom, dtype=float)
        short_arr = np.array(raw_short, dtype=float)

        mom_std = float(np.std(mom_arr, ddof=1))
        short_std = float(np.std(short_arr, ddof=1))
        mom_z = (mom_arr - float(np.mean(mom_arr))) / mom_std if mom_std > 1e-12 else np.zeros_like(mom_arr)
        short_z = (short_arr - float(np.mean(short_arr))) / short_std if short_std > 1e-12 else np.zeros_like(short_arr)

        # Composite score: persistent residual momentum minus short-term blow-off spike penalty
        comp_arr = mom_z - cfg.reversion_penalty_weight * short_z
        comp_std = float(np.std(comp_arr, ddof=1))
        comp_z = (comp_arr - float(np.mean(comp_arr))) / comp_std if comp_std > 1e-12 else np.zeros_like(comp_arr)

        ranked = [
            RankedAsset(
                symbol=symbols[i],
                composite_z=round(float(comp_z[i]), 4),
                residual_mom_z=round(float(mom_z[i]), 4),
                short_rev_z=round(float(short_z[i]), 4),
                beta=round(float(betas[i]), 3),
                ann_vol=round(float(ann_vols[i]), 4),
            )
            for i in range(len(symbols))
        ]
        ranked.sort(key=lambda a: a.composite_z, reverse=True)
        return ranked

    def generate_rebalance_signals(
        self,
        *,
        instruments: dict[str, Instrument],
        bars_by_symbol: dict[str, pd.DataFrame],
        open_positions: dict[str, Position],
        timestamp: datetime,
        force: bool = False,
    ) -> list[Signal]:
        """Generate beta-neutral Long/Short/Flat rebalance signals across the universe."""
        cfg = self._config
        ts = ensure_utc(timestamp)
        if not force and not self.should_rebalance(ts):
            return []

        ranked = self.rank_universe(bars_by_symbol)
        if len(ranked) < cfg.top_k + cfg.bottom_k:
            return []

        self._last_rebalance = ts
        rank_by_sym = {a.symbol: idx for idx, a in enumerate(ranked)}
        asset_by_sym = {a.symbol: a for a in ranked}
        n = len(ranked)

        enter_longs = {a.symbol for a in ranked[: cfg.top_k]}
        keep_longs = {a.symbol for a in ranked[: min(n, cfg.top_k + cfg.rank_hysteresis)]}
        enter_shorts = {a.symbol for a in ranked[-cfg.bottom_k :]}
        keep_shorts = {a.symbol for a in ranked[max(0, n - cfg.bottom_k - cfg.rank_hysteresis) :]}

        signals: list[Signal] = []

        # 1. Exit positions that fell outside the hysteresis keep band
        active_longs: set[str] = set()
        active_shorts: set[str] = set()
        for sym, pos in open_positions.items():
            if pos.is_flat or sym not in instruments or sym not in bars_by_symbol:
                continue
            if pos.quantity > 0:
                if sym not in keep_longs:
                    close = float(bars_by_symbol[sym]["close"].iloc[-1])
                    signals.append(
                        Signal(
                            strategy_id=self.strategy_id,
                            instrument=instruments[sym],
                            action=SignalAction.FLAT,
                            timestamp=ts,
                            entry_price=close,
                            metadata={
                                "reason": "stat_arb_rank_exit_long",
                                "rank": rank_by_sym.get(sym, -1),
                                "sleeve": "beta_neutral_stat_arb",
                            },
                        )
                    )
                else:
                    active_longs.add(sym)
            elif pos.quantity < 0:
                if sym not in keep_shorts:
                    close = float(bars_by_symbol[sym]["close"].iloc[-1])
                    signals.append(
                        Signal(
                            strategy_id=self.strategy_id,
                            instrument=instruments[sym],
                            action=SignalAction.FLAT,
                            timestamp=ts,
                            entry_price=close,
                            metadata={
                                "reason": "stat_arb_rank_exit_short",
                                "rank": rank_by_sym.get(sym, -1),
                                "sleeve": "beta_neutral_stat_arb",
                            },
                        )
                    )
                else:
                    active_shorts.add(sym)

        # Require meaningful cross-sectional dispersion before opening fresh paired legs
        top_z = float(np.mean([a.composite_z for a in ranked[: cfg.top_k]]))
        bot_z = float(np.mean([a.composite_z for a in ranked[-cfg.bottom_k :]]))
        if (top_z - bot_z) < cfg.min_dispersion_z:
            return signals

        # 2. Fill open Long slots up to top_k (beta-matched risk sizing: inverse beta)
        long_candidates = [a for a in ranked[: cfg.top_k] if a.symbol not in active_longs and a.symbol in instruments]
        short_candidates = [a for a in reversed(ranked[-cfg.bottom_k :]) if a.symbol not in active_shorts and a.symbol in instruments]

        long_slots = max(0, cfg.top_k - len(active_longs))
        short_slots = max(0, cfg.bottom_k - len(active_shorts))

        # Compute beta-neutralizing scale so high-beta legs get smaller notional and low-beta legs get larger notional
        def _beta_adjusted_risk(beta: float) -> float:
            inv_beta = float(np.clip(1.0 / max(beta, 0.5), 0.55, 1.45))
            return round(min(0.25, cfg.target_risk_pct * inv_beta), 5)

        for asset in long_candidates[:long_slots]:
            df = bars_by_symbol[asset.symbol]
            close = float(df["close"].iloc[-1])
            atr = float(compute_atr_series(df, cfg.atr_period)[-1])
            signals.append(
                Signal(
                    strategy_id=self.strategy_id,
                    instrument=instruments[asset.symbol],
                    action=SignalAction.LONG,
                    timestamp=ts,
                    target_risk_pct=_beta_adjusted_risk(asset.beta),
                    entry_price=close,
                    stop_loss_price=max(1e-8, close - atr * cfg.atr_stop_multiplier),
                    metadata={
                        "sleeve": "beta_neutral_stat_arb",
                        "rank_bucket": "top",
                        "composite_z": asset.composite_z,
                        "beta": asset.beta,
                        "meta_prob": round(float(np.clip(0.50 + 0.08 * asset.composite_z, 0.45, 0.72)), 4),
                    },
                )
            )

        for asset in short_candidates[:short_slots]:
            df = bars_by_symbol[asset.symbol]
            close = float(df["close"].iloc[-1])
            atr = float(compute_atr_series(df, cfg.atr_period)[-1])
            signals.append(
                Signal(
                    strategy_id=self.strategy_id,
                    instrument=instruments[asset.symbol],
                    action=SignalAction.SHORT,
                    timestamp=ts,
                    target_risk_pct=_beta_adjusted_risk(asset.beta),
                    entry_price=close,
                    stop_loss_price=close + atr * cfg.atr_stop_multiplier,
                    metadata={
                        "sleeve": "beta_neutral_stat_arb",
                        "rank_bucket": "bottom",
                        "composite_z": asset.composite_z,
                        "beta": asset.beta,
                        "meta_prob": round(float(np.clip(0.50 + 0.08 * abs(asset.composite_z), 0.45, 0.72)), 4),
                    },
                )
            )

        return signals
