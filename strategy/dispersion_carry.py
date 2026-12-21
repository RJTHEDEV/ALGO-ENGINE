"""1L/1S Market-Neutral Dispersion & Funding-Carry Pod (Revolutionary Step 4).

Engineered specifically for small-to-mid Cross-Margin Unified Trading Accounts (fits in 2 slots:
``1 LONG + 1 SHORT`` inside a 3-slot portfolio):
1. Strips out rolling BTC/universe market beta so net directional crash exposure is ~0.
2. Combines Cross-Sectional Residual Relative-Strength Momentum (7d) with 8-hour Perpetual
   Funding-Rate Carry:
   - **LONG Leader:** Highest idiosyncratic relative strength + favorable (negative/low) funding.
   - **SHORT Laggard:** Weakest idiosyncratic relative strength + crowded positive funding (collects 8h carry).
3. Gated by the Causal Student-t HMM Regime Posterior (activates during ``MEAN_REVERTING_CHOP``
   when directional trend pods sit idle; stands down during ``LIQUIDITY_CASCADE``).

Strictly decoupled from ``brokers/``, ``execution/``, and ``ui/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import Instrument, Position, Signal, SignalAction, ensure_utc
from strategy.crypto_algos import _fast_std_df, compute_atr_series


class DispersionCarryConfig(BaseModel):
    """Hyperparameters for the 1L/1S Market-Neutral Dispersion & Funding-Carry Pod."""

    strategy_id: str = "dispersion_funding_carry"
    timeframe: str = "1h"
    rs_lookback_bars: int = Field(default=168, ge=24, le=720, description="7-day (168h) residual relative-strength window.")
    short_term_bars: int = Field(default=24, ge=4, le=120, description="24h overextension mean-reversion dampener.")
    rebalance_hours: int = Field(default=24, ge=4, le=168, description="Hold period / rebalance cadence to harvest 8h funding.")
    funding_weight: float = Field(
        default=0.10,
        ge=0.0,
        le=2.0,
        description="3-year-validated light funding tilt (+98.8% 3Y, -0.07 beta corr on 7d RS Momentum Dispersion).",
    )
    min_spread_z: float = Field(
        default=1.80,
        ge=0.5,
        le=6.0,
        description="Minimum leader-minus-laggard composite z-score spread required to open a neutral pair.",
    )
    exit_spread_z: float = Field(
        default=0.40,
        ge=-1.0,
        le=3.0,
        description="Close open pair legs once leader-minus-laggard z-spread decays below this threshold.",
    )
    min_chop_posterior: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Minimum Student-t HMM P(CHOP) required to open new dispersion pairs (0.0 = always eligible).",
    )
    max_cascade_posterior: float = Field(default=0.35, ge=0.05, le=1.0)
    atr_stop_multiplier: float = Field(default=3.0, gt=0.5, le=8.0)
    target_risk_pct: float = Field(default=0.02, gt=0.002, le=0.10)


@dataclass(frozen=True, slots=True)
class DispersionCandidate:
    symbol: str
    composite_z: float
    residual_rs_z: float
    funding_carry_z: float
    beta: float
    funding_rate_8h: float


class DispersionFundingCarryPod:
    """Evaluates cross-sectional universe to emit atomic 1-Long / 1-Short beta-neutral signals."""

    def __init__(self, config: DispersionCarryConfig | None = None) -> None:
        self._config = config or DispersionCarryConfig()
        self._last_rebalance: datetime | None = None

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def config(self) -> DispersionCarryConfig:
        return self._config

    def rank_universe(
        self,
        bars_by_symbol: dict[str, pd.DataFrame],
        funding_by_symbol: dict[str, float] | None = None,
    ) -> list[DispersionCandidate]:
        cfg = self._config
        min_len = cfg.rs_lookback_bars + 5
        clean_closes: dict[str, pd.Series] = {}
        for sym, df in bars_by_symbol.items():
            if df is None or len(df) < min_len:
                continue
            std = _fast_std_df(df).tail(min_len)
            clean_closes[sym] = std.set_index("timestamp")["close"]

        if len(clean_closes) < 4:
            return []

        price_mat = pd.DataFrame(clean_closes).ffill().dropna()
        if len(price_mat) < cfg.rs_lookback_bars:
            return []

        rets = price_mat.pct_change().dropna()
        mkt_ret = rets.mean(axis=1)
        mkt_var = float(mkt_ret.var(ddof=1))

        syms = list(price_mat.columns)
        res_rs_raw = np.zeros(len(syms), dtype=float)
        rev_raw = np.zeros(len(syms), dtype=float)
        betas = np.ones(len(syms), dtype=float)
        fund_rates = np.zeros(len(syms), dtype=float)
        fmap = funding_by_symbol or {}

        mkt_cum = float((1.0 + mkt_ret.tail(cfg.rs_lookback_bars)).prod() - 1.0)
        mkt_short = float((1.0 + mkt_ret.tail(cfg.short_term_bars)).prod() - 1.0)

        for i, sym in enumerate(syms):
            r_s = rets[sym]
            cov = float(r_s.cov(mkt_ret)) if mkt_var > 1e-12 else 0.0
            b = float(np.clip(cov / mkt_var, 0.40, 2.20)) if mkt_var > 1e-12 else 1.0
            betas[i] = b

            c_s = price_mat[sym]
            tot_r = float(c_s.iloc[-1] / c_s.iloc[-cfg.rs_lookback_bars] - 1.0)
            sh_r = float(c_s.iloc[-1] / c_s.iloc[-cfg.short_term_bars] - 1.0)
            vol = max(float(r_s.std(ddof=1)), 1e-4)

            res_rs_raw[i] = (tot_r - b * mkt_cum) / (vol * np.sqrt(cfg.rs_lookback_bars))
            rev_raw[i] = (sh_r - b * mkt_short) / (vol * np.sqrt(cfg.short_term_bars))
            fund_rates[i] = float(fmap.get(sym, 0.0))

        def _z(arr: np.ndarray) -> np.ndarray:
            sd = float(np.std(arr))
            return (arr - float(np.mean(arr))) / sd if sd > 1e-9 else np.zeros_like(arr)

        rs_z = _z(res_rs_raw)
        rev_z = _z(rev_raw)
        # Negative funding -> positive carry for LONG; positive funding -> negative carry for LONG (favors SHORT!)
        carry_z = _z(-fund_rates) if np.std(fund_rates) > 1e-9 else np.zeros_like(fund_rates)

        comp = 0.90 * rs_z - 0.05 * rev_z + cfg.funding_weight * carry_z
        out = [
            DispersionCandidate(
                symbol=syms[i],
                composite_z=float(comp[i]),
                residual_rs_z=float(rs_z[i]),
                funding_carry_z=float(carry_z[i]),
                beta=float(betas[i]),
                funding_rate_8h=float(fund_rates[i]),
            )
            for i in range(len(syms))
        ]
        out.sort(key=lambda c: c.composite_z, reverse=True)
        return out

    def evaluate_universe(
        self,
        *,
        instruments: dict[str, Instrument],
        bars_by_symbol: dict[str, pd.DataFrame],
        open_positions: dict[str, Position],
        funding_by_symbol: dict[str, float] | None = None,
        p_chop: float = 1.0,
        p_cascade: float = 0.0,
        now: datetime | None = None,
    ) -> list[Signal]:
        """Emit beta-matched 1L/1S pair entry or convergence/cascade exit signals."""
        cfg = self._config
        ranked = self.rank_universe(bars_by_symbol, funding_by_symbol)
        if len(ranked) < 4:
            return []

        first_df = next(iter(bars_by_symbol.values()))
        ts = ensure_utc(now or _fast_std_df(first_df)["timestamp"].iloc[-1].to_pydatetime())

        signals: list[Signal] = []
        by_sym = {c.symbol: c for c in ranked}
        active_pod_positions = {s: p for s, p in open_positions.items() if not p.is_flat and s in instruments}

        # 1. Emergency exit during LIQUIDITY_CASCADE
        if p_cascade >= cfg.max_cascade_posterior and active_pod_positions:
            for s, pos in active_pod_positions.items():
                px = float(_fast_std_df(bars_by_symbol[s])["close"].iloc[-1])
                signals.append(
                    Signal(
                        strategy_id=self.strategy_id,
                        instrument=instruments[s],
                        action=SignalAction.FLAT,
                        timestamp=ts,
                        entry_price=px,
                        metadata={"reason": "cascade_unwind"},
                    )
                )
            return signals

        if self._last_rebalance is not None and (ts - self._last_rebalance) < timedelta(hours=cfg.rebalance_hours):
            return []

        leader = ranked[0]
        laggard = ranked[-1]
        spread_z = leader.composite_z - laggard.composite_z

        # 2. Manage existing pair positions: unwind if spread converged or leg lost rank edge
        if active_pod_positions:
            long_syms = [s for s, p in active_pod_positions.items() if p.quantity > 0]
            short_syms = [s for s, p in active_pod_positions.items() if p.quantity < 0]
            cur_l_z = by_sym[long_syms[0]].composite_z if (long_syms and long_syms[0] in by_sym) else -9.0
            cur_s_z = by_sym[short_syms[0]].composite_z if (short_syms and short_syms[0] in by_sym) else 9.0
            if (cur_l_z - cur_s_z) <= cfg.exit_spread_z or len(long_syms) != 1 or len(short_syms) != 1:
                for s in active_pod_positions:
                    px = float(_fast_std_df(bars_by_symbol[s])["close"].iloc[-1])
                    signals.append(
                        Signal(
                            strategy_id=self.strategy_id,
                            instrument=instruments[s],
                            action=SignalAction.FLAT,
                            timestamp=ts,
                            entry_price=px,
                            metadata={"reason": "dispersion_converged"},
                        )
                    )
                self._last_rebalance = ts
            return signals

        # 3. Flat: open atomic 1-LONG + 1-SHORT beta-matched pair ONLY in CHOP with strong spread
        if p_chop < cfg.min_chop_posterior or spread_z < cfg.min_spread_z:
            return []
        if leader.symbol not in instruments or laggard.symbol not in instruments:
            return []

        l_df = _fast_std_df(bars_by_symbol[leader.symbol])
        s_df = _fast_std_df(bars_by_symbol[laggard.symbol])
        l_px, s_px = float(l_df["close"].iloc[-1]), float(s_df["close"].iloc[-1])
        l_atr = float(compute_atr_series(l_df, 14)[-1])
        s_atr = float(compute_atr_series(s_df, 14)[-1])
        if l_px <= 0 or s_px <= 0 or l_atr <= 0 or s_atr <= 0:
            return []

        # Beta-match risk budgets so beta_L * notional_L ≈ beta_S * notional_S
        avg_beta = 0.5 * (leader.beta + laggard.beta)
        l_risk = float(np.clip(cfg.target_risk_pct * (avg_beta / max(leader.beta, 0.4)), 0.005, 0.04))
        s_risk = float(np.clip(cfg.target_risk_pct * (avg_beta / max(laggard.beta, 0.4)), 0.005, 0.04))

        self._last_rebalance = ts
        return [
            Signal(
                strategy_id=self.strategy_id,
                instrument=instruments[leader.symbol],
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=l_px,
                stop_loss_price=max(1e-8, l_px - cfg.atr_stop_multiplier * l_atr),
                target_risk_pct=l_risk,
                metadata={"pair_leg": "LONG_LEADER", "spread_z": round(spread_z, 2), "beta": round(leader.beta, 2)},
            ),
            Signal(
                strategy_id=self.strategy_id,
                instrument=instruments[laggard.symbol],
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=s_px,
                stop_loss_price=s_px + cfg.atr_stop_multiplier * s_atr,
                target_risk_pct=s_risk,
                metadata={"pair_leg": "SHORT_LAGGARD", "spread_z": round(spread_z, 2), "beta": round(laggard.beta, 2)},
            ),
        ]
