"""Walk-forward out-of-sample (OOS) validation engine to detect overfitting across market regimes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from backtest.engine import BacktestConfig, BacktestEngine, BacktestResult
from core.models import Bar, Instrument, bars_to_dataframe, standardize_ohlcv_df
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy

StrategyFactory = Callable[[dict[str, Any]], BaseStrategy]


class WalkForwardConfig(BaseModel):
    """Configuration for rolling or anchored walk-forward validation."""

    train_bars: int = Field(default=720, ge=50)
    test_bars: int = Field(default=240, ge=20)
    step_bars: int | None = Field(default=None, ge=1)
    anchored: bool = False
    objective: str = Field(default="sharpe", pattern="^(sharpe|return|profit_factor)$")


class WalkForwardFold(BaseModel):
    """Single train -> out-of-sample test fold outcome."""

    fold_index: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    best_params: dict[str, Any]
    is_return_pct: float
    is_sharpe: float
    oos_return_pct: float
    oos_sharpe: float
    oos_max_dd_pct: float
    oos_profit_factor: float
    oos_trades: int


class WalkForwardResult(BaseModel):
    """Aggregated out-of-sample walk-forward validation summary."""

    symbol: str
    folds: list[WalkForwardFold] = Field(default_factory=list)
    combined_oos_return_pct: float = 0.0
    avg_is_return_pct: float = 0.0
    avg_oos_return_pct: float = 0.0
    avg_is_sharpe: float = 0.0
    avg_oos_sharpe: float = 0.0
    walk_forward_efficiency: float = 0.0
    max_oos_dd_pct: float = 0.0
    total_oos_trades: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "folds": len(self.folds),
            "combined_oos_return_pct": round(self.combined_oos_return_pct * 100.0, 2),
            "avg_is_sharpe": round(self.avg_is_sharpe, 3),
            "avg_oos_sharpe": round(self.avg_oos_sharpe, 3),
            "walk_forward_efficiency": round(self.walk_forward_efficiency, 3),
            "max_oos_dd_pct": round(self.max_oos_dd_pct * 100.0, 2),
            "total_oos_trades": self.total_oos_trades,
        }


class WalkForwardValidator:
    """Runs rolling or anchored train -> OOS validation over historical OHLCV data."""

    def __init__(self, config: WalkForwardConfig | None = None) -> None:
        self._config = config or WalkForwardConfig()

    def _score(self, res: BacktestResult) -> float:
        obj = self._config.objective
        if obj == "return":
            return res.total_return_pct
        if obj == "profit_factor":
            return min(res.profit_factor, 10.0) if res.trade_count > 0 else -1.0
        # Default: Sharpe ratio (penalize zero-trade parameter sets)
        return res.sharpe_ratio if res.trade_count > 0 else -999.0

    def run(
        self,
        *,
        instrument: Instrument,
        bars: Sequence[Bar] | pd.DataFrame,
        strategy_factory: StrategyFactory,
        param_grid: Sequence[dict[str, Any]],
        risk_config: RiskConfig,
        backtest_config: BacktestConfig,
        htf_bars: Sequence[Bar] | pd.DataFrame | None = None,
    ) -> WalkForwardResult:
        if not param_grid:
            raise ValueError("param_grid must contain at least one parameter dict.")

        df = standardize_ohlcv_df(bars) if isinstance(bars, pd.DataFrame) else bars_to_dataframe(list(bars))
        htf_df: pd.DataFrame | None = None
        if htf_bars is not None:
            htf_df = (
                standardize_ohlcv_df(htf_bars)
                if isinstance(htf_bars, pd.DataFrame)
                else bars_to_dataframe(list(htf_bars))
            )

        cfg = self._config
        step = cfg.step_bars or cfg.test_bars
        n = len(df)
        folds: list[WalkForwardFold] = []

        fold_idx = 0
        cursor = 0
        while cursor + cfg.train_bars + cfg.test_bars <= n:
            train_start_idx = 0 if cfg.anchored else cursor
            train_end_idx = cursor + cfg.train_bars
            test_start_idx = train_end_idx
            test_end_idx = test_start_idx + cfg.test_bars

            train_df = df.iloc[train_start_idx:train_end_idx].reset_index(drop=True)
            test_df = df.iloc[test_start_idx:test_end_idx].reset_index(drop=True)

            train_htf = (
                htf_df[
                    (htf_df["timestamp"] >= train_df["timestamp"].iloc[0])
                    & (htf_df["timestamp"] <= train_df["timestamp"].iloc[-1])
                ].reset_index(drop=True)
                if htf_df is not None
                else None
            )
            test_htf = (
                htf_df[htf_df["timestamp"] <= test_df["timestamp"].iloc[-1]].reset_index(drop=True)
                if htf_df is not None
                else None
            )

            # 1. In-sample parameter selection on train fold
            best_params = dict(param_grid[0])
            best_is_res: BacktestResult | None = None
            best_score = float("-inf")
            for params in param_grid:
                strat = strategy_factory(params)
                res = BacktestEngine(strat, RiskManager(risk_config), backtest_config).run(
                    instrument, train_df, htf_bars=train_htf
                )
                score = self._score(res)
                if best_is_res is None or score > best_score:
                    best_score = score
                    best_is_res = res
                    best_params = dict(params)

            assert best_is_res is not None

            # 2. Strictly out-of-sample evaluation on unseen test fold
            oos_strat = strategy_factory(best_params)
            oos_res = BacktestEngine(oos_strat, RiskManager(risk_config), backtest_config).run(
                instrument, test_df, htf_bars=test_htf
            )

            folds.append(
                WalkForwardFold(
                    fold_index=fold_idx,
                    train_start=train_df["timestamp"].iloc[0].to_pydatetime(),
                    train_end=train_df["timestamp"].iloc[-1].to_pydatetime(),
                    test_start=test_df["timestamp"].iloc[0].to_pydatetime(),
                    test_end=test_df["timestamp"].iloc[-1].to_pydatetime(),
                    best_params=best_params,
                    is_return_pct=best_is_res.total_return_pct,
                    is_sharpe=best_is_res.sharpe_ratio,
                    oos_return_pct=oos_res.total_return_pct,
                    oos_sharpe=oos_res.sharpe_ratio,
                    oos_max_dd_pct=oos_res.max_drawdown_pct,
                    oos_profit_factor=min(oos_res.profit_factor, 10.0),
                    oos_trades=oos_res.trade_count,
                )
            )
            fold_idx += 1
            cursor += step

        if not folds:
            return WalkForwardResult(symbol=instrument.symbol)

        compounded = float(np.prod([1.0 + f.oos_return_pct for f in folds]) - 1.0)
        avg_is_ret = float(np.mean([f.is_return_pct for f in folds]))
        avg_oos_ret = float(np.mean([f.oos_return_pct for f in folds]))
        avg_is_sharpe = float(np.mean([f.is_sharpe for f in folds]))
        avg_oos_sharpe = float(np.mean([f.oos_sharpe for f in folds]))
        wfe = (avg_oos_ret / avg_is_ret) if avg_is_ret > 1e-8 else 0.0

        return WalkForwardResult(
            symbol=instrument.symbol,
            folds=folds,
            combined_oos_return_pct=compounded,
            avg_is_return_pct=avg_is_ret,
            avg_oos_return_pct=avg_oos_ret,
            avg_is_sharpe=avg_is_sharpe,
            avg_oos_sharpe=avg_oos_sharpe,
            walk_forward_efficiency=float(wfe),
            max_oos_dd_pct=float(max(f.oos_max_dd_pct for f in folds)),
            total_oos_trades=sum(f.oos_trades for f in folds),
        )
