"""Unit tests for Step 3: Numba LLVM-JIT indicator kernels, portfolio simulator, Monte Carlo & DSR."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from backtest.fast_jit import (
    FastJITBacktestConfig,
    deflated_sharpe_ratio,
    jit_adx,
    jit_atr,
    jit_ema,
    jit_supertrend,
    run_fast_multipod_backtest,
    stationary_block_bootstrap_mc,
)
from strategy.crypto_algos import compute_adx_series, compute_atr_series, compute_supertrend
from strategy.crypto_research import _ema


def _synthetic_ohlcv(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    # Trending regime with cycles so Supertrend flips cleanly
    steps = 0.002 + 0.012 * np.sin(np.linspace(0, 10 * np.pi, n)) + rng.normal(0.0, 0.006, size=n)
    close = 100.0 * np.exp(np.cumsum(steps))
    open_px = np.roll(close, 1)
    open_px[0] = close[0]
    spread = close * rng.uniform(0.003, 0.015, size=n)
    high = np.maximum(open_px, close) + spread
    low = np.minimum(open_px, close) - spread
    vol = rng.uniform(1_000.0, 5_000.0, size=n)
    return pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(hours=i) for i in range(n)],
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
        }
    )


def test_jit_indicators_match_reference_implementations_to_1e9() -> None:
    df = _synthetic_ohlcv(300, seed=11)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    assert np.allclose(jit_ema(c, 20), _ema(c, 20), atol=1e-10)
    assert np.allclose(jit_atr(h, l, c, 14), compute_atr_series(df, 14), atol=1e-10)
    assert np.allclose(jit_adx(h, l, c, 14), compute_adx_series(df, 14), atol=1e-9)

    st_jit, dir_jit = jit_supertrend(h, l, c, 10, 3.5)
    st_ref, dir_ref = compute_supertrend(df, 10, 3.5)
    assert np.allclose(st_jit, st_ref, atol=1e-10)
    assert np.array_equal(dir_jit.astype(int), dir_ref.astype(int))


def test_fast_multipod_backtest_and_monte_carlo_and_dsr() -> None:
    dfs = {
        "MNTUSDT": _synthetic_ohlcv(600, seed=21),
        "WLDUSDT": _synthetic_ohlcv(600, seed=22),
        "SUIUSDT": _synthetic_ohlcv(600, seed=23),
        "TRXUSDT": _synthetic_ohlcv(600, seed=24),
    }
    res = run_fast_multipod_backtest(
        dfs,
        FastJITBacktestConfig(adx_threshold=18.0, st_multiplier=2.5),
    )
    assert len(res.equity_curve) == 600
    assert res.trade_count > 0
    assert 0.0 <= res.max_drawdown_pct <= 100.0

    mc = stationary_block_bootstrap_mc(res.equity_curve, subsample_step=6, n_paths=1_000, avg_block_len=5.0)
    assert mc.n_paths == 1_000
    assert mc.p5_return_pct <= mc.p50_return_pct <= mc.p95_return_pct
    assert mc.p50_max_dd_pct <= mc.p95_max_dd_pct <= mc.p99_max_dd_pct

    # Strong positive drift series yields high DSR, while multiple-testing n_trials deflates it monotonically
    rng = np.random.default_rng(99)
    strong_rets = rng.normal(0.004, 0.015, size=500)
    dsr_1 = deflated_sharpe_ratio(strong_rets, n_trials=1)
    dsr_50 = deflated_sharpe_ratio(strong_rets, n_trials=50)
    assert 0.80 < dsr_50 < dsr_1 <= 1.0
