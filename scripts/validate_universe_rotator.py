"""3-Year Zero-Lookahead & Monte Carlo Validation for Step 1: Hurst Universe Rotator.

Tests causal Multi-Scale Diffusion Hurst + Efficiency Ratio universe gating across 24 mature
3-year pairs using the Numba LLVM-JIT portfolio engine.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.fast_jit import (
    FastJITBacktestConfig,
    _jit_build_pair_signals,
    deflated_sharpe_ratio,
    jit_adx,
    jit_atr,
    jit_ema,
    jit_realized_ann_vol,
    jit_rolling_extrema,
    jit_simulate_portfolio,
    jit_supertrend,
    stationary_block_bootstrap_mc,
)
from core.models import AssetClass, Instrument, standardize_ohlcv_df
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from strategy.crypto_algos import _resample_ohlcv
from strategy.universe_rotator import jit_efficiency_ratio_series, jit_multiscale_hurst_series


def main() -> int:
    t0 = time.perf_counter()
    pdir = Path("data_store/parquet_3y") if Path("data_store/parquet_3y").exists() else Path("data_store/parquet")
    store = ParquetBarStore(pdir)
    entries = load_watchlist(Path("config/watchlist.yaml"))

    cleaned = {}
    for e in entries:
        df = store.load_dataframe(e.instrument, e.timeframe)
        if not df.empty and len(df) >= 24_000:
            cleaned[e.instrument.symbol] = standardize_ohlcv_df(df)
    if not cleaned:
        for e in entries:
            df = store.load_dataframe(e.instrument, e.timeframe)
            if not df.empty and len(df) >= 300:
                cleaned[e.instrument.symbol] = standardize_ohlcv_df(df)

    btc_df = store.load_dataframe(Instrument(symbol="BTCUSDT", asset_class=AssetClass.CRYPTO_PERP), "1h")
    eth_df = store.load_dataframe(Instrument(symbol="ETHUSDT", asset_class=AssetClass.CRYPTO_PERP), "1h")

    all_ts = pd.DatetimeIndex(sorted({ts for df in cleaned.values() for ts in df["timestamp"]}))
    n_bars = len(all_ts)
    syms = sorted(cleaned.keys())
    m_pairs = len(syms)
    ts_to_col = pd.Series(np.arange(n_bars, dtype=np.int64), index=all_ts)

    cfg = FastJITBacktestConfig()
    open_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    high_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    low_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    close_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    valid_mat = np.zeros((m_pairs, n_bars), dtype=np.bool_)

    base_entry_side = np.zeros((m_pairs, n_bars), dtype=np.int8)
    entry_pod_mat = np.zeros((m_pairs, n_bars), dtype=np.int8)
    entry_stop_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    exit_mask_mat = np.zeros((m_pairs, n_bars), dtype=np.int8)
    base_adx_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    vol_mat = np.full((m_pairs, n_bars), 0.55, dtype=np.float64)

    hurst_240_mat = np.full((m_pairs, n_bars), 0.50, dtype=np.float64)
    hurst_336_mat = np.full((m_pairs, n_bars), 0.50, dtype=np.float64)
    er_72_mat = np.full((m_pairs, n_bars), 0.25, dtype=np.float64)

    for p, sym in enumerate(syms):
        ltf = cleaned[sym]
        cols = ts_to_col.reindex(pd.DatetimeIndex(ltf["timestamp"])).to_numpy(dtype=np.int64)
        o = ltf["open"].to_numpy(dtype=np.float64)
        h = ltf["high"].to_numpy(dtype=np.float64)
        l = ltf["low"].to_numpy(dtype=np.float64)
        c = ltf["close"].to_numpy(dtype=np.float64)

        ltf_st, ltf_dir = jit_supertrend(h, l, c, 10, cfg.st_multiplier)
        atr14 = jit_atr(h, l, c, 14)
        ema20 = jit_ema(c, 20)
        atr22 = jit_atr(h, l, c, 22)
        rmax22, rmin22 = jit_rolling_extrema(h, l, 22)
        rvol = jit_realized_ann_vol(c, 48, 8760.0)

        htf = _resample_ohlcv(ltf, "4h", drop_incomplete=False).reset_index(drop=True)
        hh, hl, hc = htf["high"].to_numpy(np.float64), htf["low"].to_numpy(np.float64), htf["close"].to_numpy(np.float64)
        _, htf_st_dir = jit_supertrend(hh, hl, hc, 10, cfg.st_multiplier)
        htf_adx = jit_adx(hh, hl, hc, 14)
        htf_bias = np.where(jit_ema(hc, 10) > jit_ema(hc, 30), 1, -1).astype(np.int8)

        ltf_end_ns = (ltf["timestamp"] + pd.Timedelta(hours=1)).astype("int64").to_numpy()
        htf_end_ns = (htf["timestamp"] + pd.Timedelta(hours=4)).astype("int64").to_numpy()
        htf_idx = (np.searchsorted(htf_end_ns, ltf_end_ns, side="right") - 1).astype(np.int64)

        es, ep, estop, exm, adx_s = _jit_build_pair_signals(
            c, ltf_st, ltf_dir, atr14, ema20, atr22, rmax22, rmin22, htf_st_dir, htf_adx, htf_bias, htf_idx, cfg.adx_threshold
        )

        open_mat[p, cols] = o
        high_mat[p, cols] = h
        low_mat[p, cols] = l
        close_mat[p, cols] = c
        valid_mat[p, cols] = True
        base_entry_side[p, cols] = es
        entry_pod_mat[p, cols] = ep
        entry_stop_mat[p, cols] = estop
        exit_mask_mat[p, cols] = exm
        base_adx_mat[p, cols] = adx_s
        vol_mat[p, cols] = rvol
        hurst_240_mat[p, cols] = jit_multiscale_hurst_series(c, 240)
        hurst_336_mat[p, cols] = jit_multiscale_hurst_series(c, 336)
        er_72_mat[p, cols] = jit_efficiency_ratio_series(c, 72)

        last_c = c[0]
        for t in range(n_bars):
            if valid_mat[p, t]:
                last_c = close_mat[p, t]
            else:
                close_mat[p, t] = last_c

    alt_long_scale_vec = np.ones(n_bars, dtype=np.float64)
    if not eth_df.empty and not btc_df.empty:
        e_clean = standardize_ohlcv_df(eth_df).set_index("timestamp")["close"]
        b_clean = standardize_ohlcv_df(btc_df).set_index("timestamp")["close"]
        ratio_1h = (e_clean / b_clean).dropna()
        r_4h = ratio_1h.resample("4h").last().dropna()
        ema50_4h = r_4h.ewm(span=50, adjust=False).mean()
        dom_4h = pd.Series(np.where(r_4h < ema50_4h * 0.998, 0.50, 1.0), index=r_4h.index + pd.Timedelta(hours=4))
        alt_long_scale_vec = dom_4h.reindex(all_ts + pd.Timedelta(hours=1), method="ffill").fillna(1.0).to_numpy(np.float64)

    maker_frac = (cfg.maker_fee_bps + cfg.slippage_bps) / 10_000.0
    taker_frac = (cfg.taker_stop_fee_bps + cfg.slippage_bps) / 10_000.0

    configs = [
        ("0. Baseline Static Universe (No Gate)", None, 0.0, 1.0, False),
        ("1. Coiled-Spring Anti-Exhaustion (ER72 <= 0.355) [PROMOTED]", hurst_240_mat, 0.0, 0.355, False),
        ("2. Coiled-Spring Anti-Exhaustion (ER72 <= 0.350)", hurst_240_mat, 0.0, 0.350, False),
        ("3. High-Hurst Chasing Gate (H >= 0.47) [REJECTED - LATE]", hurst_240_mat, 0.47, 1.0, False),
    ]

    print(f"\n=== Revolutionary Step 1: 3-Year Hurst & Coiled-Spring Universe Validation ({m_pairs} pairs, precomp {time.perf_counter()-t0:.2f}s) ===")
    for label, h_mat, min_h, max_er, rank_tilt in configs:
        es_mod = base_entry_side.copy()
        adx_mod = base_adx_mat.copy()
        if h_mat is not None:
            veto_mask = (er_72_mat > max_er) | (h_mat < min_h)
            es_mod[veto_mask] = 0
            if rank_tilt:
                adx_mod = base_adx_mat * h_mat

        eq, tr_rets, tr_pnls = jit_simulate_portfolio(
            open_mat, high_mat, low_mat, close_mat, valid_mat,
            es_mod, entry_pod_mat, entry_stop_mat, exit_mask_mat, adx_mod, vol_mat, alt_long_scale_vec,
            cfg.initial_capital, cfg.max_open_positions, cfg.max_same_direction, cfg.max_slot_pct,
            cfg.max_gross_leverage, cfg.risk_per_trade_pct, cfg.dd_throttle_pct, cfg.target_annual_vol,
            maker_frac, taker_frac,
        )
        ret_pct = (eq[-1] - cfg.initial_capital) / cfg.initial_capital * 100.0
        peaks = np.maximum.accumulate(eq)
        mdd = float(np.max((peaks - eq) / np.where(peaks > 0, peaks, 1.0))) * 100.0
        d_eq = eq[::24]
        d_rets = np.diff(d_eq) / np.where(d_eq[:-1] > 0, d_eq[:-1], 1.0)
        shp = float((np.mean(d_rets) / np.std(d_rets, ddof=1)) * np.sqrt(365.0)) if np.std(d_rets, ddof=1) > 1e-12 else 0.0
        wins = tr_pnls[tr_pnls > 0]
        losses = np.abs(tr_pnls[tr_pnls <= 0])
        pf = float(np.sum(wins) / np.sum(losses)) if len(losses) > 0 and np.sum(losses) > 0 else 0.0
        mc = stationary_block_bootstrap_mc(eq, n_paths=2000, avg_block_len=14.0)
        dsr = deflated_sharpe_ratio(d_rets, n_trials=15)
        print(
            f"  {label:<44} | 3Y:{ret_pct:>+7.1f}% | DD:{mdd:>5.1f}% | Shp:{shp:>4.2f} | "
            f"PF:{pf:>5.3f} | Tr:{len(tr_pnls):>4d} | MC95_DD:{mc.p95_max_dd_pct:>5.1f}% | DSR:{dsr:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
