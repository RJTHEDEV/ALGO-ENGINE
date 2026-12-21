"""3-Year Zero-Lookahead Validation for Revolutionary Step 2: Adaptive Dollar-Volume Clock.

Compares fixed 1h wall-clock MultiPod v2 (+ ER72 <= 0.355) against Adaptive Dollar-Volume Clock
thresholds (bucket_mult = 0.85, 1.00, 1.25, 1.50) and Volume-Surge Entry Confirmation across
24 mature 3-year pairs using the Numba LLVM-JIT portfolio engine.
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
from data.volume_bars import _jit_aggregate_dollar_bars
from execution.runner import load_watchlist
from strategy.crypto_algos import _resample_ohlcv
from strategy.universe_rotator import jit_efficiency_ratio_series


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

    open_mat = np.zeros((m_pairs, n_bars))
    high_mat = np.zeros((m_pairs, n_bars))
    low_mat = np.zeros((m_pairs, n_bars))
    close_mat = np.zeros((m_pairs, n_bars))
    valid_mat = np.zeros((m_pairs, n_bars), dtype=np.bool_)

    wall_es = np.zeros((m_pairs, n_bars), dtype=np.int8)
    wall_ep = np.zeros((m_pairs, n_bars), dtype=np.int8)
    wall_estop = np.zeros((m_pairs, n_bars))
    wall_exm = np.zeros((m_pairs, n_bars), dtype=np.int8)
    wall_adx = np.zeros((m_pairs, n_bars))
    vol_mat = np.full((m_pairs, n_bars), 0.55)
    dvol_ratio_mat = np.ones((m_pairs, n_bars))

    # Also build True Dollar-Bar Signal Matrices for bucket_mult in (0.90, 1.25)
    dbar_signals: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        bm: (
            np.zeros((m_pairs, n_bars), dtype=np.int8),
            np.zeros((m_pairs, n_bars), dtype=np.int8),
            np.zeros((m_pairs, n_bars)),
            np.zeros((m_pairs, n_bars), dtype=np.int8),
            np.zeros((m_pairs, n_bars)),
        )
        for bm in (0.90, 1.25)
    }

    for p, sym in enumerate(syms):
        ltf = cleaned[sym]
        cols = ts_to_col.reindex(pd.DatetimeIndex(ltf["timestamp"])).to_numpy(dtype=np.int64)
        o, h, l, c, v = (
            ltf["open"].to_numpy(float),
            ltf["high"].to_numpy(float),
            ltf["low"].to_numpy(float),
            ltf["close"].to_numpy(float),
            ltf["volume"].to_numpy(float),
        )
        ts_ns = ltf["timestamp"].astype("int64").to_numpy()

        # Causal dollar turnover ratio vs 7d EWMA
        dvol = ((h + l + c) / 3.0) * v
        ewma_dv = pd.Series(dvol).ewm(span=168, adjust=False).mean().shift(1).bfill().to_numpy(float)
        dv_ratio = dvol / np.where(ewma_dv > 1e-9, ewma_dv, 1.0)

        htf = _resample_ohlcv(ltf, "4h", drop_incomplete=False).reset_index(drop=True)
        hh, hl, hc = htf["high"].to_numpy(float), htf["low"].to_numpy(float), htf["close"].to_numpy(float)
        _, htf_st_dir = jit_supertrend(hh, hl, hc, 10, cfg.st_multiplier)
        htf_adx = jit_adx(hh, hl, hc, 14)
        htf_bias = np.where(jit_ema(hc, 10) > jit_ema(hc, 30), 1, -1).astype(np.int8)
        htf_end_ns = (htf["timestamp"] + pd.Timedelta(hours=4)).astype("int64").to_numpy()

        ltf_st, ltf_dir = jit_supertrend(h, l, c, 10, cfg.st_multiplier)
        htf_idx = (np.searchsorted(htf_end_ns, ts_ns + 3600_000_000_000, side="right") - 1).astype(np.int64)
        es, ep, estop, exm, adx_s = _jit_build_pair_signals(
            c, ltf_st, ltf_dir, jit_atr(h, l, c, 14), jit_ema(c, 20), jit_atr(h, l, c, 22),
            *jit_rolling_extrema(h, l, 22), htf_st_dir, htf_adx, htf_bias, htf_idx, cfg.adx_threshold
        )
        er72 = jit_efficiency_ratio_series(c, 72)
        es[er72 > 0.355] = 0

        open_mat[p, cols], high_mat[p, cols], low_mat[p, cols], close_mat[p, cols], valid_mat[p, cols] = o, h, l, c, True
        wall_es[p, cols], wall_ep[p, cols], wall_estop[p, cols], wall_exm[p, cols], wall_adx[p, cols] = es, ep, estop, exm, adx_s
        vol_mat[p, cols] = jit_realized_ann_vol(c, 48, 8760.0)
        dvol_ratio_mat[p, cols] = dv_ratio

        # True Adaptive Dollar-Volume Bar signals mapped back to their exact closing wall-clock index!
        for bm, mats in dbar_signals.items():
            src_idx, db_ts, db_o, db_h, db_l, db_c, _ = _jit_aggregate_dollar_bars(ts_ns, o, h, l, c, v, bm, 168, 4)
            if len(db_c) < 80:
                continue
            db_st, db_dir = jit_supertrend(db_h, db_l, db_c, 10, cfg.st_multiplier)
            db_htf_idx = (np.searchsorted(htf_end_ns, db_ts + 3600_000_000_000, side="right") - 1).astype(np.int64)
            des, dep, destop, dexm, dadx = _jit_build_pair_signals(
                db_c, db_st, db_dir, jit_atr(db_h, db_l, db_c, 14), jit_ema(db_c, 20), jit_atr(db_h, db_l, db_c, 22),
                *jit_rolling_extrema(db_h, db_l, 22), htf_st_dir, htf_adx, htf_bias, db_htf_idx, cfg.adx_threshold
            )
            db_er = jit_efficiency_ratio_series(db_c, 55)
            des[db_er > 0.355] = 0
            mapped_cols = cols[src_idx]
            mats[0][p, mapped_cols] = des
            mats[1][p, mapped_cols] = dep
            mats[2][p, mapped_cols] = destop
            mats[3][p, mapped_cols] = dexm
            mats[4][p, mapped_cols] = dadx

        last_c = c[0]
        for t in range(n_bars):
            if valid_mat[p, t]:
                last_c = close_mat[p, t]
            else:
                close_mat[p, t] = last_c

    r_4h = (standardize_ohlcv_df(eth_df).set_index("timestamp")["close"] / standardize_ohlcv_df(btc_df).set_index("timestamp")["close"]).dropna().resample("4h").last().dropna()
    alt_scale = pd.Series(np.where(r_4h < r_4h.ewm(span=50, adjust=False).mean() * 0.998, 0.50, 1.0), index=r_4h.index + pd.Timedelta(hours=4)).reindex(all_ts + pd.Timedelta(hours=1), method="ffill").fillna(1.0).to_numpy(float)

    variants = [
        ("0. Step 1 Champion (1h Wall-Clock + ER72<=0.355)", wall_es, wall_ep, wall_estop, wall_exm, wall_adx),
        ("1. Adaptive Dollar-Volume Clock (bucket=0.90x)", *dbar_signals[0.90]),
        ("2. Adaptive Dollar-Volume Clock (bucket=1.25x)", *dbar_signals[1.25]),
        ("3. Dead-Volume Filter (dvol >= 0.40x 7d avg)", np.where(dvol_ratio_mat >= 0.40, wall_es, 0).astype(np.int8), wall_ep, wall_estop, wall_exm, wall_adx),
        ("4. Dead-Volume Filter (dvol >= 0.60x 7d avg)", np.where(dvol_ratio_mat >= 0.60, wall_es, 0).astype(np.int8), wall_ep, wall_estop, wall_exm, wall_adx),
        ("5. Dollar-Turnover Conviction Ranking Boost", wall_es, wall_ep, wall_estop, wall_exm, wall_adx * np.clip(dvol_ratio_mat, 0.7, 1.8)),
    ]

    print(f"\n=== Revolutionary Step 2: 3-Year Volume-Clock Validation ({m_pairs} pairs, precomp {time.perf_counter()-t0:.2f}s) ===")
    for lbl, es_m, ep_m, estop_m, exm_m, adx_m in variants:
        eq, _, tr_p = jit_simulate_portfolio(
            open_mat, high_mat, low_mat, close_mat, valid_mat,
            es_m, ep_m, estop_m, exm_m, adx_m, vol_mat, alt_scale,
            1000.0, 3, 2, 0.75, 3.0, 0.03, 0.05, 0.55, 0.0003, 0.00065,
        )
        ret = (eq[-1] - 1000.0) / 10.0
        pks = np.maximum.accumulate(eq)
        mdd = float(np.max((pks - eq) / pks)) * 100.0
        deq = eq[::24]
        dr = np.diff(deq) / deq[:-1]
        shp = float(np.mean(dr) / np.std(dr, ddof=1) * np.sqrt(365.0)) if np.std(dr, ddof=1) > 1e-12 else 0.0
        pf = float(np.sum(tr_p[tr_p > 0]) / np.sum(np.abs(tr_p[tr_p <= 0]))) if len(tr_p) > 0 else 0.0
        mc = stationary_block_bootstrap_mc(eq, n_paths=2000, avg_block_len=14.0)
        dsr = deflated_sharpe_ratio(dr, n_trials=25)
        print(f"  {lbl:<50} | 3Y:{ret:>+7.1f}% | DD:{mdd:>5.1f}% | Shp:{shp:>4.2f} | PF:{pf:>5.3f} | Tr:{len(tr_p):>4d} | MC95:{mc.p95_max_dd_pct:>5.1f}% | DSR:{dsr:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
