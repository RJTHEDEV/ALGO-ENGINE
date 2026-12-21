"""3-Year Zero-Lookahead Numba JIT Validation for Liquidation Cluster SL Shield & Session Micro-Timing.

Tests across 24 mature 3-year pairs (2023-12 -> 2026-12):
  1. Liquidation Cluster Stop-Hunt Buffer (nudging stops out of 25x/50x retail pockets while preserving $ risk)
  2. Weekend Thin-Liquidity Sizing (0.50x, 0.75x, 0.85x, 1.00x)
  3. US Institutional Session Tilt (13:00-21:00 UTC) & Funding-Hour Pin Veto (00/08/16 UTC)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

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
    jit_supertrend,
    stationary_block_bootstrap_mc,
)
from core.models import AssetClass, Instrument, standardize_ohlcv_df
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from scripts.validate_partial_tp import jit_simulate_portfolio_partial_tp
from strategy.crypto_algos import _resample_ohlcv
from strategy.universe_rotator import jit_efficiency_ratio_series


@njit(cache=True)
def _jit_nudge_stops_past_25x_clusters(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    vol: np.ndarray,
    es: np.ndarray,
    estop: np.ndarray,
    prox_pct: float = 0.0045,
    nudge_pct: float = 0.0035,
) -> np.ndarray:
    """Causal O(N) Numba kernel checking if raw stop lands inside trailing 72h 25x/50x liquidation pocket."""
    n = len(close)
    out_sl = estop.copy()
    for t in range(72, n):
        side = es[t]
        if side == 0:
            continue
        entry = close[t]
        sl = estop[t]
        if entry <= 0.0 or sl <= 0.0:
            continue

        # Find highest-dollar-volume unliquidated bar in trailing 72h
        best_w = -1.0
        best_lvl = 0.0
        for i in range(t - 72, t):
            typ = (high[i] + low[i] + close[i]) / 3.0
            w = typ * vol[i]
            if side == 1:
                # Check 25x (3.8%) & 50x (1.9%) long liquidation levels below entry
                for dist in (0.019, 0.038):
                    lvl = typ * (1.0 - dist)
                    # Check if survived up to bar t
                    survived = True
                    for k in range(i + 1, t + 1):
                        if low[k] <= lvl:
                            survived = False
                            break
                    if survived and abs(sl - lvl) / entry <= prox_pct and w > best_w:
                        best_w = w
                        best_lvl = lvl
            else:
                for dist in (0.019, 0.038):
                    lvl = typ * (1.0 + dist)
                    survived = True
                    for k in range(i + 1, t + 1):
                        if high[k] >= lvl:
                            survived = False
                            break
                    if survived and abs(sl - lvl) / entry <= prox_pct and w > best_w:
                        best_w = w
                        best_lvl = lvl

        if best_w > 0.0:
            if side == 1:
                cand = min(sl, best_lvl * (1.0 - nudge_pct))
                out_sl[t] = max(cand, sl - entry * 0.008)
            else:
                cand = max(sl, best_lvl * (1.0 + nudge_pct))
                out_sl[t] = min(cand, sl + entry * 0.008)
    return out_sl


def main() -> int:
    t0 = time.perf_counter()
    pdir = Path("data_store/parquet_3y") if Path("data_store/parquet_3y").exists() else Path("data_store/parquet")
    store = ParquetBarStore(pdir)
    entries = load_watchlist(Path("config/watchlist.yaml"))
    cleaned = {e.instrument.symbol: standardize_ohlcv_df(df) for e in entries if not (df := store.load_dataframe(e.instrument, e.timeframe)).empty and len(df) >= 24_000}
    if not cleaned:
        cleaned = {e.instrument.symbol: standardize_ohlcv_df(df) for e in entries if not (df := store.load_dataframe(e.instrument, e.timeframe)).empty and len(df) >= 300}

    btc_df = store.load_dataframe(Instrument(symbol="BTCUSDT", asset_class=AssetClass.CRYPTO_PERP), "1h")
    eth_df = store.load_dataframe(Instrument(symbol="ETHUSDT", asset_class=AssetClass.CRYPTO_PERP), "1h")
    all_ts = pd.DatetimeIndex(sorted({ts for df in cleaned.values() for ts in df["timestamp"]}))
    n_bars, syms = len(all_ts), sorted(cleaned.keys())
    m_pairs = len(syms)
    ts_to_col = pd.Series(np.arange(n_bars, dtype=np.int64), index=all_ts)
    cfg = FastJITBacktestConfig()

    open_mat, high_mat, low_mat, close_mat = (np.zeros((m_pairs, n_bars)) for _ in range(4))
    valid_mat = np.zeros((m_pairs, n_bars), dtype=np.bool_)
    es_mat, ep_mat, exm_mat = (np.zeros((m_pairs, n_bars), dtype=np.int8) for _ in range(3))
    estop_mat, nudged_stop_mat, adx_mat = (np.zeros((m_pairs, n_bars)) for _ in range(3))
    vol_mat = np.full((m_pairs, n_bars), 0.55)

    for p, sym in enumerate(syms):
        ltf = cleaned[sym]
        cols = ts_to_col.reindex(pd.DatetimeIndex(ltf["timestamp"])).to_numpy(dtype=np.int64)
        o, h, l, c, v = (
            ltf["open"].to_numpy(float), ltf["high"].to_numpy(float), ltf["low"].to_numpy(float),
            ltf["close"].to_numpy(float), ltf["volume"].to_numpy(float),
        )
        ltf_st, ltf_dir = jit_supertrend(h, l, c, 10, cfg.st_multiplier)
        htf = _resample_ohlcv(ltf, "4h", drop_incomplete=False).reset_index(drop=True)
        hh, hl, hc = htf["high"].to_numpy(float), htf["low"].to_numpy(float), htf["close"].to_numpy(float)
        _, htf_st_dir = jit_supertrend(hh, hl, hc, 10, cfg.st_multiplier)
        htf_idx = (np.searchsorted((htf["timestamp"] + pd.Timedelta(hours=4)).astype("int64").to_numpy(), (ltf["timestamp"] + pd.Timedelta(hours=1)).astype("int64").to_numpy(), side="right") - 1).astype(np.int64)
        es, ep, estop, exm, adx_s = _jit_build_pair_signals(
            c, ltf_st, ltf_dir, jit_atr(h, l, c, 14), jit_ema(c, 20), jit_atr(h, l, c, 22),
            *jit_rolling_extrema(h, l, 22), htf_st_dir, jit_adx(hh, hl, hc, 14),
            np.where(jit_ema(hc, 10) > jit_ema(hc, 30), 1, -1).astype(np.int8), htf_idx, cfg.adx_threshold
        )
        es[jit_efficiency_ratio_series(c, 72) > 0.355] = 0
        nsl = _jit_nudge_stops_past_25x_clusters(h, l, c, v, es, estop)

        open_mat[p, cols], high_mat[p, cols], low_mat[p, cols], close_mat[p, cols], valid_mat[p, cols] = o, h, l, c, True
        es_mat[p, cols], ep_mat[p, cols], estop_mat[p, cols], nudged_stop_mat[p, cols], exm_mat[p, cols], adx_mat[p, cols] = es, ep, estop, nsl, exm, adx_s
        vol_mat[p, cols] = jit_realized_ann_vol(c, 48, 8760.0)
        last_c = c[0]
        for t in range(n_bars):
            if valid_mat[p, t]: last_c = close_mat[p, t]
            else: close_mat[p, t] = last_c

    r_4h = (standardize_ohlcv_df(eth_df).set_index("timestamp")["close"] / standardize_ohlcv_df(btc_df).set_index("timestamp")["close"]).dropna().resample("4h").last().dropna()
    base_alt_scale = pd.Series(np.where(r_4h < r_4h.ewm(span=50, adjust=False).mean() * 0.998, 0.50, 1.0), index=r_4h.index + pd.Timedelta(hours=4)).reindex(all_ts + pd.Timedelta(hours=1), method="ffill").fillna(1.0).to_numpy(float)

    is_weekend = np.asarray((all_ts.day_of_week >= 5) | ((all_ts.day_of_week == 4) & (all_ts.hour >= 22)), dtype=bool)
    is_us_hours = np.asarray((all_ts.day_of_week < 5) & (all_ts.hour >= 13) & (all_ts.hour < 21), dtype=bool)
    is_funding_hr = np.asarray(np.isin(all_ts.hour, [0, 8, 16]), dtype=bool)

    wknd_75_vol = vol_mat.copy()
    wknd_75_vol[:, is_weekend] /= 0.75  # scales risk & slot size by 0.75x on both LONG and SHORT during thin weekends
    wknd_85_vol = vol_mat.copy()
    wknd_85_vol[:, is_weekend] /= 0.85

    us_boost_adx = adx_mat.copy()
    us_boost_adx[:, is_us_hours] *= 1.08

    no_fund_es = es_mat.copy()
    no_fund_es[:, is_funding_hr] = 0

    scenarios = [
        ("0. Current Champion (ER72<=0.355 + 4R TP)", es_mat, estop_mat, adx_mat, vol_mat),
        ("1. + Liquidation Cluster SL Stop-Hunt Buffer", es_mat, nudged_stop_mat, adx_mat, vol_mat),
        ("2. + Weekend Thin-Liquidity 0.75x Size Trim", es_mat, estop_mat, adx_mat, wknd_75_vol),
        ("3. + Weekend Thin-Liquidity 0.85x Size Trim", es_mat, estop_mat, adx_mat, wknd_85_vol),
        ("4. + US Session Priority Tilt", es_mat, estop_mat, us_boost_adx, vol_mat),
        ("5. + Blanket Skip All 00/08/16 UTC Bars", no_fund_es, estop_mat, adx_mat, vol_mat),
        ("6. Combo: Liq Cluster SL Buffer + Weekend 0.85x", es_mat, nudged_stop_mat, adx_mat, wknd_85_vol),
    ]

    print(f"\n=== Tier 1/2 Validation: Liquidation Clusters & Session Timing ({m_pairs} pairs in {time.perf_counter()-t0:.2f}s) ===")
    for lbl, es_m, sl_m, adx_m, v_m in scenarios:
        eq, tr_p, _, _ = jit_simulate_portfolio_partial_tp(
            open_mat, high_mat, low_mat, close_mat, valid_mat,
            es_m, ep_mat, sl_m, exm_mat, adx_m, v_m, base_alt_scale,
            4.0, 0.20, True, 0.0003, 0.00065,
        )
        ret = (eq[-1] - 1000.0) / 10.0
        pks = np.maximum.accumulate(eq)
        mdd = float(np.max((pks - eq) / pks)) * 100.0
        deq = eq[::24]
        dr = np.diff(deq) / deq[:-1]
        shp = float(np.mean(dr) / np.std(dr, ddof=1) * np.sqrt(365.0))
        pf = float(np.sum(tr_p[tr_p > 0]) / np.sum(np.abs(tr_p[tr_p <= 0])))
        mc = stationary_block_bootstrap_mc(eq, n_paths=2000, avg_block_len=14.0)
        dsr = deflated_sharpe_ratio(dr, n_trials=28)
        print(f"  {lbl:<48} | 3Y:{ret:>+7.1f}% | DD:{mdd:>5.1f}% | Shp:{shp:>4.2f} | PF:{pf:>5.3f} | MC95:{mc.p95_max_dd_pct:>5.1f}% | DSR:{dsr:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
