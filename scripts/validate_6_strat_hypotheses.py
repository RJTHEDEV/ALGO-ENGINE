"""3-Year Zero-Lookahead Numba Tournament Across 6 Unexplored Strategy Hypotheses.

Evaluates each hypothesis standalone AND combined on BOTH:
  A) Active 40-Pair Watchlist (2023-12 -> 2026-12)
  B) Mature 26-Pair 3-Year Conservative Floor (2023-12 -> 2026-12)

Hypotheses:
  1. Dead-Money Time-Stop (Stale Slot Recycling)
  2. Asymmetric SHORT vs LONG Climax Exit Geometry
  3. Breakout Volume-Surge Filter & Conviction Boost
  4. BTC 4h Macro Bull-Market SHORT Shield
  5. Top-of-Hour (:00) Composite Breakout Freshness Tie-Breaker
  6. Volatility-Squeeze (ATR14 / ATR72 Compression) Sizing & Expansion Veto
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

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
from strategy.crypto_algos import _resample_ohlcv
from strategy.universe_rotator import jit_efficiency_ratio_series


@njit(cache=True)
def jit_trailing_vol_ratio(vol: np.ndarray, window: int = 20) -> np.ndarray:
    """Causal volume surge ratio: vol[t] / mean(vol[t-window : t])."""
    n = len(vol)
    out = np.ones(n, dtype=np.float64)
    for t in range(window, n):
        s = 0.0
        for k in range(t - window, t):
            s += vol[k]
        avg = s / float(window)
        if avg > 1e-12:
            out[t] = vol[t] / avg
    return out


@njit(cache=True)
def jit_simulate_6_hypotheses(
    open_mat: np.ndarray,
    high_mat: np.ndarray,
    low_mat: np.ndarray,
    close_mat: np.ndarray,
    valid_mat: np.ndarray,
    entry_side_mat: np.ndarray,
    entry_pod_mat: np.ndarray,
    entry_stop_mat: np.ndarray,
    exit_mask_mat: np.ndarray,
    score_mat: np.ndarray,
    vol_mat: np.ndarray,
    vol_ratio_mat: np.ndarray,
    squeeze_mat: np.ndarray,
    alt_long_scale_vec: np.ndarray,
    alt_short_scale_vec: np.ndarray,
    # H1: Dead-money time stop
    stale_hours: int,             # 0 = disabled; e.g. 16, 24, 30
    stale_max_peak_r: float,      # e.g. 0.60 or 0.75
    stale_max_cur_r: float,       # e.g. 0.25
    # H2: Asymmetric SHORT vs LONG climax TPs
    long_tp1_r: float,
    long_tp1_frac: float,
    long_tp2_r: float,
    long_tp2_frac: float,
    short_tp1_r: float,
    short_tp1_frac: float,
    short_tp2_r: float,
    short_tp2_frac: float,
    # H3: Volume filter / surge sizing
    min_vol_ratio: float,         # 0.0 = disabled; e.g. 0.55 or 0.65
    vol_surge_sizing: bool,       # True = 1.15x on >=1.8x vol, 0.80x on <0.75x vol
    # H6: Volatility squeeze sizing / expansion veto
    squeeze_sizing: bool,         # True = 1.18x when ATR14/ATR72 <= 0.82, 0.85x when >= 1.25
    max_squeeze_ratio: float,     # 99.0 = disabled; e.g. 1.40 veto
) -> tuple[np.ndarray, np.ndarray]:
    m_pairs, n_bars = close_mat.shape
    cash = 1_000.0
    peak_eq = 1_000.0
    equity_curve = np.full(n_bars, 1_000.0, dtype=np.float64)

    pos_side = np.zeros(m_pairs, dtype=np.int8)
    pos_pod = np.zeros(m_pairs, dtype=np.int8)
    pos_qty = np.zeros(m_pairs, dtype=np.float64)
    pos_entry = np.zeros(m_pairs, dtype=np.float64)
    pos_stop = np.zeros(m_pairs, dtype=np.float64)
    pos_init_r = np.zeros(m_pairs, dtype=np.float64)
    pos_tp1 = np.zeros(m_pairs, dtype=np.bool_)
    pos_tp2 = np.zeros(m_pairs, dtype=np.bool_)
    pos_bars_held = np.zeros(m_pairs, dtype=np.int32)
    pos_peak_r = np.zeros(m_pairs, dtype=np.float64)
    pos_realized_acc = np.zeros(m_pairs, dtype=np.float64)

    pend_action = np.zeros(m_pairs, dtype=np.int8)
    pend_pod = np.zeros(m_pairs, dtype=np.int8)
    pend_stop = np.zeros(m_pairs, dtype=np.float64)

    max_trades = max(2048, m_pairs * (n_bars // 4 + 16))
    trade_pnls = np.empty(max_trades, dtype=np.float64)
    t_count = 0

    cand_pairs = np.empty(m_pairs, dtype=np.int32)
    cand_scores = np.empty(m_pairs, dtype=np.float64)
    maker_fee = 0.0003
    taker_fee = 0.00065

    for t in range(1, n_bars):
        # 1. Execute pending FLAT / STALE exits at bar open
        for p in range(m_pairs):
            if pend_action[p] == 99 and pos_side[p] != 0 and valid_mat[p, t]:
                side = pos_side[p]
                fill_px = open_mat[p, t]
                xfee = pos_qty[p] * fill_px * maker_fee
                leg_net = side * pos_qty[p] * (fill_px - pos_entry[p]) - xfee
                cash += leg_net
                tot_net = pos_realized_acc[p] + leg_net
                if t_count < max_trades:
                    trade_pnls[t_count] = tot_net
                    t_count += 1
                pos_side[p] = 0
                pos_qty[p] = 0.0
                pos_tp1[p] = False
                pos_tp2[p] = False
                pos_bars_held[p] = 0
                pos_peak_r[p] = 0.0
                pos_realized_acc[p] = 0.0
                pend_action[p] = 0

        open_count, long_count, short_count = 0, 0, 0
        gross_notional, upl_open = 0.0, 0.0
        for p in range(m_pairs):
            if pos_side[p] != 0:
                px = open_mat[p, t] if valid_mat[p, t] else close_mat[p, t - 1]
                upl_open += pos_side[p] * pos_qty[p] * (px - pos_entry[p])
                gross_notional += pos_qty[p] * px
                open_count += 1
                if pos_side[p] == 1:
                    long_count += 1
                else:
                    short_count += 1
        eq_now = max(1e-6, cash + upl_open)
        if eq_now > peak_eq:
            peak_eq = eq_now
        dd_scale = 0.50 if ((peak_eq - eq_now) / peak_eq >= 0.05) else 1.0

        # 2. Rank & enter pending setups
        n_cand = 0
        for p in range(m_pairs):
            act = pend_action[p]
            if (act == 1 or act == -1) and pos_side[p] == 0 and valid_mat[p, t]:
                vr = vol_ratio_mat[p, t - 1]
                sq = squeeze_mat[p, t - 1]
                if vr >= min_vol_ratio and sq <= max_squeeze_ratio:
                    cand_pairs[n_cand] = p
                    cand_scores[n_cand] = score_mat[p, t - 1]
                    n_cand += 1
            pend_action[p] = 0

        for a in range(1, n_cand):
            kp, ks = cand_pairs[a], cand_scores[a]
            b = a - 1
            while b >= 0 and cand_scores[b] < ks:
                cand_pairs[b + 1], cand_scores[b + 1] = cand_pairs[b], cand_scores[b]
                b -= 1
            cand_pairs[b + 1], cand_scores[b + 1] = kp, ks

        for c_i in range(n_cand):
            if open_count >= 3:
                break
            p = cand_pairs[c_i]
            side = entry_side_mat[p, t - 1]
            if (side == 1 and long_count >= 2) or (side == -1 and short_count >= 2):
                continue
            fill_px = open_mat[p, t]
            sl_px = pend_stop[p]
            stop_dist = (fill_px - sl_px) if side == 1 else (sl_px - fill_px)
            if fill_px <= 0.0 or stop_dist <= fill_px * 0.001:
                continue

            vol_mult = min(1.50, max(0.50, 0.55 / max(vol_mat[p, t - 1], 0.15)))
            macro_dir_scale = alt_long_scale_vec[t - 1] if side == 1 else alt_short_scale_vec[t - 1]
            if macro_dir_scale <= 0.01:
                continue

            extra_mult = 1.0
            if vol_surge_sizing:
                vr = vol_ratio_mat[p, t - 1]
                if vr >= 1.80:
                    extra_mult *= 1.15
                elif vr < 0.75:
                    extra_mult *= 0.80
            if squeeze_sizing:
                sq = squeeze_mat[p, t - 1]
                if sq <= 0.82:
                    extra_mult *= 1.18
                elif sq >= 1.25:
                    extra_mult *= 0.85

            eff_scale = dd_scale * vol_mult * macro_dir_scale * extra_mult
            raw_notional = (eq_now * 0.03 * eff_scale) / (stop_dist / fill_px)
            hard_slot = eq_now * 0.90
            slot_cap = min(hard_slot, hard_slot * eff_scale)
            rem_gross = max(0.0, eq_now * 3.0 - gross_notional)
            notional = min(raw_notional, min(slot_cap, rem_gross))
            if notional <= eq_now * 0.02:
                continue

            qty = notional / fill_px
            efee = notional * maker_fee
            cash -= efee
            pos_side[p] = side
            pos_pod[p] = pend_pod[p]
            pos_qty[p] = qty
            pos_entry[p] = fill_px
            pos_stop[p] = sl_px
            pos_init_r[p] = stop_dist
            pos_tp1[p] = False
            pos_tp2[p] = False
            pos_bars_held[p] = 0
            pos_peak_r[p] = 0.0
            pos_realized_acc[p] = -efee
            gross_notional += notional
            open_count += 1
            if side == 1:
                long_count += 1
            else:
                short_count += 1

        # 3. Intrabar SL first, then Asymmetric Stage-1 / Stage-2 Climax TPs
        for p in range(m_pairs):
            side = pos_side[p]
            if side == 0 or not valid_mat[p, t]:
                continue
            hit_sl = False
            fill_px = pos_stop[p]
            if side == 1 and low_mat[p, t] <= pos_stop[p]:
                hit_sl = True
                fill_px = open_mat[p, t] if open_mat[p, t] < pos_stop[p] else pos_stop[p]
            elif side == -1 and high_mat[p, t] >= pos_stop[p]:
                hit_sl = True
                fill_px = open_mat[p, t] if open_mat[p, t] > pos_stop[p] else pos_stop[p]

            if hit_sl:
                xfee = pos_qty[p] * fill_px * taker_fee
                gross = side * pos_qty[p] * (fill_px - pos_entry[p])
                cash += gross - xfee
                tot_net = pos_realized_acc[p] + gross - xfee
                if t_count < max_trades:
                    trade_pnls[t_count] = tot_net
                    t_count += 1
                pos_side[p] = 0
                pos_qty[p] = 0.0
                pos_tp1[p] = False
                pos_tp2[p] = False
                pos_bars_held[p] = 0
                pos_peak_r[p] = 0.0
                pos_realized_acc[p] = 0.0
                continue

            pos_bars_held[p] += 1
            bar_best_r = (
                (high_mat[p, t] - pos_entry[p]) / pos_init_r[p]
                if side == 1
                else (pos_entry[p] - low_mat[p, t]) / pos_init_r[p]
            )
            if bar_best_r > pos_peak_r[p]:
                pos_peak_r[p] = bar_best_r

            t1_r = long_tp1_r if side == 1 else short_tp1_r
            t1_f = long_tp1_frac if side == 1 else short_tp1_frac
            t2_r = long_tp2_r if side == 1 else short_tp2_r
            t2_f = long_tp2_frac if side == 1 else short_tp2_frac

            if t1_r > 0.0 and not pos_tp1[p]:
                tp1_px = (pos_entry[p] + t1_r * pos_init_r[p]) if side == 1 else (pos_entry[p] - t1_r * pos_init_r[p])
                if (side == 1 and high_mat[p, t] >= tp1_px) or (side == -1 and low_mat[p, t] <= tp1_px):
                    pos_tp1[p] = True
                    if t1_f > 0.0:
                        cq = pos_qty[p] * t1_f
                        pf = cq * tp1_px * maker_fee
                        pg = side * cq * (tp1_px - pos_entry[p])
                        cash += pg - pf
                        pos_realized_acc[p] += pg - pf
                        pos_qty[p] -= cq
                    be_px = pos_entry[p] * (1.0012 if side == 1 else 0.9988)
                    if (side == 1 and be_px > pos_stop[p]) or (side == -1 and be_px < pos_stop[p]):
                        pos_stop[p] = be_px

            if t2_r > 0.0 and pos_tp1[p] and not pos_tp2[p]:
                tp2_px = (pos_entry[p] + t2_r * pos_init_r[p]) if side == 1 else (pos_entry[p] - t2_r * pos_init_r[p])
                if (side == 1 and high_mat[p, t] >= tp2_px) or (side == -1 and low_mat[p, t] <= tp2_px):
                    pos_tp2[p] = True
                    cq2 = pos_qty[p] * t2_f
                    pf2 = cq2 * tp2_px * maker_fee
                    pg2 = side * cq2 * (tp2_px - pos_entry[p])
                    cash += pg2 - pf2
                    pos_realized_acc[p] += pg2 - pf2
                    pos_qty[p] -= cq2

        # 4. End-of-bar MTM, Dead-Money Time-Stop & next-bar signals
        upl_close = 0.0
        for p in range(m_pairs):
            side = pos_side[p]
            if side != 0:
                upl_close += side * pos_qty[p] * (close_mat[p, t] - pos_entry[p])
                if valid_mat[p, t]:
                    mask = exit_mask_mat[p, t]
                    should_exit = False
                    if pos_pod[p] == 1:
                        if (side == 1 and (mask & 1) != 0) or (side == -1 and (mask & 2) != 0):
                            should_exit = True
                    else:
                        if (side == 1 and (mask & 4) != 0) or (side == -1 and (mask & 8) != 0):
                            should_exit = True
                    # H1: Dead-money stale slot recycling
                    if not should_exit and stale_hours > 0 and pos_bars_held[p] >= stale_hours:
                        cur_r_c = (side * (close_mat[p, t] - pos_entry[p])) / max(pos_init_r[p], 1e-12)
                        if pos_peak_r[p] < stale_max_peak_r and cur_r_c < stale_max_cur_r:
                            should_exit = True
                    if should_exit:
                        pend_action[p] = 99
            elif valid_mat[p, t] and entry_side_mat[p, t] != 0:
                pend_action[p] = entry_side_mat[p, t]
                pend_pod[p] = entry_pod_mat[p, t]
                pend_stop[p] = entry_stop_mat[p, t]

        eq_close = max(1e-6, cash + upl_close)
        equity_curve[t] = eq_close
        if eq_close > peak_eq:
            peak_eq = eq_close

    return equity_curve, trade_pnls[:t_count]


def build_pair_features(df: pd.DataFrame, cfg: FastJITBacktestConfig) -> dict[str, Any]:
    ltf = standardize_ohlcv_df(df)
    o = ltf["open"].to_numpy(float)
    h = ltf["high"].to_numpy(float)
    l = ltf["low"].to_numpy(float)
    c = ltf["close"].to_numpy(float)
    v = ltf["volume"].to_numpy(float)
    ltf_st, ltf_dir = jit_supertrend(h, l, c, 10, cfg.st_multiplier)
    htf = _resample_ohlcv(ltf, "4h", drop_incomplete=False).reset_index(drop=True)
    hh, hl, hc = htf["high"].to_numpy(float), htf["low"].to_numpy(float), htf["close"].to_numpy(float)
    _, htf_st_dir = jit_supertrend(hh, hl, hc, 10, cfg.st_multiplier)
    htf_idx = (
        np.searchsorted(
            (htf["timestamp"] + pd.Timedelta(hours=4)).astype("int64").to_numpy(),
            (ltf["timestamp"] + pd.Timedelta(hours=1)).astype("int64").to_numpy(),
            side="right",
        )
        - 1
    ).astype(np.int64)
    es, ep, estop, exm, adx_s = _jit_build_pair_signals(
        c, ltf_st, ltf_dir, jit_atr(h, l, c, 14), jit_ema(c, 20), jit_atr(h, l, c, 22),
        *jit_rolling_extrema(h, l, 22), htf_st_dir, jit_adx(hh, hl, hc, 14),
        np.where(jit_ema(hc, 10) > jit_ema(hc, 30), 1, -1).astype(np.int8), htf_idx, cfg.adx_threshold,
    )
    er72 = jit_efficiency_ratio_series(c, 72)
    es[er72 > 0.355] = 0
    rvol = jit_realized_ann_vol(c, 48, 8760.0)
    vratio = jit_trailing_vol_ratio(v, 20)
    atr14 = jit_atr(h, l, c, 14)
    atr72 = jit_atr(h, l, c, 72)
    squeeze = np.where(atr72 > 1e-12, atr14 / np.maximum(atr72, 1e-12), 1.0)
    adx_slope = np.zeros_like(adx_s)
    adx_slope[4:] = adx_s[4:] - adx_s[:-4]
    return {
        "df": ltf, "o": o, "h": h, "l": l, "c": c,
        "es": es, "ep": ep, "estop": estop, "exm": exm,
        "adx": adx_s, "er72": er72, "rvol": rvol,
        "vratio": vratio, "squeeze": squeeze, "adx_slope": adx_slope,
    }


def evaluate_universe(title: str, pair_cache: dict[str, dict[str, Any]], syms: list[str], btc_df: pd.DataFrame, eth_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    all_ts = pd.DatetimeIndex(sorted({ts for s in syms for ts in pair_cache[s]["df"]["timestamp"]}))
    n_bars, m_pairs = len(all_ts), len(syms)
    ts_to_col = pd.Series(np.arange(n_bars, dtype=np.int64), index=all_ts)

    open_mat, high_mat, low_mat, close_mat = (np.zeros((m_pairs, n_bars)) for _ in range(4))
    valid_mat = np.zeros((m_pairs, n_bars), dtype=np.bool_)
    es_mat, ep_mat, exm_mat = (np.zeros((m_pairs, n_bars), dtype=np.int8) for _ in range(3))
    estop_mat, adx_mat, er_mat, vr_mat, sq_mat, slope_mat = (np.zeros((m_pairs, n_bars)) for _ in range(6))
    vol_mat = np.full((m_pairs, n_bars), 0.55)
    vr_mat.fill(1.0)
    sq_mat.fill(1.0)

    for p, sym in enumerate(syms):
        pc = pair_cache[sym]
        cols = ts_to_col.reindex(pd.DatetimeIndex(pc["df"]["timestamp"])).to_numpy(dtype=np.int64)
        open_mat[p, cols], high_mat[p, cols], low_mat[p, cols], close_mat[p, cols] = pc["o"], pc["h"], pc["l"], pc["c"]
        valid_mat[p, cols] = True
        es_mat[p, cols], ep_mat[p, cols], estop_mat[p, cols], exm_mat[p, cols] = pc["es"], pc["ep"], pc["estop"], pc["exm"]
        adx_mat[p, cols], er_mat[p, cols], vr_mat[p, cols], sq_mat[p, cols], slope_mat[p, cols] = (
            pc["adx"], pc["er72"], pc["vratio"], pc["squeeze"], pc["adx_slope"]
        )
        vol_mat[p, cols] = pc["rvol"]
        last_c = pc["c"][0]
        for t in range(n_bars):
            if valid_mat[p, t]:
                last_c = close_mat[p, t]
            else:
                close_mat[p, t] = last_c

    btc_s = standardize_ohlcv_df(btc_df).set_index("timestamp")["close"]
    eth_s = standardize_ohlcv_df(eth_df).set_index("timestamp")["close"]
    r_4h = (eth_s / btc_s).dropna().resample("4h").last().dropna()
    alt_long_vec = (
        pd.Series(np.where(r_4h < r_4h.ewm(span=50, adjust=False).mean() * 0.998, 0.50, 1.0), index=r_4h.index + pd.Timedelta(hours=4))
        .reindex(all_ts + pd.Timedelta(hours=1), method="ffill").fillna(1.0).to_numpy(float)
    )

    btc_4h = btc_s.dropna().resample("4h").last().dropna()
    btc_ema50 = btc_4h.ewm(span=50, adjust=False).mean()
    short_neutral = np.ones(n_bars, dtype=np.float64)
    short_h4a = (
        pd.Series(np.where(btc_4h > btc_ema50 * 1.005, 0.50, 1.0), index=btc_4h.index + pd.Timedelta(hours=4))
        .reindex(all_ts + pd.Timedelta(hours=1), method="ffill").fillna(1.0).to_numpy(float)
    )
    short_h4b = (
        pd.Series(
            np.where(btc_4h > btc_ema50 * 1.005, 0.65, np.where(btc_4h < btc_ema50 * 0.990, 1.12, 1.0)),
            index=btc_4h.index + pd.Timedelta(hours=4),
        )
        .reindex(all_ts + pd.Timedelta(hours=1), method="ffill").fillna(1.0).to_numpy(float)
    )
    short_h4c = (
        pd.Series(np.where(btc_4h > btc_ema50 * 1.030, 0.0, 1.0), index=btc_4h.index + pd.Timedelta(hours=4))
        .reindex(all_ts + pd.Timedelta(hours=1), method="ffill").fillna(1.0).to_numpy(float)
    )

    is_weekend = np.asarray((all_ts.day_of_week >= 5) | ((all_ts.day_of_week == 4) & (all_ts.hour >= 22)), dtype=bool)
    vol_mat[:, is_weekend] /= 0.85

    # Alternative :00 tie-breaker score matrices (H5)
    score_adx = adx_mat
    score_h5a = adx_mat * np.maximum(0.10, 1.0 - er_mat) * np.clip(np.sqrt(np.maximum(vr_mat, 0.1)), 0.65, 2.0)
    score_h5b = adx_mat + 2.5 * slope_mat + 3.5 * np.clip(vr_mat, 0.5, 2.2)
    score_h5c = (1.0 - er_mat) * 100.0 + 0.4 * adx_mat

    scenarios = [
        ("0. Current Champion (Baseline)",               score_adx, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, False, 99.0),
        ("H1a. Stale Stop (16h, peak<0.6R, cur<0.25R)",  score_adx, short_neutral, 16, 0.60, 0.25, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, False, 99.0),
        ("H1b. Stale Stop (24h, peak<0.75R, cur<0.3R)",  score_adx, short_neutral, 24, 0.75, 0.30, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, False, 99.0),
        ("H1c. Stale Stop (30h, peak<1.0R, cur<0.25R)",  score_adx, short_neutral, 30, 1.00, 0.25, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, False, 99.0),
        ("H2a. Fast SHORT TP (+2.5R 30% / +4.5R 30%)",   score_adx, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 2.5, 0.30, 4.5, 0.30, 0.00, False, False, 99.0),
        ("H2b. Fast SHORT TP (+3.0R 25% / +5.5R 25%)",   score_adx, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 3.0, 0.25, 5.5, 0.25, 0.00, False, False, 99.0),
        ("H2c. Fast SHORT TP (+2.5R 40% / +5.0R 30%)",   score_adx, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 2.5, 0.40, 5.0, 0.30, 0.00, False, False, 99.0),
        ("H3a. Ghost-Volume Veto (vol >= 0.65x 20h)",    score_adx, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.65, False, False, 99.0),
        ("H3b. Ghost-Volume Veto (vol >= 0.50x 20h)",    score_adx, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.50, False, False, 99.0),
        ("H3c. Volume-Surge Sizing (1.15x >=1.8x vol)",  score_adx, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, True,  False, 99.0),
        ("H4a. BTC 4h Bull SHORT Trim (0.50x >EMA50)",   score_adx, short_h4a,     0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, False, 99.0),
        ("H4b. BTC 4h SHORT Tilt (0.65x bull/1.12x br)", score_adx, short_h4b,     0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, False, 99.0),
        ("H4c. BTC 4h Raging Bull SHORT Veto (>+3%)",    score_adx, short_h4c,     0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, False, 99.0),
        ("H5a. Ranker: ADX x Coil(1-ER) x sqrt(Vol)",    score_h5a, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, False, 99.0),
        ("H5b. Ranker: ADX + 2.5*Slope + 3.5*Vol",       score_h5b, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, False, 99.0),
        ("H5c. Ranker: Tightest Coil (1-ER)*100 + ADX",  score_h5c, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, False, 99.0),
        ("H6a. ATR Squeeze Multiplier (ATR14/72<=0.82)", score_adx, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, True,  99.0),
        ("H6b. ATR Over-Expansion Veto (ATR14/72>1.35)", score_adx, short_neutral, 0,  0.00, 0.00, 4.0, 0.20, 7.0, 0.25, 4.0, 0.20, 7.0, 0.25, 0.00, False, False, 1.35),
    ]

    print(f"\n=== {title} ({len(syms)} Pairs) ===", flush=True)
    out_metrics: dict[str, dict[str, float]] = {}
    for (
        name, sc_m, sh_v, st_h, st_pk, st_cr,
        lt1r, lt1f, lt2r, lt2f, st1r, st1f, st2r, st2f,
        min_vr, vs_sz, sq_sz, max_sq,
    ) in scenarios:
        eq, pnls = jit_simulate_6_hypotheses(
            open_mat, high_mat, low_mat, close_mat, valid_mat,
            es_mat, ep_mat, estop_mat, exm_mat, sc_m, vol_mat, vr_mat, sq_mat,
            alt_long_vec, sh_v,
            st_h, st_pk, st_cr,
            lt1r, lt1f, lt2r, lt2f, st1r, st1f, st2r, st2f,
            min_vr, vs_sz, sq_sz, max_sq,
        )
        ret = (eq[-1] - 1000.0) / 10.0
        n = len(eq)
        y1 = (eq[n // 3] / eq[0] - 1.0) * 100.0
        y2 = (eq[2 * n // 3] / eq[n // 3] - 1.0) * 100.0
        y3 = (eq[-1] / eq[2 * n // 3] - 1.0) * 100.0
        pks = np.maximum.accumulate(eq)
        mdd = float(np.max((pks - eq) / np.maximum(pks, 1e-9))) * 100.0
        deq = eq[::24]
        dr = np.diff(deq) / np.maximum(deq[:-1], 1e-9)
        shp = float(np.mean(dr) / max(np.std(dr, ddof=1), 1e-12) * np.sqrt(365.0))
        pf = float(np.sum(pnls[pnls > 0]) / max(np.sum(np.abs(pnls[pnls <= 0])), 1e-9))
        mc = stationary_block_bootstrap_mc(eq, n_paths=1500, avg_block_len=14.0)
        dsr = deflated_sharpe_ratio(dr, n_trials=len(scenarios))
        out_metrics[name] = {"ret": ret, "mdd": mdd, "mc95": mc.p95_max_dd_pct, "shp": shp, "pf": pf}
        print(
            f"  {name:<47} | 3Y:{ret:+8.1f}% (Y1:{y1:+5.0f}% Y2:{y2:+4.0f}% Y3:{y3:+6.0f}%) | "
            f"DD:{mdd:5.2f}% MC95:{mc.p95_max_dd_pct:5.2f}% | Shp:{shp:5.3f} DSR:{dsr:.3f} | PF:{pf:5.3f} | Trd:{len(pnls)}",
            flush=True,
        )
    return out_metrics


def main() -> int:
    t0 = time.perf_counter()
    store_3y = ParquetBarStore(ROOT / "data_store/parquet_3y")
    alt_store = ParquetBarStore(ROOT / "data_store/parquet")
    entries = load_watchlist(ROOT / "config/watchlist.yaml")
    cfg = FastJITBacktestConfig()
    btc_df = store_3y.load_dataframe(Instrument(symbol="BTCUSDT", asset_class=AssetClass.CRYPTO_PERP), "1h")
    eth_df = store_3y.load_dataframe(Instrument(symbol="ETHUSDT", asset_class=AssetClass.CRYPTO_PERP), "1h")

    pair_cache: dict[str, dict[str, Any]] = {}
    for e in entries:
        df = store_3y.load_dataframe(e.instrument, "1h")
        if df.empty:
            df = alt_store.load_dataframe(e.instrument, "1h")
        if len(df) >= 500:
            pair_cache[e.instrument.symbol] = build_pair_features(df, cfg)

    all_40 = sorted(pair_cache.keys())
    mature_26 = sorted(s for s in all_40 if len(pair_cache[s]["df"]) >= 24_000)

    m40 = evaluate_universe("Active 40-Pair Watchlist", pair_cache, all_40, btc_df, eth_df)
    m26 = evaluate_universe("Mature 26-Pair 3-Year Floor", pair_cache, mature_26, btc_df, eth_df)

    base40, base26 = m40["0. Current Champion (Baseline)"], m26["0. Current Champion (Baseline)"]
    print("\n=== STRICT DUAL-UNIVERSE WINNERS (Beat Baseline Sharpe OR Calmar on BOTH 40-Pair & 26-Pair Floor) ===", flush=True)
    for k in m40:
        if k.startswith("0."):
            continue
        r40, r26 = m40[k], m26[k]
        win40 = (r40["shp"] > base40["shp"]) or (r40["ret"] / r40["mdd"] > base40["ret"] / base40["mdd"])
        win26 = (r26["shp"] > base26["shp"]) or (r26["ret"] / r26["mdd"] > base26["ret"] / base26["mdd"])
        if win40 and win26:
            print(
                f"  [WINNER] {k:<44} | 40p: {r40['ret']:+7.1f}% (Shp {r40['shp']:.3f}, DD {r40['mdd']:.1f}%) | "
                f"26p: {r26['ret']:+6.1f}% (Shp {r26['shp']:.3f}, DD {r26['mdd']:.1f}%)",
                flush=True,
            )
    print(f"\nFinished 36 three-year portfolio runs in {time.perf_counter() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
