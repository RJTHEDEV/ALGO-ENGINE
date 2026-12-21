"""3-Year Zero-Lookahead & Monte Carlo Validation for Revolutionary Step 3: Partial TP Scale-Out.

Tests partial profit banking (25%, 35%, 50%) across R-multiples (+1.25R, +1.50R, +2.00R, +2.50R)
with and without runner breakeven locks on 24 mature 3-year pairs via Numba LLVM-JIT.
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
from strategy.crypto_algos import _resample_ohlcv
from strategy.universe_rotator import jit_efficiency_ratio_series


@njit(cache=True)
def jit_simulate_portfolio_partial_tp(
    open_mat: np.ndarray,
    high_mat: np.ndarray,
    low_mat: np.ndarray,
    close_mat: np.ndarray,
    valid_mat: np.ndarray,
    entry_side_mat: np.ndarray,
    entry_pod_mat: np.ndarray,
    entry_stop_mat: np.ndarray,
    exit_mask_mat: np.ndarray,
    adx_mat: np.ndarray,
    vol_mat: np.ndarray,
    alt_long_scale_vec: np.ndarray,
    tp_r_mult: float,
    tp_fraction: float,
    lock_be: bool,
    maker_fee_frac: float,
    taker_stop_fee_frac: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Portfolio kernel supporting intrabar +R partial scale-out and runner breakeven SL ratcheting."""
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
    pos_scaled = np.zeros(m_pairs, dtype=np.bool_)
    pos_realized_acc = np.zeros(m_pairs, dtype=np.float64)

    pend_action = np.zeros(m_pairs, dtype=np.int8)
    pend_pod = np.zeros(m_pairs, dtype=np.int8)
    pend_stop = np.zeros(m_pairs, dtype=np.float64)

    max_trades = max(1024, m_pairs * (n_bars // 4 + 16))
    trade_pnls = np.empty(max_trades, dtype=np.float64)
    t_count = 0
    win_count = 0

    cand_pairs = np.empty(m_pairs, dtype=np.int32)
    cand_scores = np.empty(m_pairs, dtype=np.float64)

    for t in range(1, n_bars):
        # 1. Execute pending FLAT exits at bar open
        for p in range(m_pairs):
            if pend_action[p] == 99 and pos_side[p] != 0 and valid_mat[p, t]:
                side = pos_side[p]
                fill_px = open_mat[p, t]
                xfee = pos_qty[p] * fill_px * maker_fee_frac
                leg_net = side * pos_qty[p] * (fill_px - pos_entry[p]) - xfee
                cash += side * pos_qty[p] * (fill_px - pos_entry[p]) - xfee
                tot_trade_net = pos_realized_acc[p] + leg_net
                if t_count < max_trades:
                    trade_pnls[t_count] = tot_trade_net
                    if tot_trade_net > 0.0:
                        win_count += 1
                    t_count += 1
                pos_side[p] = 0
                pos_qty[p] = 0.0
                pos_scaled[p] = False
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
                cand_pairs[n_cand] = p
                cand_scores[n_cand] = adx_mat[p, t - 1]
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
            eff_scale = dd_scale * vol_mult * (alt_long_scale_vec[t - 1] if side == 1 else 1.0)
            raw_notional = (eq_now * 0.03 * eff_scale) / (stop_dist / fill_px)
            hard_slot = eq_now * 0.75
            slot_cap = min(hard_slot, hard_slot * eff_scale)
            rem_gross = max(0.0, eq_now * 3.0 - gross_notional)
            notional = min(raw_notional, min(slot_cap, rem_gross))
            if notional <= eq_now * 0.02:
                continue

            qty = notional / fill_px
            efee = notional * maker_fee_frac
            cash -= efee
            pos_side[p] = side
            pos_pod[p] = pend_pod[p]
            pos_qty[p] = qty
            pos_entry[p] = fill_px
            pos_stop[p] = sl_px
            pos_init_r[p] = stop_dist
            pos_scaled[p] = False
            pos_realized_acc[p] = -efee
            gross_notional += notional
            open_count += 1
            if side == 1:
                long_count += 1
            else:
                short_count += 1

        # 3. Conservative intrabar check: check protective SL FIRST, then +R partial TP if survived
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
                xfee = pos_qty[p] * fill_px * taker_stop_fee_frac
                gross = side * pos_qty[p] * (fill_px - pos_entry[p])
                cash += gross - xfee
                tot_net = pos_realized_acc[p] + gross - xfee
                if t_count < max_trades:
                    trade_pnls[t_count] = tot_net
                    if tot_net > 0.0:
                        win_count += 1
                    t_count += 1
                pos_side[p] = 0
                pos_qty[p] = 0.0
                pos_scaled[p] = False
                pos_realized_acc[p] = 0.0
                continue

            # Check +R partial TP / BE lock
            if tp_r_mult > 0.0 and not pos_scaled[p]:
                tp_px = (pos_entry[p] + tp_r_mult * pos_init_r[p]) if side == 1 else (pos_entry[p] - tp_r_mult * pos_init_r[p])
                reached = (side == 1 and high_mat[p, t] >= tp_px) or (side == -1 and low_mat[p, t] <= tp_px)
                if reached:
                    pos_scaled[p] = True
                    if tp_fraction > 0.0:
                        close_q = pos_qty[p] * tp_fraction
                        pfee = close_q * tp_px * maker_fee_frac
                        pgross = side * close_q * (tp_px - pos_entry[p])
                        cash += pgross - pfee
                        pos_realized_acc[p] += pgross - pfee
                        pos_qty[p] -= close_q
                    if lock_be:
                        be_px = pos_entry[p] * (1.0012 if side == 1 else 0.9988)
                        if (side == 1 and be_px > pos_stop[p]) or (side == -1 and be_px < pos_stop[p]):
                            pos_stop[p] = be_px

        # 4. End-of-bar MTM & next-bar signals
        upl_close = 0.0
        for p in range(m_pairs):
            side = pos_side[p]
            if side != 0:
                upl_close += side * pos_qty[p] * (close_mat[p, t] - pos_entry[p])
                if valid_mat[p, t]:
                    mask = exit_mask_mat[p, t]
                    if pos_pod[p] == 1:
                        if (side == 1 and (mask & 1) != 0) or (side == -1 and (mask & 2) != 0):
                            pend_action[p] = 99
                    else:
                        if (side == 1 and (mask & 4) != 0) or (side == -1 and (mask & 8) != 0):
                            pend_action[p] = 99
            elif valid_mat[p, t] and entry_side_mat[p, t] != 0:
                pend_action[p] = entry_side_mat[p, t]
                pend_pod[p] = entry_pod_mat[p, t]
                pend_stop[p] = entry_stop_mat[p, t]

        eq_close = max(1e-6, cash + upl_close)
        equity_curve[t] = eq_close
        if eq_close > peak_eq:
            peak_eq = eq_close

    return equity_curve, trade_pnls[:t_count], t_count, win_count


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
    estop_mat, adx_mat = np.zeros((m_pairs, n_bars)), np.zeros((m_pairs, n_bars))
    vol_mat = np.full((m_pairs, n_bars), 0.55)

    for p, sym in enumerate(syms):
        ltf = cleaned[sym]
        cols = ts_to_col.reindex(pd.DatetimeIndex(ltf["timestamp"])).to_numpy(dtype=np.int64)
        o, h, l, c = ltf["open"].to_numpy(float), ltf["high"].to_numpy(float), ltf["low"].to_numpy(float), ltf["close"].to_numpy(float)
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
        open_mat[p, cols], high_mat[p, cols], low_mat[p, cols], close_mat[p, cols], valid_mat[p, cols] = o, h, l, c, True
        es_mat[p, cols], ep_mat[p, cols], estop_mat[p, cols], exm_mat[p, cols], adx_mat[p, cols] = es, ep, estop, exm, adx_s
        vol_mat[p, cols] = jit_realized_ann_vol(c, 48, 8760.0)
        last_c = c[0]
        for t in range(n_bars):
            if valid_mat[p, t]: last_c = close_mat[p, t]
            else: close_mat[p, t] = last_c

    r_4h = (standardize_ohlcv_df(eth_df).set_index("timestamp")["close"] / standardize_ohlcv_df(btc_df).set_index("timestamp")["close"]).dropna().resample("4h").last().dropna()
    alt_scale = pd.Series(np.where(r_4h < r_4h.ewm(span=50, adjust=False).mean() * 0.998, 0.50, 1.0), index=r_4h.index + pd.Timedelta(hours=4)).reindex(all_ts + pd.Timedelta(hours=1), method="ffill").fillna(1.0).to_numpy(float)

    grid = [
        ("0. Full Runner (0% Scale-Out, No Early BE)", 0.0, 0.0, False),
        ("1. Bank 25% @ +1.5R + BE Lock", 1.5, 0.25, True),
        ("2. Bank 35% @ +1.5R + BE Lock", 1.5, 0.35, True),
        ("3. Bank 50% @ +1.5R + BE Lock", 1.5, 0.50, True),
        ("4. Bank 25% @ +2.0R + BE Lock", 2.0, 0.25, True),
        ("5. Bank 35% @ +2.0R + BE Lock", 2.0, 0.35, True),
        ("6. Bank 35% @ +2.5R + BE Lock", 2.5, 0.35, True),
        ("7. Bank 25% @ +2.0R (No BE Choke, Keep Stop)", 2.0, 0.25, False),
        ("8. Bank 35% @ +2.5R (No BE Choke, Keep Stop)", 2.5, 0.35, False),
        ("9. Bank 25% @ +3.0R + BE Lock", 3.0, 0.25, True),
    ]

    print(f"\n=== Revolutionary Step 3: 3-Year Partial TP Scale-Out Validation ({m_pairs} pairs, precomp {time.perf_counter()-t0:.2f}s) ===")
    for lbl, r_m, frac, l_be in grid:
        eq, tr_p, n_tr, n_win = jit_simulate_portfolio_partial_tp(
            open_mat, high_mat, low_mat, close_mat, valid_mat,
            es_mat, ep_mat, estop_mat, exm_mat, adx_mat, vol_mat, alt_scale,
            r_m, frac, l_be, 0.0003, 0.00065,
        )
        ret = (eq[-1] - 1000.0) / 10.0
        pks = np.maximum.accumulate(eq)
        mdd = float(np.max((pks - eq) / pks)) * 100.0
        deq = eq[::24]
        dr = np.diff(deq) / deq[:-1]
        shp = float(np.mean(dr) / np.std(dr, ddof=1) * np.sqrt(365.0))
        pf = float(np.sum(tr_p[tr_p > 0]) / np.sum(np.abs(tr_p[tr_p <= 0])))
        wr = (n_win / n_tr * 100.0) if n_tr > 0 else 0.0
        mc = stationary_block_bootstrap_mc(eq, n_paths=2000, avg_block_len=14.0)
        dsr = deflated_sharpe_ratio(dr, n_trials=25)
        print(f"  {lbl:<44} | 3Y:{ret:>+7.1f}% | DD:{mdd:>5.1f}% | Shp:{shp:>4.2f} | PF:{pf:>5.3f} | Win:{wr:>4.1f}% | MC95:{mc.p95_max_dd_pct:>5.1f}% | DSR:{dsr:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
