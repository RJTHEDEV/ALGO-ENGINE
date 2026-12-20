"""Numba LLVM-JIT Sub-Second Portfolio Backtester, Block-Bootstrap Monte Carlo & Deflated Sharpe (Step 3).

Compiles causal indicator pipelines (ATR, ADX, EMA, Supertrend, Chandelier) and synchronized
multi-pair portfolio simulation directly to native machine code via ``@njit(cache=True)``
(100x-300x speedup over bar-by-bar Python object loops), paired with:
- Politis & Romano (1994) Stationary Block-Bootstrap Monte Carlo (preserving volatility clustering)
- Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (adjusting for skewness, kurtosis & multiple testing)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import kurtosis, norm, skew

from core.models import standardize_ohlcv_df
from strategy.crypto_algos import _resample_ohlcv


# ---------------------------------------------------------------------------
# 1. LLVM-JIT Causal Indicator Kernels (Exact 1:1 Match with strategy/crypto_algos.py)
# ---------------------------------------------------------------------------


@njit(cache=True)
def jit_ema(arr: np.ndarray, span: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (float(span) + 1.0)
    out[0] = arr[0]
    for i in range(1, n):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


@njit(cache=True)
def jit_ewm_alpha(arr: np.ndarray, alpha: float) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    out[0] = arr[0]
    one_minus = 1.0 - alpha
    for i in range(1, n):
        out[i] = alpha * arr[i] + one_minus * out[i - 1]
    return out


@njit(cache=True)
def jit_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    tr = np.empty(n, dtype=np.float64)
    if n == 0:
        return tr
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        m = hl if hl >= hc else hc
        tr[i] = m if m >= lc else lc
    return jit_ewm_alpha(tr, 1.0 / float(period))


@njit(cache=True)
def jit_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    plus_dm = np.zeros(n, dtype=np.float64)
    minus_dm = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        if up > dn and up > 0.0:
            plus_dm[i] = up
        if dn > up and dn > 0.0:
            minus_dm[i] = dn

    alpha = 1.0 / float(period)
    atr = jit_atr(high, low, close, period)
    sm_plus = jit_ewm_alpha(plus_dm, alpha)
    sm_minus = jit_ewm_alpha(minus_dm, alpha)

    dx = np.empty(n, dtype=np.float64)
    for i in range(n):
        sa = atr[i] if atr[i] > 1e-12 else 1e-12
        pdi = 100.0 * sm_plus[i] / sa
        mdi = 100.0 * sm_minus[i] / sa
        denom = pdi + mdi
        if denom <= 1e-12:
            dx[i] = 0.0
        else:
            dx[i] = 100.0 * abs(pdi - mdi) / denom
    return jit_ewm_alpha(dx, alpha)


@njit(cache=True)
def jit_supertrend(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int = 10,
    multiplier: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(close)
    st_line = np.zeros(n, dtype=np.float64)
    direction = np.ones(n, dtype=np.int8)
    if n == 0:
        return st_line, direction

    atr = jit_atr(high, low, close, period)
    final_upper = np.empty(n, dtype=np.float64)
    final_lower = np.empty(n, dtype=np.float64)

    hl0 = 0.5 * (high[0] + low[0])
    final_upper[0] = hl0 + multiplier * atr[0]
    final_lower[0] = hl0 - multiplier * atr[0]
    st_line[0] = final_lower[0]

    for i in range(1, n):
        hl2 = 0.5 * (high[i] + low[i])
        bu = hl2 + multiplier * atr[i]
        bl = hl2 - multiplier * atr[i]

        if bu < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = bu
        else:
            final_upper[i] = final_upper[i - 1]

        if bl > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = bl
        else:
            final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == 1:
            if close[i] < final_lower[i]:
                direction[i] = -1
                st_line[i] = final_upper[i]
            else:
                direction[i] = 1
                st_line[i] = final_lower[i]
        else:
            if close[i] > final_upper[i]:
                direction[i] = 1
                st_line[i] = final_lower[i]
            else:
                direction[i] = -1
                st_line[i] = final_upper[i]

    return st_line, direction


@njit(cache=True)
def jit_rolling_extrema(high: np.ndarray, low: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(high)
    rmax = np.full(n, np.nan, dtype=np.float64)
    rmin = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return rmax, rmin
    for i in range(window - 1, n):
        mx = high[i - window + 1]
        mn = low[i - window + 1]
        for j in range(i - window + 2, i + 1):
            if high[j] > mx:
                mx = high[j]
            if low[j] < mn:
                mn = low[j]
        rmax[i] = mx
        rmin[i] = mn
    return rmax, rmin


@njit(cache=True)
def jit_realized_ann_vol(close: np.ndarray, lookback: int = 48, bars_per_year: float = 8760.0) -> np.ndarray:
    n = len(close)
    vol = np.full(n, 0.55, dtype=np.float64)
    if n <= lookback + 1:
        return vol
    rets = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        prev = close[i - 1]
        rets[i] = (close[i] - prev) / prev if prev > 1e-12 else 0.0
    sqrt_ann = math.sqrt(bars_per_year)
    for i in range(lookback, n):
        s1 = 0.0
        for j in range(i - lookback + 1, i + 1):
            s1 += rets[j]
        mean = s1 / float(lookback)
        s2 = 0.0
        for j in range(i - lookback + 1, i + 1):
            d = rets[j] - mean
            s2 += d * d
        sd = math.sqrt(s2 / float(lookback - 1))
        vol[i] = max(0.10, sd * sqrt_ann)
    return vol


# ---------------------------------------------------------------------------
# 2. LLVM-JIT MultiPod v2 Signal Matrix & Synchronized Multi-Pair Portfolio Kernel
# ---------------------------------------------------------------------------


@njit(cache=True)
def _jit_build_pair_signals(
    close: np.ndarray,
    ltf_st: np.ndarray,
    ltf_dir: np.ndarray,
    atr14: np.ndarray,
    ema20: np.ndarray,
    atr22: np.ndarray,
    rmax22: np.ndarray,
    rmin22: np.ndarray,
    htf_st_dir: np.ndarray,
    htf_adx: np.ndarray,
    htf_bias: np.ndarray,
    htf_idx_for_ltf: np.ndarray,
    adx_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute causal Pod 1 & Pod 2 entry/exit triggers on a single pair's 1h series."""
    n = len(close)
    entry_side = np.zeros(n, dtype=np.int8)
    entry_pod = np.zeros(n, dtype=np.int8)
    entry_stop = np.zeros(n, dtype=np.float64)
    exit_mask_pod1 = np.zeros(n, dtype=np.int8)  # bit 1 = exit long, bit 2 = exit short
    exit_mask_pod2 = np.zeros(n, dtype=np.int8)
    adx_out = np.zeros(n, dtype=np.float64)

    for i in range(60, n):
        h_idx = htf_idx_for_ltf[i]
        if h_idx < 31:
            continue
        h_dir = htf_st_dir[h_idx]
        h_adx = htf_adx[h_idx]
        h_b = htf_bias[h_idx]
        c_now = close[i]
        adx_out[i] = h_adx

        # Pod 1 exit masks
        p1_mask = 0
        if ltf_dir[i] == -1 or h_dir == -1:
            p1_mask |= 1
        if ltf_dir[i] == 1 or h_dir == 1:
            p1_mask |= 2
        exit_mask_pod1[i] = p1_mask

        # Pod 2 exit masks
        p2_mask = 0
        has_ch = not math.isnan(rmax22[i])
        ch_long = rmax22[i] - 3.0 * atr22[i] if has_ch else 0.0
        ch_short = rmin22[i] + 3.0 * atr22[i] if has_ch else 0.0
        if has_ch:
            if c_now < ch_long or h_b < 0:
                p2_mask |= 1
            if c_now > ch_short or h_b > 0:
                p2_mask |= 2
        exit_mask_pod2[i] = p2_mask

        if h_adx < adx_threshold:
            continue

        # Pod 1 (Supertrend) priority 1
        if h_dir == 1 and ltf_dir[i] == 1 and ltf_dir[i - 1] == -1:
            sl = ltf_st[i]
            alt_sl = c_now - 2.0 * atr14[i]
            if alt_sl < sl:
                sl = alt_sl
            entry_side[i] = 1
            entry_pod[i] = 1
            entry_stop[i] = max(1e-8, sl)
            continue
        if h_dir == -1 and ltf_dir[i] == -1 and ltf_dir[i - 1] == 1:
            sl = ltf_st[i]
            alt_sl = c_now + 2.0 * atr14[i]
            if alt_sl > sl:
                sl = alt_sl
            entry_side[i] = -1
            entry_pod[i] = 1
            entry_stop[i] = sl
            continue

        # Pod 2 (Chandelier ADX-gated) priority 2
        if has_ch:
            if h_b > 0 and c_now > ema20[i] + 1.5 * atr22[i] and c_now > ch_long:
                alt_sl = c_now - 1.5 * atr22[i]
                sl = ch_long if ch_long < alt_sl else alt_sl
                entry_side[i] = 1
                entry_pod[i] = 2
                entry_stop[i] = max(1e-8, sl)
            elif h_b < 0 and c_now < ema20[i] - 1.5 * atr22[i] and c_now < ch_short:
                alt_sl = c_now + 1.5 * atr22[i]
                sl = ch_short if ch_short > alt_sl else alt_sl
                entry_side[i] = -1
                entry_pod[i] = 2
                entry_stop[i] = sl

    return entry_side, entry_pod, entry_stop, (exit_mask_pod1 | (exit_mask_pod2 << 2)), adx_out


@njit(cache=True)
def jit_simulate_portfolio(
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
    initial_capital: float,
    max_open_positions: int,
    max_same_direction: int,
    max_slot_pct: float,
    max_gross_leverage: float,
    risk_per_trade_pct: float,
    dd_throttle_pct: float,
    target_annual_vol: float,
    maker_fee_frac: float,
    taker_stop_fee_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synchronized multi-pair portfolio simulation in compiled native machine code."""
    m_pairs, n_bars = close_mat.shape
    cash = initial_capital
    peak_eq = initial_capital
    equity_curve = np.full(n_bars, initial_capital, dtype=np.float64)

    pos_side = np.zeros(m_pairs, dtype=np.int8)
    pos_pod = np.zeros(m_pairs, dtype=np.int8)
    pos_qty = np.zeros(m_pairs, dtype=np.float64)
    pos_entry = np.zeros(m_pairs, dtype=np.float64)
    pos_stop = np.zeros(m_pairs, dtype=np.float64)
    pos_entry_fee = np.zeros(m_pairs, dtype=np.float64)

    pend_action = np.zeros(m_pairs, dtype=np.int8)  # +1/-1 enter, 99 exit
    pend_pod = np.zeros(m_pairs, dtype=np.int8)
    pend_stop = np.zeros(m_pairs, dtype=np.float64)

    max_trades = max(1024, m_pairs * (n_bars // 4 + 16))
    trade_rets = np.empty(max_trades, dtype=np.float64)
    trade_pnls = np.empty(max_trades, dtype=np.float64)
    t_count = 0

    cand_pairs = np.empty(m_pairs, dtype=np.int32)
    cand_scores = np.empty(m_pairs, dtype=np.float64)

    for t in range(1, n_bars):
        # 1. Mark current portfolio equity at bar open before sizing new entries
        open_count = 0
        long_count = 0
        short_count = 0
        gross_notional = 0.0
        upl_open = 0.0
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

        # 2. Execute pending FLAT exits at bar t open first (freeing slots)
        for p in range(m_pairs):
            if pend_action[p] == 99 and pos_side[p] != 0 and valid_mat[p, t]:
                side = pos_side[p]
                fill_px = open_mat[p, t]
                exit_fee = pos_qty[p] * fill_px * maker_fee_frac
                gross = side * pos_qty[p] * (fill_px - pos_entry[p])
                net = gross - pos_entry_fee[p] - exit_fee
                notional = max(pos_qty[p] * pos_entry[p], 1e-8)
                cash += gross - exit_fee
                if t_count < max_trades:
                    trade_rets[t_count] = net / notional
                    trade_pnls[t_count] = net
                    t_count += 1
                pos_side[p] = 0
                pos_pod[p] = 0
                pos_qty[p] = 0.0
                open_count -= 1
                if side == 1:
                    long_count -= 1
                else:
                    short_count -= 1
                pend_action[p] = 0

        # Recompute gross notional & equity after exits
        gross_notional = 0.0
        upl_open = 0.0
        for p in range(m_pairs):
            if pos_side[p] != 0:
                px = open_mat[p, t] if valid_mat[p, t] else close_mat[p, t - 1]
                upl_open += pos_side[p] * pos_qty[p] * (px - pos_entry[p])
                gross_notional += pos_qty[p] * px
        eq_now = max(1e-6, cash + upl_open)
        if eq_now > peak_eq:
            peak_eq = eq_now
        cur_dd = (peak_eq - eq_now) / peak_eq if peak_eq > 0.0 else 0.0
        dd_scale = 0.50 if cur_dd >= dd_throttle_pct else 1.0

        # 3. Collect & rank pending entry signals by ADX conviction descending
        n_cand = 0
        for p in range(m_pairs):
            act = pend_action[p]
            if (act == 1 or act == -1) and pos_side[p] == 0 and valid_mat[p, t]:
                cand_pairs[n_cand] = p
                cand_scores[n_cand] = adx_mat[p, t - 1]
                n_cand += 1
            pend_action[p] = 0

        # Simple insertion sort on n_cand <= 33
        for a in range(1, n_cand):
            kp = cand_pairs[a]
            ks = cand_scores[a]
            b = a - 1
            while b >= 0 and cand_scores[b] < ks:
                cand_pairs[b + 1] = cand_pairs[b]
                cand_scores[b + 1] = cand_scores[b]
                b -= 1
            cand_pairs[b + 1] = kp
            cand_scores[b + 1] = ks

        for c_i in range(n_cand):
            if open_count >= max_open_positions:
                break
            p = cand_pairs[c_i]
            side = entry_side_mat[p, t - 1]
            if side == 1 and long_count >= max_same_direction:
                continue
            if side == -1 and short_count >= max_same_direction:
                continue

            fill_px = open_mat[p, t]
            sl_px = pend_stop[p]
            stop_dist = (fill_px - sl_px) if side == 1 else (sl_px - fill_px)
            if fill_px <= 0.0 or stop_dist <= fill_px * 0.001:
                continue

            # Vol-target + DD throttle + ETH/BTC BTC_DOMINANCE alt-long scaling, clamped to slot & gross leverage caps
            pair_vol = vol_mat[p, t - 1]
            vol_mult = target_annual_vol / max(pair_vol, 0.15)
            if vol_mult < 0.50:
                vol_mult = 0.50
            elif vol_mult > 1.50:
                vol_mult = 1.50
            alt_scale = alt_long_scale_vec[t - 1] if side == 1 else 1.0
            eff_scale = dd_scale * vol_mult * alt_scale

            risk_budget = eq_now * risk_per_trade_pct * eff_scale
            raw_notional = risk_budget / (stop_dist / fill_px)
            hard_slot_cap = eq_now * max_slot_pct
            slot_cap = min(hard_slot_cap, hard_slot_cap * eff_scale)
            rem_gross = max(0.0, eq_now * max_gross_leverage - gross_notional)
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
            pos_entry_fee[p] = efee
            gross_notional += notional
            open_count += 1
            if side == 1:
                long_count += 1
            else:
                short_count += 1

        # 4. Intrabar protective stop-loss check across open positions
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
                net = gross - pos_entry_fee[p] - xfee
                notional = max(pos_qty[p] * pos_entry[p], 1e-8)
                cash += gross - xfee
                if t_count < max_trades:
                    trade_rets[t_count] = net / notional
                    trade_pnls[t_count] = net
                    t_count += 1
                pos_side[p] = 0
                pos_pod[p] = 0
                pos_qty[p] = 0.0

        # 5. End-of-bar mark-to-market & schedule next-bar signals
        upl_close = 0.0
        for p in range(m_pairs):
            side = pos_side[p]
            if side != 0:
                upl_close += side * pos_qty[p] * (close_mat[p, t] - pos_entry[p])
                if valid_mat[p, t]:
                    mask = exit_mask_mat[p, t]
                    pod = pos_pod[p]
                    if pod == 1:
                        if (side == 1 and (mask & 1) != 0) or (side == -1 and (mask & 2) != 0):
                            pend_action[p] = 99
                    else:
                        if (side == 1 and (mask & 4) != 0) or (side == -1 and (mask & 8) != 0):
                            pend_action[p] = 99
            else:
                if valid_mat[p, t] and entry_side_mat[p, t] != 0:
                    pend_action[p] = entry_side_mat[p, t]
                    pend_pod[p] = entry_pod_mat[p, t]
                    pend_stop[p] = entry_stop_mat[p, t]

        eq_close = max(1e-6, cash + upl_close)
        equity_curve[t] = eq_close
        if eq_close > peak_eq:
            peak_eq = eq_close

    return equity_curve, trade_rets[:t_count], trade_pnls[:t_count]


# ---------------------------------------------------------------------------
# 3. Stationary Block-Bootstrap Monte Carlo & Deflated Sharpe Ratio
# ---------------------------------------------------------------------------


@njit(cache=True)
def _jit_stationary_bootstrap_paths(
    period_returns: np.ndarray,
    n_paths: int,
    avg_block_len: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Politis & Romano (1994) Stationary Block Bootstrap preserving volatility clustering."""
    np.random.seed(seed)
    n = len(period_returns)
    final_rets = np.zeros(n_paths, dtype=np.float64)
    max_dds = np.zeros(n_paths, dtype=np.float64)
    if n == 0:
        return final_rets, max_dds

    p_restart = 1.0 / max(1.0, avg_block_len)
    for k in range(n_paths):
        eq = 1.0
        peak = 1.0
        mdd = 0.0
        idx = np.random.randint(0, n)
        for step in range(n):
            if step > 0:
                if np.random.random() < p_restart:
                    idx = np.random.randint(0, n)
                else:
                    idx = (idx + 1) % n
            eq *= max(0.01, 1.0 + period_returns[idx])
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak
            if dd > mdd:
                mdd = dd
        final_rets[k] = eq - 1.0
        max_dds[k] = mdd
    return final_rets, max_dds


@dataclass(frozen=True, slots=True)
class MonteCarloReport:
    n_paths: int
    p5_return_pct: float
    p50_return_pct: float
    p95_return_pct: float
    p50_max_dd_pct: float
    p95_max_dd_pct: float
    p99_max_dd_pct: float
    prob_profit_pct: float
    prob_ruin_50dd_pct: float


def stationary_block_bootstrap_mc(
    equity_curve: np.ndarray,
    *,
    subsample_step: int = 24,
    n_paths: int = 5_000,
    avg_block_len: float = 14.0,
    seed: int = 42,
) -> MonteCarloReport:
    """Run 5,000-path Stationary Block Bootstrap on daily (24h) portfolio equity returns."""
    eq = np.asarray(equity_curve, dtype=np.float64)
    sampled = eq[:: max(1, subsample_step)]
    if len(sampled) < 5:
        return MonteCarloReport(n_paths, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    daily_rets = np.diff(sampled) / np.where(sampled[:-1] > 1e-9, sampled[:-1], 1.0)
    rets, dds = _jit_stationary_bootstrap_paths(daily_rets, int(n_paths), float(avg_block_len), int(seed))
    return MonteCarloReport(
        n_paths=int(n_paths),
        p5_return_pct=round(float(np.percentile(rets, 5)) * 100.0, 2),
        p50_return_pct=round(float(np.percentile(rets, 50)) * 100.0, 2),
        p95_return_pct=round(float(np.percentile(rets, 95)) * 100.0, 2),
        p50_max_dd_pct=round(float(np.percentile(dds, 50)) * 100.0, 2),
        p95_max_dd_pct=round(float(np.percentile(dds, 95)) * 100.0, 2),
        p99_max_dd_pct=round(float(np.percentile(dds, 99)) * 100.0, 2),
        prob_profit_pct=round(float(np.mean(rets > 0.0)) * 100.0, 2),
        prob_ruin_50dd_pct=round(float(np.mean(dds >= 0.50)) * 100.0, 2),
    )


def deflated_sharpe_ratio(
    returns: np.ndarray,
    *,
    n_trials: int = 10,
    trials_sr_std: float | None = None,
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio in ``[0.0, 1.0]``.

    Computes ``P(SR_true > E[max(SR_1..SR_N)])`` adjusted for non-Gaussian skewness,
    fat-tail kurtosis, sample size ``T``, and multiple-testing selection bias ``n_trials``.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = len(r)
    if t_len < 10:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0

    sr_hat = float(np.mean(r) / sd)  # non-annualized per-observation Sharpe
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))  # Pearson kurtosis (Normal = 3.0)

    # Expected maximum Sharpe across N independent zero-mean trials (Euler-Mascheroni approximation)
    n_eff = max(1, int(n_trials))
    if n_eff == 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649015329
        z1 = float(norm.ppf(1.0 - 1.0 / n_eff))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_eff * math.e)))
        sigma_sr = trials_sr_std if (trials_sr_std is not None and trials_sr_std > 0) else (1.0 / math.sqrt(t_len))
        sr_star = sigma_sr * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_sq = max(1e-9, 1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat * sr_hat))
    z_stat = ((sr_hat - sr_star) * math.sqrt(t_len - 1.0)) / math.sqrt(denom_sq)
    return float(np.clip(norm.cdf(z_stat), 0.0, 1.0))


# ---------------------------------------------------------------------------
# 4. High-Level Python Wrapper for MultiPod v2 3-Year Portfolio Simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FastJITBacktestConfig:
    initial_capital: float = 1_000.0
    st_multiplier: float = 3.5
    adx_threshold: float = 28.0
    max_open_positions: int = 3
    max_same_direction: int = 2
    max_slot_pct: float = 0.75
    max_gross_leverage: float = 3.0
    risk_per_trade_pct: float = 0.03
    dd_throttle_pct: float = 0.05
    target_annual_vol: float = 0.55
    maker_fee_bps: float = 2.0
    taker_stop_fee_bps: float = 5.5
    slippage_bps: float = 1.0


@dataclass(frozen=True, slots=True)
class FastJITBacktestResult:
    timestamps: pd.DatetimeIndex
    equity_curve: np.ndarray
    trade_returns: np.ndarray
    trade_pnls: np.ndarray
    total_return_pct: float
    max_drawdown_pct: float
    sharpe_annual: float
    profit_factor: float
    win_rate_pct: float
    trade_count: int


def run_fast_multipod_backtest(
    dfs_by_symbol: dict[str, pd.DataFrame],
    config: FastJITBacktestConfig | None = None,
    *,
    eth_df: pd.DataFrame | None = None,
    btc_df: pd.DataFrame | None = None,
) -> FastJITBacktestResult:
    """Align multi-pair 1h DataFrames, compute causal JIT indicators, and run sub-second portfolio simulation."""
    cfg = config or FastJITBacktestConfig()
    cleaned: dict[str, pd.DataFrame] = {}
    for sym, df in dfs_by_symbol.items():
        if df is not None and not df.empty and len(df) >= 200:
            cleaned[sym] = standardize_ohlcv_df(df)
    if not cleaned:
        raise ValueError("run_fast_multipod_backtest requires at least one symbol with >= 200 bars.")

    # Build unified sorted 1h UTC timeline
    all_ts = pd.DatetimeIndex(sorted({ts for df in cleaned.values() for ts in df["timestamp"]}))
    n_bars = len(all_ts)
    syms = sorted(cleaned.keys())
    m_pairs = len(syms)

    open_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    high_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    low_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    close_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    valid_mat = np.zeros((m_pairs, n_bars), dtype=np.bool_)

    entry_side_mat = np.zeros((m_pairs, n_bars), dtype=np.int8)
    entry_pod_mat = np.zeros((m_pairs, n_bars), dtype=np.int8)
    entry_stop_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    exit_mask_mat = np.zeros((m_pairs, n_bars), dtype=np.int8)
    adx_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    vol_mat = np.full((m_pairs, n_bars), 0.55, dtype=np.float64)

    ts_to_col = pd.Series(np.arange(n_bars, dtype=np.int64), index=all_ts)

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
        hh = htf["high"].to_numpy(dtype=np.float64)
        hl = htf["low"].to_numpy(dtype=np.float64)
        hc = htf["close"].to_numpy(dtype=np.float64)
        _, htf_st_dir = jit_supertrend(hh, hl, hc, 10, cfg.st_multiplier)
        htf_adx = jit_adx(hh, hl, hc, 14)
        hef = jit_ema(hc, 10)
        hes = jit_ema(hc, 30)
        htf_bias = np.where(hef > hes, 1, np.where(hef < hes, -1, 0)).astype(np.int8)

        ltf_end_ns = (ltf["timestamp"] + pd.Timedelta(hours=1)).astype("int64").to_numpy()
        htf_end_ns = (htf["timestamp"] + pd.Timedelta(hours=4)).astype("int64").to_numpy()
        htf_idx = (np.searchsorted(htf_end_ns, ltf_end_ns, side="right") - 1).astype(np.int64)

        es, ep, estop, exm, adx_s = _jit_build_pair_signals(
            c,
            ltf_st,
            ltf_dir,
            atr14,
            ema20,
            atr22,
            rmax22,
            rmin22,
            htf_st_dir,
            htf_adx,
            htf_bias,
            htf_idx,
            cfg.adx_threshold,
        )

        open_mat[p, cols] = o
        high_mat[p, cols] = h
        low_mat[p, cols] = l
        close_mat[p, cols] = c
        valid_mat[p, cols] = True
        entry_side_mat[p, cols] = es
        entry_pod_mat[p, cols] = ep
        entry_stop_mat[p, cols] = estop
        exit_mask_mat[p, cols] = exm
        adx_mat[p, cols] = adx_s
        vol_mat[p, cols] = rvol

        # Forward-fill close_mat for missing gaps so mark-to-market never drops to 0
        last_c = c[0]
        for t in range(n_bars):
            if valid_mat[p, t]:
                last_c = close_mat[p, t]
            else:
                close_mat[p, t] = last_c

    # Optional ETH/BTC 4h EMA-50 regime vector (0.5x on alt LONGs during BTC_DOMINANCE)
    alt_long_scale_vec = np.ones(n_bars, dtype=np.float64)
    if eth_df is not None and btc_df is not None and not eth_df.empty and not btc_df.empty:
        e_clean = standardize_ohlcv_df(eth_df).set_index("timestamp")["close"]
        b_clean = standardize_ohlcv_df(btc_df).set_index("timestamp")["close"]
        ratio_1h = (e_clean / b_clean).dropna()
        if len(ratio_1h) >= 240:
            r_4h = ratio_1h.resample("4h").last().dropna()
            ema50_4h = r_4h.ewm(span=50, adjust=False).mean()
            # Causal shift: 4h bin stamped at T finishes at T + 4h
            dom_4h = pd.Series(np.where(r_4h < ema50_4h * 0.998, 0.50, 1.0), index=r_4h.index + pd.Timedelta(hours=4))
            aligned_scale = dom_4h.reindex(all_ts + pd.Timedelta(hours=1), method="ffill").fillna(1.0)
            alt_long_scale_vec = aligned_scale.to_numpy(dtype=np.float64)

    maker_frac = (cfg.maker_fee_bps + cfg.slippage_bps) / 10_000.0
    taker_frac = (cfg.taker_stop_fee_bps + cfg.slippage_bps) / 10_000.0

    eq_curve, tr_rets, tr_pnls = jit_simulate_portfolio(
        open_mat,
        high_mat,
        low_mat,
        close_mat,
        valid_mat,
        entry_side_mat,
        entry_pod_mat,
        entry_stop_mat,
        exit_mask_mat,
        adx_mat,
        vol_mat,
        alt_long_scale_vec,
        float(cfg.initial_capital),
        int(cfg.max_open_positions),
        int(cfg.max_same_direction),
        float(cfg.max_slot_pct),
        float(cfg.max_gross_leverage),
        float(cfg.risk_per_trade_pct),
        float(cfg.dd_throttle_pct),
        float(cfg.target_annual_vol),
        float(maker_frac),
        float(taker_frac),
    )

    total_ret = (float(eq_curve[-1]) - cfg.initial_capital) / cfg.initial_capital * 100.0
    peaks = np.maximum.accumulate(eq_curve)
    max_dd = float(np.max((peaks - eq_curve) / np.where(peaks > 0.0, peaks, 1.0))) * 100.0

    daily_eq = eq_curve[::24]
    if len(daily_eq) > 2:
        d_rets = np.diff(daily_eq) / np.where(daily_eq[:-1] > 0.0, daily_eq[:-1], 1.0)
        sd = float(np.std(d_rets, ddof=1))
        sharpe = float((np.mean(d_rets) / sd) * math.sqrt(365.0)) if sd > 1e-12 else 0.0
    else:
        sharpe = 0.0

    wins = tr_pnls[tr_pnls > 0.0]
    losses = np.abs(tr_pnls[tr_pnls <= 0.0])
    pf = float(np.sum(wins) / np.sum(losses)) if len(losses) > 0 and np.sum(losses) > 0 else 0.0
    win_pct = float(np.mean(tr_pnls > 0.0) * 100.0) if len(tr_pnls) > 0 else 0.0

    return FastJITBacktestResult(
        timestamps=all_ts,
        equity_curve=eq_curve,
        trade_returns=tr_rets,
        trade_pnls=tr_pnls,
        total_return_pct=round(total_ret, 2),
        max_drawdown_pct=round(max_dd, 2),
        sharpe_annual=round(sharpe, 2),
        profit_factor=round(pf, 3),
        win_rate_pct=round(win_pct, 2),
        trade_count=int(len(tr_pnls)),
    )
