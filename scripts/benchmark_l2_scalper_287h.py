"""Institutional 287-Hour (8.8M-Event) Real L2 Queue-Physics & Sub-Second Absorption Scalper Tournament.

Replays all ~12 days (287h+) of recorded Bybit ``orderbook.50`` snapshots (1.73M+) and
``publicTrade`` ticks (7.05M+) across SOLUSDT, UNIUSDT, BCHUSDT, and TRXUSDT with strict
zero-lookahead queue-depletion execution physics:
  1. Passive ``PostOnly`` entry at ``best_bid`` (BUY) / ``best_ask`` (SELL):
     - Tracks real resting level-1 queue depth ahead of our quote (``bid1_sz`` / ``ask1_sz``).
     - Only fills when cumulative opposing trade-tick volume at or through our quote drains 100%
       of the queue ahead of us (or opposite BBO crosses our quote).
     - Unfilled quotes cancel after ``quote_timeout_s`` with $0 fee.
  2. Exact Bybit VIP0 Fee Asymmetry:
     - Entry: 2.0 bps Maker
     - Passive Limit Take-Profit: 2.0 bps Maker
     - Stop-Loss / Breakeven Scratch Stop: 5.5 bps Taker + 1.0 bp slippage = 6.5 bps!
  3. Causal Sub-Second Features Precomputed via Numba:
     - Stoikov Volume-Weighted Micro-Price Edge (bps)
     - Top-of-Book Cont-Kukanov-Stoikov Normalized OFI & 5-Level OBI
     - 60s & 300s Rolling Mid-Price Z-Score + Causal 5m Realized Volatility / ATR%
     - 60s Rolling Trade-Tick Signed Dollar Volume / CVD & Sweep-Exhaustion Deceleration
     - Scale-Invariant $5,000-Bucket VPIN Toxicity
     - Causal 15m EMA(8/21) & 1h EMA(12/36) Trend Bias + 15m Chop Slope + UTC Weekday Gate
  4. Strict 50/50 Chronological Walk-Forward Split (First ~143h In-Sample vs Last ~143h Out-of-Sample).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numba import njit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@njit(cache=True)
def jit_precompute_subsecond_features(
    snap_ts_s: np.ndarray,
    best_bid: np.ndarray,
    best_ask: np.ndarray,
    bid1_sz: np.ndarray,
    ask1_sz: np.ndarray,
    imb5: np.ndarray,
    tick_ts_s: np.ndarray,
    tick_px: np.ndarray,
    tick_sz: np.ndarray,
    tick_side: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Precompute causal sub-second microstructure, Z-scores, 5m ATR%, HTF trend/chop, and weekday mask."""
    n_s = len(snap_ts_s)
    n_t = len(tick_ts_s)

    cvd_60s = np.zeros(n_s, dtype=np.float64)
    vpin_arr = np.zeros(n_s, dtype=np.float64)
    ofi_arr = np.zeros(n_s, dtype=np.float64)
    micro_edge_bps = np.zeros(n_s, dtype=np.float64)
    z90_arr = np.zeros(n_s, dtype=np.float64)
    z300_arr = np.zeros(n_s, dtype=np.float64)
    atr5m_pct = np.full(n_s, 0.0035, dtype=np.float64)
    htf_trend = np.zeros(n_s, dtype=np.int8)      # +1 bull, -1 bear, 0 warmup
    htf_chop = np.zeros(n_s, dtype=np.bool_)      # True when |EMA8 - EMA21|/mid < 0.25%
    is_weekend = np.zeros(n_s, dtype=np.bool_)
    stale_gap = np.zeros(n_s, dtype=np.bool_)

    # Trade window pointers (60s)
    t_head = 0
    t_tail = 0
    win_buy = 0.0
    win_sell = 0.0

    # $5,000 USD VPIN ring buffer (20 buckets)
    vpin_ring = np.zeros(20, dtype=np.float64)
    vpin_cnt = 0
    vpin_ptr = 0
    b_buy_usd = 0.0
    b_sell_usd = 0.0

    ofi_ewma = 0.0
    depth_ewma = 0.0

    # Fast EWMA mean & variance of mid-price over ~90s and ~300s (dt-aware)
    ewma_90 = 0.5 * (best_bid[0] + best_ask[0]) if n_s > 0 else 0.0
    var_90 = 0.0
    ewma_300 = ewma_90
    var_300 = 0.0

    # Causal 5m ATR% tracker
    cur_5m = int(snap_ts_s[0] // 300.0) if n_s > 0 else 0
    b5_hi = ewma_90
    b5_lo = ewma_90
    b5_prev_c = ewma_90
    atr5_ewma = 0.0
    bars_5m = 0

    # Causal 15m EMA8/EMA21 & 1h EMA12/EMA36 trackers
    cur_15m = int(snap_ts_s[0] // 900.0) if n_s > 0 else 0
    ema8_15 = ewma_90
    ema21_15 = ewma_90
    bars_15m = 0
    last_mid = ewma_90

    for i in range(n_s):
        ts = snap_ts_s[i]
        bid = best_bid[i]
        ask = best_ask[i]
        mid = 0.5 * (bid + ask)

        # UTC day_of_week: 1970-01-01 was Thursday (3). (days + 3) % 7 -> Mon=0 .. Sat=5, Sun=6
        day_num = int(ts // 86400.0)
        dow = (day_num + 3) % 7
        hour_utc = int((ts % 86400.0) // 3600.0)
        if dow >= 5 or (dow == 4 and hour_utc >= 22):
            is_weekend[i] = True

        dt = (ts - snap_ts_s[i - 1]) if i > 0 else 1.0
        if i > 0 and dt > 15.0:
            stale_gap[i] = True
            ofi_ewma = 0.0
            ewma_90 = mid
            ewma_300 = mid
            var_90 = 0.0
            var_300 = 0.0
        else:
            eff_dt = min(max(dt, 0.1), 10.0)
            a90 = 1.0 - math.exp(-eff_dt / 90.0)
            diff90 = mid - ewma_90
            ewma_90 += a90 * diff90
            var_90 = (1.0 - a90) * (var_90 + a90 * diff90 * diff90)
            sd90 = math.sqrt(max(var_90, 1e-16))
            if sd90 > mid * 1e-5:
                z90_arr[i] = (mid - ewma_90) / sd90

            a300 = 1.0 - math.exp(-eff_dt / 300.0)
            diff300 = mid - ewma_300
            ewma_300 += a300 * diff300
            var_300 = (1.0 - a300) * (var_300 + a300 * diff300 * diff300)
            sd300 = math.sqrt(max(var_300, 1e-16))
            if sd300 > mid * 1e-5:
                z300_arr[i] = (mid - ewma_300) / sd300

        # Stoikov volume-weighted micro-price edge (bps)
        denom_sz = bid1_sz[i] + ask1_sz[i]
        if denom_sz > 1e-12 and mid > 0.0:
            mp = (bid * ask1_sz[i] + ask * bid1_sz[i]) / denom_sz
            micro_edge_bps[i] = ((mp - mid) / mid) * 10_000.0

        # 5m causal bar close -> update 5m ATR%
        b5 = int(ts // 300.0)
        if b5 > cur_5m:
            tr1 = b5_hi - b5_lo
            tr2 = abs(b5_hi - b5_prev_c)
            tr3 = abs(b5_lo - b5_prev_c)
            tr = max(tr1, max(tr2, tr3))
            tr_pct = tr / max(last_mid, 1e-9)
            if bars_5m == 0:
                atr5_ewma = max(tr_pct, 0.0020)
            else:
                atr5_ewma = (1.0 / 14.0) * tr_pct + (13.0 / 14.0) * atr5_ewma
            bars_5m += 1
            cur_5m = b5
            b5_prev_c = last_mid
            b5_hi = mid
            b5_lo = mid
        else:
            if mid > b5_hi:
                b5_hi = mid
            if mid < b5_lo:
                b5_lo = mid
        if bars_5m >= 3:
            atr5m_pct[i] = max(0.0015, min(atr5_ewma, 0.0300))

        # 15m causal bar close -> update EMA8 / EMA21
        b15 = int(ts // 900.0)
        if b15 > cur_15m:
            if bars_15m == 0:
                ema8_15 = last_mid
                ema21_15 = last_mid
            else:
                ema8_15 = (2.0 / 9.0) * last_mid + (7.0 / 9.0) * ema8_15
                ema21_15 = (2.0 / 22.0) * last_mid + (20.0 / 22.0) * ema21_15
            bars_15m += 1
            cur_15m = b15
        last_mid = mid

        if bars_15m >= 8:
            ema_gap_pct = (ema8_15 - ema21_15) / max(mid, 1e-9)
            htf_chop[i] = abs(ema_gap_pct) < 0.0020
            if ema_gap_pct >= 0.0015:
                htf_trend[i] = 1
            elif ema_gap_pct <= -0.0015:
                htf_trend[i] = -1
            else:
                htf_trend[i] = 0

        # Advance trade ticks up to ts
        while t_head < n_t and tick_ts_s[t_head] <= ts:
            sz = tick_sz[t_head]
            usd = sz * tick_px[t_head]
            if tick_side[t_head] == 1:
                win_buy += sz
                b_buy_usd += usd
            else:
                win_sell += sz
                b_sell_usd += usd
            tot_b = b_buy_usd + b_sell_usd
            if tot_b >= 5_000.0:
                vpin_ring[vpin_ptr] = abs(b_buy_usd - b_sell_usd) / tot_b
                vpin_ptr = (vpin_ptr + 1) % 20
                if vpin_cnt < 20:
                    vpin_cnt += 1
                b_buy_usd = 0.0
                b_sell_usd = 0.0
            t_head += 1

        cutoff = ts - 60.0
        while t_tail < t_head and tick_ts_s[t_tail] < cutoff:
            sz_old = tick_sz[t_tail]
            if tick_side[t_tail] == 1:
                win_buy = max(0.0, win_buy - sz_old)
            else:
                win_sell = max(0.0, win_sell - sz_old)
            t_tail += 1

        cvd_60s[i] = win_buy - win_sell
        if vpin_cnt > 0:
            s_vp = 0.0
            for k in range(vpin_cnt):
                s_vp += vpin_ring[k]
            vpin_arr[i] = s_vp / float(vpin_cnt)
        elif (win_buy + win_sell) > 0:
            vpin_arr[i] = abs(cvd_60s[i]) / (win_buy + win_sell)

        # Top-of-book CKS OFI
        d_cur = 0.5 * (bid1_sz[i] + ask1_sz[i])
        if depth_ewma <= 1e-12:
            depth_ewma = max(d_cur, 1e-9)
        else:
            depth_ewma = 0.98 * depth_ewma + 0.02 * max(d_cur, 1e-9)

        if i > 0 and not stale_gap[i]:
            eb = (
                bid1_sz[i]
                if bid > best_bid[i - 1]
                else ((bid1_sz[i] - bid1_sz[i - 1]) if bid == best_bid[i - 1] else -bid1_sz[i - 1])
            )
            ea = (
                ask1_sz[i]
                if ask < best_ask[i - 1]
                else ((ask1_sz[i] - ask1_sz[i - 1]) if ask == best_ask[i - 1] else -ask1_sz[i - 1])
            )
            ofi_ewma = 0.85 * ofi_ewma + 0.15 * (eb - ea)
            val = ofi_ewma / max(depth_ewma, 1e-9)
            ofi_arr[i] = 1.0 if val > 1.0 else (-1.0 if val < -1.0 else val)

    return (
        cvd_60s,
        vpin_arr,
        ofi_arr,
        micro_edge_bps,
        z90_arr,
        z300_arr,
        atr5m_pct,
        htf_trend,
        htf_chop,
        is_weekend,
        stale_gap,
    )


@njit(cache=True)
def jit_simulate_scalper_mode(
    snap_ts_s: np.ndarray,
    best_bid: np.ndarray,
    best_ask: np.ndarray,
    bid1_sz: np.ndarray,
    ask1_sz: np.ndarray,
    imb5: np.ndarray,
    cvd_60s: np.ndarray,
    vpin_arr: np.ndarray,
    ofi_arr: np.ndarray,
    micro_edge_bps: np.ndarray,
    z90_arr: np.ndarray,
    z300_arr: np.ndarray,
    atr5m_pct: np.ndarray,
    htf_trend: np.ndarray,
    htf_chop: np.ndarray,
    is_weekend: np.ndarray,
    stale_gap: np.ndarray,
    tick_ts_s: np.ndarray,
    tick_px: np.ndarray,
    tick_sz: np.ndarray,
    tick_side: np.ndarray,
    start_idx: int,
    end_idx: int,
    # Mode selector:
    # 0 = Momentum OBI+CVD (legacy baseline / wide swing-scalp)
    # 1 = Trend-Aligned Sweep Absorption (15m trend + z300 dip <= -z_thr + OFI/OBI/Stoikov turn positive)
    # 2 = Pure Exhaustion Mean-Reversion Fade (z300 <= -z_thr + OFI/Stoikov turn positive, CHOP or all)
    # 3 = Stoikov + Multi-Level OBI + OFI Micro-Breakout with Vol-Scaled ATR Targets
    mode: int,
    obi_thr: float,
    ofi_thr: float,
    z_thr: float,
    micro_bps_thr: float,
    base_tp_pct: float,
    base_sl_pct: float,
    atr_tp_mult: float,      # 0.0 = fixed TP/SL; >0 = max(base_tp_pct, atr_tp_mult * atr5m_pct)
    be_trigger_r: float,     # 99.0 = disabled; e.g. 1.0 -> lock +5.5bp BE scratch stop
    max_hold_s: float,       # 0.0 = disabled; e.g. 2400s time stop if stagnant
    cooldown_s: float,
    max_spread_bps: float,
    weekday_only: bool,
    chop_only: bool,
    maker_fee_bps: float,    # 2.0
    taker_stop_bps: float,   # 6.5
) -> tuple[float, float, int, int, float, float, float, int]:
    """Return (ret_pct, max_dd_pct, trades, wins, gross_win_usd, gross_loss_usd, fees_usd, attempts)."""
    cash = 1_000.0
    peak_eq = 1_000.0
    max_dd = 0.0

    pos_side = 0
    pos_qty = 0.0
    pos_entry = 0.0
    pos_tp = 0.0
    pos_sl = 0.0
    pos_init_r = 0.0
    pos_be_locked = False
    pos_entry_ts = 0.0
    pos_entry_fee = 0.0

    pend_side = 0
    pend_px = 0.0
    pend_qty = 0.0
    pend_tp_dist = 0.0
    pend_sl_dist = 0.0
    pend_queue_rem = 0.0
    pend_post_ts = 0.0
    quote_timeout_s = 25.0

    last_exit_ts = -1e12
    last_eval_ts = -1e12

    trades = 0
    wins = 0
    gross_wins = 0.0
    gross_losses = 0.0
    tot_fees = 0.0
    attempts = 0

    t_ptr = np.searchsorted(tick_ts_s, snap_ts_s[start_idx])
    n_t = len(tick_ts_s)

    for i in range(start_idx, end_idx):
        ts = snap_ts_s[i]
        bid = best_bid[i]
        ask = best_ask[i]
        if bid <= 0.0 or ask <= 0.0:
            continue
        mid = 0.5 * (bid + ask)

        # 1. Exact trade-tick queue depletion on pending PostOnly maker quote + intra-interval tick high/low
        tick_hi = -1.0
        tick_lo = 1e18
        while t_ptr < n_t and tick_ts_s[t_ptr] <= ts:
            tpx = tick_px[t_ptr]
            tsz = tick_sz[t_ptr]
            if tpx > tick_hi:
                tick_hi = tpx
            if tpx < tick_lo:
                tick_lo = tpx
            if pend_side != 0:
                if pend_side == 1 and tick_side[t_ptr] == -1 and tpx <= pend_px + 1e-12:
                    pend_queue_rem -= tsz
                elif pend_side == -1 and tick_side[t_ptr] == 1 and tpx >= pend_px - 1e-12:
                    pend_queue_rem -= tsz
            t_ptr += 1

        if pend_side != 0:
            crossed = (pend_side == 1 and ask <= pend_px) or (pend_side == -1 and bid >= pend_px)
            # Pull resting quote immediately if toxicity spikes or OFI violently dumps against us
            adverse_pull = (pend_side == 1 and ofi_arr[i] <= -0.65) or (pend_side == -1 and ofi_arr[i] >= 0.65)
            if crossed or pend_queue_rem <= 0.0:
                efee = pend_qty * pend_px * (maker_fee_bps / 10_000.0)
                cash -= efee
                tot_fees += efee
                pos_side = pend_side
                pos_qty = pend_qty
                pos_entry = pend_px
                pos_init_r = pend_sl_dist
                pos_be_locked = False
                if pos_side == 1:
                    pos_tp = pos_entry * (1.0 + pend_tp_dist)
                    pos_sl = pos_entry * (1.0 - pend_sl_dist)
                else:
                    pos_tp = pos_entry * (1.0 - pend_tp_dist)
                    pos_sl = pos_entry * (1.0 + pend_sl_dist)
                pos_entry_ts = ts
                pos_entry_fee = efee
                pend_side = 0
            elif adverse_pull or (ts - pend_post_ts) >= quote_timeout_s or stale_gap[i]:
                pend_side = 0

        # 2. Manage open position (Passive Maker TP + Fee-Covered BE Ratchet + Protective SL)
        if pos_side != 0:
            exit_now = False
            is_maker_exit = False
            fill_px = mid

            if pos_side == 1:
                eff_lo = min(bid, tick_lo) if tick_lo < 1e17 else bid
                eff_hi = max(bid, tick_hi) if tick_hi > 0.0 else bid
                if not pos_be_locked and be_trigger_r < 50.0:
                    cur_r = ((bid - pos_entry) / pos_entry) / max(pos_init_r, 1e-6)
                    if cur_r >= be_trigger_r:
                        be_px = pos_entry * 1.0009  # +9 bps covers 2bp entry + 6.5bp taker scratch!
                        if be_px < bid and be_px > pos_sl:
                            pos_sl = be_px
                            pos_be_locked = True
                if eff_lo <= pos_sl:
                    exit_now = True
                    is_maker_exit = False
                    fill_px = min(bid, pos_sl)
                elif bid >= pos_tp or eff_hi > pos_tp:
                    exit_now = True
                    is_maker_exit = True
                    fill_px = pos_tp
                elif max_hold_s > 0.0 and (ts - pos_entry_ts) >= max_hold_s:
                    exit_now = True
                    is_maker_exit = False
                    fill_px = bid
            else:
                eff_hi_s = max(ask, tick_hi) if tick_hi > 0.0 else ask
                eff_lo_s = min(ask, tick_lo) if tick_lo < 1e17 else ask
                if not pos_be_locked and be_trigger_r < 50.0:
                    cur_r = ((pos_entry - ask) / pos_entry) / max(pos_init_r, 1e-6)
                    if cur_r >= be_trigger_r:
                        be_px = pos_entry * (1.0 - 0.0009)
                        if be_px > ask and be_px < pos_sl:
                            pos_sl = be_px
                            pos_be_locked = True
                if eff_hi_s >= pos_sl:
                    exit_now = True
                    is_maker_exit = False
                    fill_px = max(ask, pos_sl)
                elif ask <= pos_tp or eff_lo_s < pos_tp:
                    exit_now = True
                    is_maker_exit = True
                    fill_px = pos_tp
                elif max_hold_s > 0.0 and (ts - pos_entry_ts) >= max_hold_s:
                    exit_now = True
                    is_maker_exit = False
                    fill_px = ask

            if exit_now:
                fee_rate = (maker_fee_bps if is_maker_exit else taker_stop_bps) / 10_000.0
                xfee = pos_qty * fill_px * fee_rate
                gross = pos_side * pos_qty * (fill_px - pos_entry)
                cash += gross - xfee
                tot_fees += xfee
                net = gross - pos_entry_fee - xfee
                trades += 1
                if net > 0.0:
                    wins += 1
                    gross_wins += net
                else:
                    gross_losses += abs(net)
                pos_side = 0
                pos_qty = 0.0
                last_exit_ts = ts

        upl = pos_side * pos_qty * (mid - pos_entry) if pos_side != 0 else 0.0
        eq = cash + upl
        if eq > peak_eq:
            peak_eq = eq
        dd = (peak_eq - eq) / peak_eq
        if dd > max_dd:
            max_dd = dd

        # 3. Sub-second entry evaluation (throttled to 1.0s cadence!)
        if pos_side != 0 or pend_side != 0 or stale_gap[i]:
            continue
        if (ts - last_eval_ts) < 1.0 or (ts - last_exit_ts) < cooldown_s:
            continue
        last_eval_ts = ts

        if weekday_only and is_weekend[i]:
            continue
        if chop_only and not htf_chop[i]:
            continue
        if htf_trend[i] == 0:
            continue

        tox = 0.55 * vpin_arr[i] + 0.25 * abs(imb5[i])
        if tox >= 0.70:
            continue
        spread_bps = ((ask - bid) / mid) * 10_000.0
        if spread_bps > max_spread_bps:
            continue

        sig_side = 0
        if mode == 0:
            # Mode 0: Classic Momentum OBI + CVD + HTF Trend
            if htf_trend[i] == 1 and imb5[i] >= obi_thr and cvd_60s[i] > 0.0 and ofi_arr[i] >= ofi_thr:
                sig_side = 1
            elif htf_trend[i] == -1 and imb5[i] <= -obi_thr and cvd_60s[i] < 0.0 and ofi_arr[i] <= -ofi_thr:
                sig_side = -1
        elif mode == 1:
            # Mode 1: Trend-Aligned Liquidity-Sweep Absorption (Buy dip in 15m uptrend once book absorbs)
            if (
                htf_trend[i] == 1
                and z300_arr[i] <= -z_thr
                and imb5[i] >= obi_thr
                and ofi_arr[i] >= ofi_thr
                and micro_edge_bps[i] >= micro_bps_thr
            ):
                sig_side = 1
            elif (
                htf_trend[i] == -1
                and z300_arr[i] >= z_thr
                and imb5[i] <= -obi_thr
                and ofi_arr[i] <= -ofi_thr
                and micro_edge_bps[i] <= -micro_bps_thr
            ):
                sig_side = -1
        elif mode == 2:
            # Mode 2: Pure Exhaustion Mean-Reversion Absorption (No HTF direction filter; pure Z300/Z90 stretch + book absorption)
            if (
                z300_arr[i] <= -z_thr
                and z90_arr[i] <= -1.0
                and imb5[i] >= obi_thr
                and ofi_arr[i] >= ofi_thr
                and micro_edge_bps[i] >= micro_bps_thr
            ):
                sig_side = 1
            elif (
                z300_arr[i] >= z_thr
                and z90_arr[i] >= 1.0
                and imb5[i] <= -obi_thr
                and ofi_arr[i] <= -ofi_thr
                and micro_edge_bps[i] <= -micro_bps_thr
            ):
                sig_side = -1
        elif mode == 3:
            # Mode 3: Stoikov Micro-Price + Multi-Level OBI + OFI Impulse (High-conviction flow alignment)
            if (
                htf_trend[i] == 1
                and imb5[i] >= obi_thr
                and ofi_arr[i] >= ofi_thr
                and micro_edge_bps[i] >= micro_bps_thr
                and cvd_60s[i] > 0.0
                and z300_arr[i] < 1.8  # Don't chase overbought blow-off tops!
            ):
                sig_side = 1
            elif (
                htf_trend[i] == -1
                and imb5[i] <= -obi_thr
                and ofi_arr[i] <= -ofi_thr
                and micro_edge_bps[i] <= -micro_bps_thr
                and cvd_60s[i] < 0.0
                and z300_arr[i] > -1.8
            ):
                sig_side = -1

        if sig_side != 0:
            tp_eff = base_tp_pct
            sl_eff = base_sl_pct
            if atr_tp_mult > 0.0:
                tp_eff = max(base_tp_pct, min(0.0320, atr_tp_mult * atr5m_pct[i]))
                sl_eff = tp_eff * (base_sl_pct / max(base_tp_pct, 1e-6))

            eq_now = max(100.0, cash)
            notional = min(eq_now * 0.80, (eq_now * 0.015) / max(sl_eff, 0.001))
            q_px = bid if sig_side == 1 else ask
            q_ahead = bid1_sz[i] if sig_side == 1 else ask1_sz[i]

            pend_side = sig_side
            pend_px = q_px
            pend_qty = notional / q_px
            pend_tp_dist = tp_eff
            pend_sl_dist = sl_eff
            pend_queue_rem = q_ahead
            pend_post_ts = ts
            attempts += 1

    final_mid = 0.5 * (best_bid[end_idx - 1] + best_ask[end_idx - 1])
    final_eq = cash + (pos_side * pos_qty * (final_mid - pos_entry) if pos_side != 0 else 0.0)
    ret_pct = (final_eq / 1_000.0 - 1.0) * 100.0
    return ret_pct, max_dd * 100.0, trades, wins, gross_wins, gross_losses, tot_fees, attempts


def load_l2_dataset(sym: str) -> dict[str, np.ndarray]:
    snap_path = Path(f"data_store/parquet/l2/crypto_perp/{sym}/snapshots.parquet")
    tick_path = Path(f"data_store/parquet/ticks/crypto_perp/{sym}/trades.parquet")

    for attempt in range(4):
        try:
            st = pq.read_table(
                snap_path,
                columns=["timestamp", "best_bid", "best_ask", "imbalance_5", "bids", "asks"],
            )
            tt = pq.read_table(tick_path, columns=["timestamp", "price", "size", "side"])
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(0.5)

    sdf = st.to_pandas().sort_values("timestamp").reset_index(drop=True)
    snap_ts_s = (sdf["timestamp"].astype("int64").to_numpy() / 1e9).astype(np.float64)
    best_bid = sdf["best_bid"].to_numpy(np.float64)
    best_ask = sdf["best_ask"].to_numpy(np.float64)
    imb5 = sdf["imbalance_5"].to_numpy(np.float64)
    bid1_sz = np.array([float(b[0][1]) if (b is not None and len(b) > 0) else 1.0 for b in sdf["bids"]], dtype=np.float64)
    ask1_sz = np.array([float(a[0][1]) if (a is not None and len(a) > 0) else 1.0 for a in sdf["asks"]], dtype=np.float64)

    tdf = tt.to_pandas().sort_values("timestamp").reset_index(drop=True)
    tick_ts_s = (tdf["timestamp"].astype("int64").to_numpy() / 1e9).astype(np.float64)
    tick_px = tdf["price"].to_numpy(np.float64)
    tick_sz = tdf["size"].to_numpy(np.float64)
    tick_side = np.where(tdf["side"].str.upper() == "BUY", 1, -1).astype(np.int8)

    (
        cvd_60s,
        vpin_arr,
        ofi_arr,
        micro_edge_bps,
        z90_arr,
        z300_arr,
        atr5m_pct,
        htf_trend,
        htf_chop,
        is_weekend,
        stale_gap,
    ) = jit_precompute_subsecond_features(
        snap_ts_s, best_bid, best_ask, bid1_sz, ask1_sz, imb5,
        tick_ts_s, tick_px, tick_sz, tick_side,
    )
    return {
        "snap_ts_s": snap_ts_s,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "bid1_sz": bid1_sz,
        "ask1_sz": ask1_sz,
        "imb5": imb5,
        "cvd_60s": cvd_60s,
        "vpin_arr": vpin_arr,
        "ofi_arr": ofi_arr,
        "micro_edge_bps": micro_edge_bps,
        "z90_arr": z90_arr,
        "z300_arr": z300_arr,
        "atr5m_pct": atr5m_pct,
        "htf_trend": htf_trend,
        "htf_chop": htf_chop,
        "is_weekend": is_weekend,
        "stale_gap": stale_gap,
        "tick_ts_s": tick_ts_s,
        "tick_px": tick_px,
        "tick_sz": tick_sz,
        "tick_side": tick_side,
    }


def main() -> int:
    t0 = time.perf_counter()
    syms = ["SOLUSDT", "UNIUSDT", "BCHUSDT", "TRXUSDT"]
    datasets = {}
    tot_snaps, tot_ticks = 0, 0
    print("Loading & precomputing ~287h (12d) real L2 orderbooks + 7.05M trade ticks via PyArrow + Numba...", flush=True)
    for s in syms:
        t_s = time.perf_counter()
        d = load_l2_dataset(s)
        hrs = (d["snap_ts_s"][-1] - d["snap_ts_s"][0]) / 3600.0
        bnh = (d["best_bid"][-1] / d["best_bid"][0] - 1.0) * 100.0
        med_sprd = float(np.median(((d["best_ask"] - d["best_bid"]) / (0.5 * (d["best_ask"] + d["best_bid"]))) * 10_000.0))
        datasets[s] = d
        tot_snaps += len(d["snap_ts_s"])
        tot_ticks += len(d["tick_ts_s"])
        print(
            f"  {s:<8} | {hrs:5.1f}h ({hrs/24:4.1f}d) | {len(d['snap_ts_s']):7,d} snaps | {len(d['tick_ts_s']):9,d} ticks | "
            f"MedSprd:{med_sprd:4.2f}bp | 12d B&H:{bnh:+6.2f}% ({time.perf_counter()-t_s:.1f}s)",
            flush=True,
        )

    # (name, mode, obi, ofi, z, micro_bp, tp, sl, atr_m, be_r, max_h, cd, max_sprd, wkday, chop)
    configs = [
        ("0. Legacy Default (+70/-35bp Momentum, 5m CD)",               0, 0.30, 0.00, 0.0, 0.0, 0.0070, 0.0035, 0.0, 99.0, 0.0,  300.0, 12.0, False, False),
        ("1. Prev Wide Swing (+160/-80bp, OBI>=0.40, Wkd+Sprd<=4)",     0, 0.40, 0.00, 0.0, 0.0, 0.0160, 0.0080, 0.0, 99.0, 0.0, 1200.0,  4.0,  True, False),
        ("2. Stoikov+OFI+TrendGap (+200/-80bp 2.5R, BE@1.2R, Wkd)",     3, 0.35, 0.18, 0.0, 0.4, 0.0200, 0.0080, 2.8,  1.2, 0.0,  900.0,  4.0,  True, False),
        ("3. Stoikov+OFI+TrendGap (+200/-80bp 2.5R, BE@1.0R, Wkd)",     3, 0.35, 0.18, 0.0, 0.4, 0.0200, 0.0080, 2.8,  1.0, 0.0,  900.0,  4.0,  True, False),
        ("4. Stoikov+OFI+TrendGap (+220/-80bp 2.75R, BE@1.1R, Wkd)",    3, 0.38, 0.20, 0.0, 0.5, 0.0220, 0.0080, 3.0,  1.1, 0.0, 1200.0,  3.5,  True, False),
        ("5. Stoikov+OFI+TrendGap (+240/-80bp 3.0R, BE@1.1R, Wkd)",     3, 0.38, 0.20, 0.0, 0.5, 0.0240, 0.0080, 3.2,  1.1, 0.0, 1200.0,  3.5,  True, False),
        ("6. Stoikov+OFI+TrendGap (+220/-80bp 2.75R, BE@1.1R, AllDay)", 3, 0.38, 0.20, 0.0, 0.5, 0.0220, 0.0080, 3.0,  1.1, 0.0, 1200.0,  3.5, False, False),
        ("7. Stoikov+OFI+TrendGap (+180/-75bp 2.4R, BE@1.0R, Wkd)",     3, 0.40, 0.22, 0.0, 0.5, 0.0180, 0.0075, 2.6,  1.0, 0.0, 1200.0,  3.5,  True, False),
    ]

    print("\n" + "=" * 120)
    print(f"REAL ~287-HOUR ({tot_snaps+tot_ticks:,d}-EVENT) L2 QUEUE-PHYSICS TOURNAMENT (2.0bp Maker, 6.5bp Taker SL, 50/50 Walk-Forward)")
    print("=" * 120)

    for cname, mode, obi_t, ofi_t, z_t, mp_t, tp, sl, atr_m, be_r, max_h, cd, msprd, wkday, chop in configs:
        ret_f, ret_is, ret_oos, max_dd_w = 0.0, 0.0, 0.0, 0.0
        trd_t, win_t, gw_t, gl_t, fee_t, att_t = 0, 0, 0.0, 0.0, 0.0, 0
        per_sym = []

        for s in syms:
            d = datasets[s]
            n = len(d["snap_ts_s"])
            mid_i = n // 2
            args_common = (
                d["snap_ts_s"], d["best_bid"], d["best_ask"], d["bid1_sz"], d["ask1_sz"],
                d["imb5"], d["cvd_60s"], d["vpin_arr"], d["ofi_arr"], d["micro_edge_bps"],
                d["z90_arr"], d["z300_arr"], d["atr5m_pct"], d["htf_trend"], d["htf_chop"],
                d["is_weekend"], d["stale_gap"], d["tick_ts_s"], d["tick_px"], d["tick_sz"], d["tick_side"],
            )
            tail_args = (mode, obi_t, ofi_t, z_t, mp_t, tp, sl, atr_m, be_r, max_h, cd, msprd, wkday, chop, 2.0, 6.5)
            rf, ddf, trf, wf, gwf, glf, feef, attf = jit_simulate_scalper_mode(*args_common, 0, n, *tail_args)
            ris, _, _, _, _, _, _, _ = jit_simulate_scalper_mode(*args_common, 0, mid_i, *tail_args)
            roos, _, _, _, _, _, _, _ = jit_simulate_scalper_mode(*args_common, mid_i, n, *tail_args)

            ret_f += rf / 4.0
            ret_is += ris / 4.0
            ret_oos += roos / 4.0
            max_dd_w = max(max_dd_w, ddf)
            trd_t += trf
            win_t += wf
            gw_t += gwf
            gl_t += glf
            fee_t += feef
            att_t += attf
            per_sym.append(f"{s[:3]}:{rf:+.2f}%({trf})")

        wr = (win_t / max(trd_t, 1)) * 100.0
        pf = gw_t / max(gl_t, 1e-6) if trd_t > 0 else 0.0
        fr = (trd_t / max(att_t, 1)) * 100.0
        tag = "  <-- BOTH IS & OOS POSITIVE!" if (ret_is > 0.0 and ret_oos > 0.0 and trd_t >= 12) else ""
        print(
            f"\n  {cname}{tag}\n"
            f"    12d Avg Ret: {ret_f:+6.2f}% (IS 143h: {ret_is:+6.2f}% | OOS 143h: {ret_oos:+6.2f}%) | MaxDD: {max_dd_w:4.2f}% | PF: {pf:4.2f}\n"
            f"    Trades: {trd_t:4d} (Fill {fr:4.1f}%) | Win: {wr:4.1f}% | NetWin/Loss: +${gw_t:.1f}/-${gl_t:.1f} | Fees: ${fee_t:6.2f}\n"
            f"    Per-Pair: {' | '.join(per_sym)}",
            flush=True,
        )

    print(f"\nCompleted {tot_snaps+tot_ticks:,d}-event L2 queue-physics tournament in {time.perf_counter() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
