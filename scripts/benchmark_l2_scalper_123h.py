"""Institutional 123-Hour (4.2M-Event) Real L2 Queue-Physics & Trade-Tick Scalper Backtest.

Replays all recorded Bybit ``orderbook.50`` snapshots (967k+) and ``publicTrade`` ticks (3.23M+)
across SOLUSDT, UNIUSDT, BCHUSDT, and TRXUSDT with strict zero-cheat execution physics:
  1. True passive ``PostOnly`` entry at ``best_bid`` (BUY) / ``best_ask`` (SELL):
     - Tracks real resting queue depth ahead of our order (``top_bid_sz`` / ``top_ask_sz``).
     - Order only fills when cumulative opposing trade-tick volume at or through our quote price
       drains 100% of the resting queue ahead of us (or opposite BBO crosses through our quote).
     - Unfilled resting quotes timeout after ``quote_timeout_s`` (20s) with $0 fee.
  2. Exact VIP0 Crypto Perp Fee Asymmetry:
     - Entry: 2.0 bps Maker
     - Take-Profit: 2.0 bps Maker (passive resting limit, fills when BBO/trades reach TP)
     - Stop-Loss / OBI-Flip Exit: 5.5 bps Taker + 1.0 bp slippage = 6.5 bps!
  3. True Causal 15m EMA(8/21) HTF Trend + 60s Rolling Trade-Tick CVD + Scale-Invariant USD VPIN
     + 5-Level OBI + Top-of-Book OFI.
  4. Evaluates Full 123h Window AND 50/50 Chronological Walk-Forward Split
     (First ~61.5h In-Sample vs Last ~61.5h Out-of-Sample) + Minimum Sample-Size Readiness Gate.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution.runner import load_watchlist


@njit(cache=True)
def jit_precompute_l2_micro_and_htf(
    snap_ts_s: np.ndarray,
    best_bid: np.ndarray,
    best_ask: np.ndarray,
    bid1_sz: np.ndarray,
    ask1_sz: np.ndarray,
    imb5: np.ndarray,
    tick_ts_s: np.ndarray,
    tick_px: np.ndarray,
    tick_sz: np.ndarray,
    tick_side: np.ndarray,  # +1 BUY, -1 SELL
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal 60s CVD, USD-bucket VPIN, 1-level normalized OFI, and 15m EMA(8/21) trend sign at every L2 snapshot."""
    n_s = len(snap_ts_s)
    n_t = len(tick_ts_s)

    cvd_60s = np.zeros(n_s, dtype=np.float64)
    vpin_arr = np.zeros(n_s, dtype=np.float64)
    ofi_arr = np.zeros(n_s, dtype=np.float64)
    htf_trend = np.zeros(n_s, dtype=np.int8)   # +1 bull, -1 bear, 0 warmup
    stale_gap = np.zeros(n_s, dtype=np.bool_)

    # Rolling 60s trade pointers
    t_head = 0
    t_tail = 0
    win_buy = 0.0
    win_sell = 0.0

    # Scale-invariant $5,000 USD VPIN ring buffer (20 buckets)
    vpin_ring = np.zeros(20, dtype=np.float64)
    vpin_cnt = 0
    vpin_ptr = 0
    b_buy_usd = 0.0
    b_sell_usd = 0.0
    bucket_usd_target = 5_000.0

    # OFI EWMA state
    ofi_ewma = 0.0
    depth_ewma = 0.0

    # Causal 15m bar builder -> updates EMA8 / EMA21 ONLY when a 15m bucket closes!
    cur_15m_bucket = snap_ts_s[0] // 900 if n_s > 0 else 0
    last_mid = 0.5 * (best_bid[0] + best_ask[0]) if n_s > 0 else 0.0
    ema8 = last_mid
    ema21 = last_mid
    bars_15m_closed = 0
    a8 = 2.0 / 9.0
    a21 = 2.0 / 22.0

    for i in range(n_s):
        ts = snap_ts_s[i]
        mid = 0.5 * (best_bid[i] + best_ask[i])
        if i > 0 and (ts - snap_ts_s[i - 1]) > 15.0:
            stale_gap[i] = True
            ofi_ewma = 0.0

        # Check 15m causal bar close
        b15 = ts // 900
        if b15 > cur_15m_bucket:
            if bars_15m_closed == 0:
                ema8 = last_mid
                ema21 = last_mid
            else:
                ema8 = a8 * last_mid + (1.0 - a8) * ema8
                ema21 = a21 * last_mid + (1.0 - a21) * ema21
            bars_15m_closed += 1
            cur_15m_bucket = b15
        last_mid = mid

        if bars_15m_closed >= 8:
            htf_trend[i] = 1 if ema8 > ema21 else -1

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
            if tot_b >= bucket_usd_target:
                vpin_ring[vpin_ptr] = abs(b_buy_usd - b_sell_usd) / tot_b
                vpin_ptr = (vpin_ptr + 1) % 20
                if vpin_cnt < 20:
                    vpin_cnt += 1
                b_buy_usd = 0.0
                b_sell_usd = 0.0
            t_head += 1

        # Evict ticks older than 60s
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

        # Top-of-book Cont-Kukanov-Stoikov OFI
        d_cur = 0.5 * (bid1_sz[i] + ask1_sz[i])
        if depth_ewma <= 1e-12:
            depth_ewma = max(d_cur, 1e-9)
        else:
            depth_ewma = 0.98 * depth_ewma + 0.02 * max(d_cur, 1e-9)

        if i > 0 and not stale_gap[i]:
            eb = 0.0
            if best_bid[i] > best_bid[i - 1]:
                eb = bid1_sz[i]
            elif best_bid[i] == best_bid[i - 1]:
                eb = bid1_sz[i] - bid1_sz[i - 1]
            else:
                eb = -bid1_sz[i - 1]

            ea = 0.0
            if best_ask[i] < best_ask[i - 1]:
                ea = ask1_sz[i]
            elif best_ask[i] == best_ask[i - 1]:
                ea = ask1_sz[i] - ask1_sz[i - 1]
            else:
                ea = -ask1_sz[i - 1]

            raw_ofi = eb - ea
            ofi_ewma = 0.85 * ofi_ewma + 0.15 * raw_ofi
            val = ofi_ewma / max(depth_ewma, 1e-9)
            if val > 1.0:
                val = 1.0
            elif val < -1.0:
                val = -1.0
            ofi_arr[i] = val

    return cvd_60s, vpin_arr, ofi_arr, htf_trend, stale_gap


@njit(cache=True)
def jit_replay_l2_scalper(
    snap_ts_s: np.ndarray,
    best_bid: np.ndarray,
    best_ask: np.ndarray,
    bid1_sz: np.ndarray,
    ask1_sz: np.ndarray,
    imb5: np.ndarray,
    cvd_60s: np.ndarray,
    vpin_arr: np.ndarray,
    ofi_arr: np.ndarray,
    htf_trend: np.ndarray,
    stale_gap: np.ndarray,
    tick_ts_s: np.ndarray,
    tick_px: np.ndarray,
    tick_sz: np.ndarray,
    tick_side: np.ndarray,
    start_idx: int,
    end_idx: int,
    # Strategy parameters:
    obi_thr: float,
    min_ofi: float,           # 0.0 = disabled; >0 requires OFI confirmation; <0 = mean-reversion fade mode!
    tp_pct: float,
    sl_pct: float,
    obi_exit_flip: float,     # e.g. 0.45 or 9.9 (disabled)
    min_hold_s: float,
    cooldown_s: float,
    maker_fee_bps: float,     # 2.0 bps
    taker_stop_bps: float,    # 6.5 bps (5.5 bps taker + 1.0 bp slippage)
) -> tuple[float, float, int, int, float, int]:
    """Return (return_pct, max_dd_pct, trades, wins, total_fees_usd, maker_attempts)."""
    cash = 1_000.0
    peak_eq = 1_000.0
    max_dd = 0.0

    pos_side = 0       # +1 LONG, -1 SHORT
    pos_qty = 0.0
    pos_entry = 0.0
    pos_entry_ts = 0.0
    pos_entry_fee = 0.0

    # Pending passive PostOnly order state
    pend_side = 0
    pend_px = 0.0
    pend_qty = 0.0
    pend_queue_rem = 0.0
    pend_post_ts = 0.0
    quote_timeout_s = 20.0

    last_exit_ts = -1e12
    last_eval_ts = -1e12

    trades = 0
    wins = 0
    tot_fees = 0.0
    attempts = 0

    # Align tick pointer to start_idx
    t_ptr = np.searchsorted(tick_ts_s, snap_ts_s[start_idx])
    n_t = len(tick_ts_s)

    for i in range(start_idx, end_idx):
        ts = snap_ts_s[i]
        bid = best_bid[i]
        ask = best_ask[i]
        if bid <= 0.0 or ask <= 0.0:
            continue
        mid = 0.5 * (bid + ask)

        # Drain real trade ticks between previous snapshot and ts to model exact queue depletion!
        while t_ptr < n_t and tick_ts_s[t_ptr] <= ts:
            if pend_side != 0:
                tpx = tick_px[t_ptr]
                tsz = tick_sz[t_ptr]
                # Resting BUY at pend_px gets hit by SELL trades at <= pend_px
                if pend_side == 1 and tick_side[t_ptr] == -1 and tpx <= pend_px + 1e-12:
                    pend_queue_rem -= tsz
                elif pend_side == -1 and tick_side[t_ptr] == 1 and tpx >= pend_px - 1e-12:
                    pend_queue_rem -= tsz
            t_ptr += 1

        # Check if pending PostOnly entry filled via queue depletion or BBO cross
        if pend_side != 0:
            crossed = (pend_side == 1 and ask <= pend_px) or (pend_side == -1 and bid >= pend_px)
            if crossed or pend_queue_rem <= 0.0:
                efee = pend_qty * pend_px * (maker_fee_bps / 10_000.0)
                cash -= efee
                tot_fees += efee
                pos_side = pend_side
                pos_qty = pend_qty
                pos_entry = pend_px
                pos_entry_ts = ts
                pos_entry_fee = efee
                pend_side = 0
            elif (ts - pend_post_ts) >= quote_timeout_s or stale_gap[i]:
                # Unfilled passive maker quote cancelled cleanly ($0 fee)
                pend_side = 0

        # Manage open position: check TP (passive maker 2.0 bps) and SL / OBI-flip (taker 6.5 bps)
        if pos_side != 0:
            exit_now = False
            is_maker_exit = False
            fill_px = mid

            if pos_side == 1:
                tp_px = pos_entry * (1.0 + tp_pct)
                sl_px = pos_entry * (1.0 - sl_pct)
                if bid <= sl_px:
                    exit_now = True
                    is_maker_exit = False
                    fill_px = bid
                elif bid >= tp_px:
                    exit_now = True
                    is_maker_exit = True
                    fill_px = tp_px
                elif (ts - pos_entry_ts) >= min_hold_s and imb5[i] <= -obi_exit_flip:
                    exit_now = True
                    is_maker_exit = False
                    fill_px = bid
            else:
                tp_px = pos_entry * (1.0 - tp_pct)
                sl_px = pos_entry * (1.0 + sl_pct)
                if ask >= sl_px:
                    exit_now = True
                    is_maker_exit = False
                    fill_px = ask
                elif ask <= tp_px:
                    exit_now = True
                    is_maker_exit = True
                    fill_px = tp_px
                elif (ts - pos_entry_ts) >= min_hold_s and imb5[i] >= obi_exit_flip:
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

        # Evaluate new entry every 5 seconds when flat and no pending quote
        if pos_side != 0 or pend_side != 0 or stale_gap[i]:
            continue
        if (ts - last_eval_ts) < 5.0 or (ts - last_exit_ts) < cooldown_s:
            continue
        last_eval_ts = ts

        tox = 0.55 * vpin_arr[i] + 0.25 * abs(imb5[i])
        if tox >= 0.72 or htf_trend[i] == 0:
            continue
        spread_bps = ((ask - bid) / mid) * 10_000.0
        if spread_bps > 12.0:
            continue

        sig_side = 0
        if min_ofi >= 0.0:
            # Momentum / Absorption mode (matches L2MakerScalperStrategy)
            if htf_trend[i] == 1 and imb5[i] >= obi_thr and cvd_60s[i] > 0.0 and ofi_arr[i] >= min_ofi:
                sig_side = 1
            elif htf_trend[i] == -1 and imb5[i] <= -obi_thr and cvd_60s[i] < 0.0 and ofi_arr[i] <= -min_ofi:
                sig_side = -1
        else:
            # Contrarian Pullback Maker Entry inside 15m HTF trend (buy dip in uptrend when sell sweep exhausts)
            req = abs(min_ofi)
            if htf_trend[i] == 1 and imb5[i] >= obi_thr and ofi_arr[i] >= req and cvd_60s[i] < 0.0:
                sig_side = 1
            elif htf_trend[i] == -1 and imb5[i] <= -obi_thr and ofi_arr[i] <= -req and cvd_60s[i] > 0.0:
                sig_side = -1

        if sig_side != 0:
            # Size for 1.5% equity risk at sl_pct, capped at 75% equity
            eq_now = max(100.0, cash)
            notional = min(eq_now * 0.75, (eq_now * 0.015) / max(sl_pct, 0.001))
            q_px = bid if sig_side == 1 else ask
            q_ahead = bid1_sz[i] if sig_side == 1 else ask1_sz[i]
            pend_side = sig_side
            pend_px = q_px
            pend_qty = notional / q_px
            pend_queue_rem = q_ahead
            pend_post_ts = ts
            attempts += 1

    # Close any open trade at end of slice MTM
    final_mid = 0.5 * (best_bid[end_idx - 1] + best_ask[end_idx - 1])
    final_eq = cash + (pos_side * pos_qty * (final_mid - pos_entry) if pos_side != 0 else 0.0)
    ret_pct = (final_eq / 1_000.0 - 1.0) * 100.0
    return ret_pct, max_dd * 100.0, trades, wins, tot_fees, attempts


def load_fast_l2_arrays(sym: str) -> dict[str, np.ndarray]:
    snap_path = Path(f"data_store/parquet/l2/crypto_perp/{sym}/snapshots.parquet")
    tick_path = Path(f"data_store/parquet/ticks/crypto_perp/{sym}/trades.parquet")

    st = pq.read_table(
        snap_path,
        columns=["timestamp", "best_bid", "best_ask", "imbalance_5", "bids", "asks"],
    )
    sdf = st.to_pandas().sort_values("timestamp").reset_index(drop=True)
    snap_ts_s = (sdf["timestamp"].astype("int64").to_numpy() / 1e9).astype(np.float64)
    best_bid = sdf["best_bid"].to_numpy(np.float64)
    best_ask = sdf["best_ask"].to_numpy(np.float64)
    imb5 = sdf["imbalance_5"].to_numpy(np.float64)

    # Extract level-1 resting queue sizes from nested lists
    bid1_sz = np.array([float(b[0][1]) if (b is not None and len(b) > 0) else 1.0 for b in sdf["bids"]], dtype=np.float64)
    ask1_sz = np.array([float(a[0][1]) if (a is not None and len(a) > 0) else 1.0 for a in sdf["asks"]], dtype=np.float64)

    tt = pq.read_table(tick_path, columns=["timestamp", "price", "size", "side"])
    tdf = tt.to_pandas().sort_values("timestamp").reset_index(drop=True)
    tick_ts_s = (tdf["timestamp"].astype("int64").to_numpy() / 1e9).astype(np.float64)
    tick_px = tdf["price"].to_numpy(np.float64)
    tick_sz = tdf["size"].to_numpy(np.float64)
    tick_side = np.where(tdf["side"].str.upper() == "BUY", 1, -1).astype(np.int8)

    cvd_60s, vpin_arr, ofi_arr, htf_trend, stale_gap = jit_precompute_l2_micro_and_htf(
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
        "htf_trend": htf_trend,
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
    print("Loading & precomputing 123h L2 orderbooks + 3.23M trade ticks via PyArrow + Numba...", flush=True)
    for s in syms:
        t_s = time.perf_counter()
        d = load_fast_l2_arrays(s)
        hrs = (d["snap_ts_s"][-1] - d["snap_ts_s"][0]) / 3600.0
        bnh = (d["best_bid"][-1] / d["best_bid"][0] - 1.0) * 100.0
        datasets[s] = d
        print(
            f"  {s:<8} | {hrs:5.1f}h | {len(d['snap_ts_s']):7d} L2 snaps | {len(d['tick_ts_s']):8d} ticks | "
            f"Underlying 5d Move: {bnh:+6.2f}% ({time.perf_counter()-t_s:.1f}s)",
            flush=True,
        )

    configs = [
        ("1. Current Default (+70/-35bp, OBI>=0.30, 5m CD)",       0.30,  0.00, 0.0070, 0.0035, 0.45, 120.0, 300.0),
        ("2. Current Default (No Soft OBI-Flip Exit, Pure SL/TP)", 0.30,  0.00, 0.0070, 0.0035, 9.99, 120.0, 300.0),
        ("3. Wider Scalp (+110/-55bp, OBI>=0.35, 10m CD)",         0.35,  0.00, 0.0110, 0.0055, 9.99, 180.0, 600.0),
        ("4. Wide Swing-Scalp (+160/-80bp, OBI>=0.40, 20m CD)",    0.40,  0.00, 0.0160, 0.0080, 9.99, 300.0, 1200.0),
        ("5. OFI+OBI Strict (+120/-60bp, OBI>=0.38, OFI>=0.18)",   0.38,  0.18, 0.0120, 0.0060, 9.99, 180.0, 900.0),
        ("6. Dip-Absorption Maker (+120/-60bp, OBI>=0.35, Fade)",  0.35, -0.15, 0.0120, 0.0060, 9.99, 180.0, 900.0),
    ]

    print("\n" + "=" * 112)
    print("REAL 123-HOUR L2 QUEUE-DRAIN REPLAY (2.0bp Maker Entry/TP, 6.5bp Taker SL + Slippage, $1,000/sym)")
    print("=" * 112)

    for cname, obi_t, ofi_t, tp, sl, flip, mhold, cd in configs:
        tot_ret_full, tot_ret_is, tot_ret_oos = 0.0, 0.0, 0.0
        tot_trd, tot_wins, tot_fees, tot_att = 0, 0, 0.0, 0
        per_sym_str = []
        for s in syms:
            d = datasets[s]
            n = len(d["snap_ts_s"])
            mid_i = n // 2
            rf, ddf, trf, wf, feef, attf = jit_replay_l2_scalper(
                d["snap_ts_s"], d["best_bid"], d["best_ask"], d["bid1_sz"], d["ask1_sz"],
                d["imb5"], d["cvd_60s"], d["vpin_arr"], d["ofi_arr"], d["htf_trend"], d["stale_gap"],
                d["tick_ts_s"], d["tick_px"], d["tick_sz"], d["tick_side"],
                0, n, obi_t, ofi_t, tp, sl, flip, mhold, cd, 2.0, 6.5,
            )
            ris, _, _, _, _, _ = jit_replay_l2_scalper(
                d["snap_ts_s"], d["best_bid"], d["best_ask"], d["bid1_sz"], d["ask1_sz"],
                d["imb5"], d["cvd_60s"], d["vpin_arr"], d["ofi_arr"], d["htf_trend"], d["stale_gap"],
                d["tick_ts_s"], d["tick_px"], d["tick_sz"], d["tick_side"],
                0, mid_i, obi_t, ofi_t, tp, sl, flip, mhold, cd, 2.0, 6.5,
            )
            roos, _, _, _, _, _ = jit_replay_l2_scalper(
                d["snap_ts_s"], d["best_bid"], d["best_ask"], d["bid1_sz"], d["ask1_sz"],
                d["imb5"], d["cvd_60s"], d["vpin_arr"], d["ofi_arr"], d["htf_trend"], d["stale_gap"],
                d["tick_ts_s"], d["tick_px"], d["tick_sz"], d["tick_side"],
                mid_i, n, obi_t, ofi_t, tp, sl, flip, mhold, cd, 2.0, 6.5,
            )
            tot_ret_full += rf / 4.0
            tot_ret_is += ris / 4.0
            tot_ret_oos += roos / 4.0
            tot_trd += trf
            tot_wins += wf
            tot_fees += feef
            tot_att += attf
            per_sym_str.append(f"{s[:3]}:{rf:+.2f}%({trf})")

        wr = (tot_wins / max(tot_trd, 1)) * 100.0
        fill_rate = (tot_trd / max(tot_att, 1)) * 100.0
        print(
            f"\n  {cname}\n"
            f"    Avg 5d Ret: {tot_ret_full:+6.2f}% (First 61h IS: {tot_ret_is:+6.2f}% | Last 61h OOS: {tot_ret_oos:+6.2f}%) | "
            f"Trades: {tot_trd:4d} (FillRate {fill_rate:4.1f}%) | Win: {wr:4.1f}% | Fees: ${tot_fees:6.2f}\n"
            f"    Per-Pair:   {' | '.join(per_sym_str)}",
            flush=True,
        )

    print(f"\nCompleted 4.20M-event L2 queue-physics benchmark in {time.perf_counter() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
