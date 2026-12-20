"""Fast Vectorized 3-Year Purged Walk-Forward Trainer for ConformalLightGBMSizer (New-Age Step 1).

Usage:
    python scripts/train_conformal_sizer.py                                  # Evaluate on 3Y parquet (or 1Y fallback)
    python scripts/train_conformal_sizer.py --promote                        # Save config/conformal_sizer.json ONLY if strictly better OOS
    python scripts/train_conformal_sizer.py --parquet-dir data_store/parquet # Evaluate on 1Y parquet

Harvests causal MultiPod v2 trades across all watchlist pairs in seconds (precomputing causal
1h & completed-4h indicators once per pair with zero lookahead), then benchmarks:
  1. Unfiltered MultiPod v2 baseline
  2. Linear Logistic MetaLabeler (5-fold Purged Walk-Forward CV)
  3. Monotonic LightGBM + Split Conformal Sizer (5-fold Purged Walk-Forward CV + empirical coverage check)
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.store import ParquetBarStore
from execution.runner import WatchlistEntry, load_watchlist
from scripts.auto_retrain_meta_labeler import purged_kfold_splits
from strategy.conformal_sizer import ConformalLightGBMSizer
from strategy.crypto_algos import (
    _fast_std_df,
    _resample_ohlcv,
    compute_adx_series,
    compute_atr_series,
    compute_supertrend,
)
from strategy.crypto_research import _ema
from strategy.meta_labeler import MetaLabelerModel, extract_meta_features


def harvest_multipod_v2_trades_fast(
    entry: WatchlistEntry,
    parquet_dir: Path,
    *,
    fee_slip_bps_each_way: float = 3.0,
) -> list[tuple[datetime, np.ndarray, float, float]]:
    """Precompute causal 1h/4h MultiPod v2 indicators and extract features only at actual trade entries."""
    store = ParquetBarStore(parquet_dir)
    raw_df = store.load_dataframe(entry.instrument, entry.timeframe)
    if raw_df.empty or len(raw_df) < 220:
        return []

    ltf = _fast_std_df(raw_df).reset_index(drop=True)
    htf = _resample_ohlcv(ltf, "4h", drop_incomplete=False).reset_index(drop=True)
    if len(htf) < 35:
        return []

    n = len(ltf)
    open_px = ltf["open"].to_numpy(dtype=float)
    high_px = ltf["high"].to_numpy(dtype=float)
    low_px = ltf["low"].to_numpy(dtype=float)
    close_px = ltf["close"].to_numpy(dtype=float)

    # Precompute 1h indicators
    ltf_st, ltf_dir = compute_supertrend(ltf, period=10, multiplier=3.5)
    atr14 = compute_atr_series(ltf, period=14)
    ema20 = _ema(close_px, 20)
    atr22 = compute_atr_series(ltf, period=22)
    roll_max22 = pd.Series(high_px).rolling(22, min_periods=22).max().to_numpy(dtype=float)
    roll_min22 = pd.Series(low_px).rolling(22, min_periods=22).min().to_numpy(dtype=float)

    # Precompute 4h indicators & strictly causal completed-bar index mapping:
    # A 4h bar stamped at T finishes at T + 4h; a 1h bar stamped at t finishes at t + 1h.
    _, htf_st_dir = compute_supertrend(htf, period=10, multiplier=3.5)
    htf_adx = compute_adx_series(htf, period=14)
    htf_close = htf["close"].to_numpy(dtype=float)
    htf_ema_fast = _ema(htf_close, 10)
    htf_ema_slow = _ema(htf_close, 30)
    htf_bias = np.where(htf_ema_fast > htf_ema_slow, 1, np.where(htf_ema_fast < htf_ema_slow, -1, 0))

    ltf_end_ns = (ltf["timestamp"] + pd.Timedelta(hours=1)).astype("int64").to_numpy()
    htf_end_ns = (htf["timestamp"] + pd.Timedelta(hours=4)).astype("int64").to_numpy()
    htf_idx_for_ltf = np.searchsorted(htf_end_ns, ltf_end_ns, side="right") - 1

    fee_frac = fee_slip_bps_each_way / 10_000.0
    pos_side = 0  # +1 long, -1 short, 0 flat
    owner_pod = 0  # 1 = supertrend_adx, 2 = chandelier_trend_adx28
    entry_px = 0.0
    stop_px = 0.0
    entry_bar_idx = 0
    pending_side = 0
    pending_pod = 0
    pending_stop = 0.0

    records: list[tuple[datetime, np.ndarray, float, float]] = []

    for i in range(80, n):
        # 1. Execute pending signal at bar i open
        if pending_side != 0:
            if pending_side == 99 and pos_side != 0:
                fill_px = open_px[i] * (1.0 - fee_frac * pos_side)
                gross_ret = pos_side * (fill_px - entry_px) / max(entry_px, 1e-12)
                net_ret = gross_ret - fee_frac
                _append_trade_record(ltf, entry.timeframe, entry_bar_idx, net_ret, records)
                pos_side = 0
                owner_pod = 0
            elif pos_side == 0 and pending_side in (1, -1):
                fill_px = open_px[i] * (1.0 + fee_frac * pending_side)
                # Guard against gap past stop on open
                if (pending_side == 1 and pending_stop < fill_px) or (pending_side == -1 and pending_stop > fill_px):
                    pos_side = pending_side
                    owner_pod = pending_pod
                    entry_px = fill_px
                    stop_px = pending_stop
                    entry_bar_idx = i
            pending_side = 0
            pending_pod = 0
            pending_stop = 0.0

        # 2. Check intrabar stop-loss on active position
        if pos_side == 1 and low_px[i] <= stop_px:
            fill_px = min(open_px[i], stop_px) * (1.0 - fee_frac)
            net_ret = (fill_px - entry_px) / max(entry_px, 1e-12) - fee_frac
            _append_trade_record(ltf, entry.timeframe, entry_bar_idx, net_ret, records)
            pos_side = 0
            owner_pod = 0
            continue
        if pos_side == -1 and high_px[i] >= stop_px:
            fill_px = max(open_px[i], stop_px) * (1.0 + fee_frac)
            net_ret = -(fill_px - entry_px) / max(entry_px, 1e-12) - fee_frac
            _append_trade_record(ltf, entry.timeframe, entry_bar_idx, net_ret, records)
            pos_side = 0
            owner_pod = 0
            continue

        h_idx = int(htf_idx_for_ltf[i])
        if h_idx < 31 or i >= n - 1:
            continue

        h_dir = int(htf_st_dir[h_idx])
        h_adx = float(htf_adx[h_idx])
        h_b = int(htf_bias[h_idx])
        c_now = float(close_px[i])

        # 3. Check owner pod exit condition at bar close -> fills at next bar open
        if pos_side != 0:
            if owner_pod == 1:
                if (pos_side == 1 and (ltf_dir[i] == -1 or h_dir == -1)) or (
                    pos_side == -1 and (ltf_dir[i] == 1 or h_dir == 1)
                ):
                    pending_side = 99
            elif owner_pod == 2 and not np.isnan(roll_max22[i]):
                ch_long = float(roll_max22[i] - 3.0 * atr22[i])
                ch_short = float(roll_min22[i] + 3.0 * atr22[i])
                if (pos_side == 1 and (c_now < ch_long or h_b < 0)) or (
                    pos_side == -1 and (c_now > ch_short or h_b > 0)
                ):
                    pending_side = 99
            continue

        # 4. Flat: evaluate Pod 1 (Supertrend 3.5, ADX >= 28), then Pod 2 (Chandelier ADX >= 28)
        if h_adx < 28.0:
            continue

        if h_dir == 1 and ltf_dir[i] == 1 and ltf_dir[i - 1] == -1:
            pending_side = 1
            pending_pod = 1
            pending_stop = max(1e-8, min(float(ltf_st[i]), c_now - 2.0 * float(atr14[i])))
            continue
        if h_dir == -1 and ltf_dir[i] == -1 and ltf_dir[i - 1] == 1:
            pending_side = -1
            pending_pod = 1
            pending_stop = max(float(ltf_st[i]), c_now + 2.0 * float(atr14[i]))
            continue

        if not np.isnan(roll_max22[i]):
            ch_long = float(roll_max22[i] - 3.0 * atr22[i])
            ch_short = float(roll_min22[i] + 3.0 * atr22[i])
            if h_b > 0 and c_now > ema20[i] + 1.5 * atr22[i] and c_now > ch_long:
                pending_side = 1
                pending_pod = 2
                pending_stop = max(1e-8, min(ch_long, c_now - 1.5 * float(atr22[i])))
            elif h_b < 0 and c_now < ema20[i] - 1.5 * atr22[i] and c_now < ch_short:
                pending_side = -1
                pending_pod = 2
                pending_stop = max(ch_short, c_now + 1.5 * float(atr22[i]))

    return records


def _append_trade_record(
    ltf: pd.DataFrame,
    timeframe: str,
    entry_bar_idx: int,
    net_ret: float,
    records: list[tuple[datetime, np.ndarray, float, float]],
) -> None:
    if entry_bar_idx < 75:
        return
    # Strictly causal slice ending at signal bar (entry_bar_idx - 1) before open fill at entry_bar_idx
    win_df = ltf.iloc[max(0, entry_bar_idx - 200) : entry_bar_idx]
    feats = extract_meta_features({timeframe: win_df}, entry_timeframe=timeframe, trend_timeframe="4h")
    if feats is None:
        return
    entry_dt = ltf["timestamp"].iloc[entry_bar_idx].to_pydatetime()
    records.append((entry_dt, feats, 1.0 if net_ret > 0.0 else 0.0, float(net_ret)))


def _metrics(rets: np.ndarray) -> dict[str, float]:
    if len(rets) == 0:
        return {"trades": 0, "pf": 0.0, "mean_ret_pct": 0.0, "win_pct": 0.0, "sum_ret_pct": 0.0}
    wins = rets[rets > 0.0]
    losses = np.abs(rets[rets <= 0.0])
    pf = float(np.sum(wins) / np.sum(losses)) if len(losses) > 0 and np.sum(losses) > 0 else 0.0
    return {
        "trades": int(len(rets)),
        "pf": round(pf, 3),
        "mean_ret_pct": round(float(np.mean(rets)) * 100.0, 3),
        "win_pct": round(float(np.mean(rets > 0.0)) * 100.0, 1),
        "sum_ret_pct": round(float(np.sum(rets)) * 100.0, 1),
    }


def evaluate_conformal_oos(
    X: np.ndarray,
    rets: np.ndarray,
    *,
    alpha: float = 0.20,
    min_expected_return: float = 0.0010,
    min_lower_bound: float = -0.055,
    n_splits: int = 5,
    embargo: int = 10,
) -> dict[str, float]:
    """Run 5-fold Purged Walk-Forward CV for ConformalLightGBMSizer and check empirical coverage."""
    r_hat_all = np.zeros(len(rets), dtype=float)
    lo_all = np.zeros(len(rets), dtype=float)
    hi_all = np.zeros(len(rets), dtype=float)

    for tr_idx, va_idx in purged_kfold_splits(len(X), n_splits=n_splits, embargo=embargo):
        sizer = ConformalLightGBMSizer.fit(X[tr_idx], rets[tr_idx], alpha=alpha, embargo=embargo)
        r_hat, lo, hi = sizer.predict_batch(X[va_idx])
        r_hat_all[va_idx] = r_hat
        lo_all[va_idx] = lo
        hi_all[va_idx] = hi

    oos_coverage = float(np.mean((rets >= lo_all) & (rets <= hi_all)))
    keep_mask = (r_hat_all >= min_expected_return) & (lo_all >= min_lower_bound)
    m = _metrics(rets[keep_mask])
    m["oos_coverage"] = round(oos_coverage, 4)
    return m


def main() -> int:
    parser = argparse.ArgumentParser(description="Purged Walk-Forward Trainer for ConformalLightGBMSizer.")
    parser.add_argument("--watchlist", type=Path, default=Path("config/watchlist.yaml"))
    parser.add_argument("--parquet-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("config/conformal_sizer.json"))
    parser.add_argument("--alpha", type=float, default=0.20)
    parser.add_argument("--min-exp-ret", type=float, default=0.0010)
    parser.add_argument("--min-lower-bound", type=float, default=-0.055)
    parser.add_argument("--save-shadow", action="store_true", help="Save trained weights to config/conformal_sizer.json for optional --conformal-filter use.")
    parser.add_argument("--promote", action="store_true", help="Promote weights ONLY if OOS PF and Mean Return strictly beat unfiltered baseline.")
    args = parser.parse_args()

    parquet_dir = args.parquet_dir
    if parquet_dir is None:
        p3y = Path("data_store/parquet_3y")
        parquet_dir = p3y if p3y.exists() else Path("data_store/parquet")

    t0 = time.perf_counter()
    entries = load_watchlist(args.watchlist)
    all_records: list[tuple[datetime, np.ndarray, float, float]] = []
    pairs_used = 0
    for e in entries:
        recs = harvest_multipod_v2_trades_fast(e, parquet_dir)
        if recs:
            pairs_used += 1
            all_records.extend(recs)

    all_records.sort(key=lambda r: r[0])
    elapsed = time.perf_counter() - t0
    if len(all_records) < 80:
        print(f"Insufficient trades ({len(all_records)}) in {parquet_dir}.")
        return 1

    X = np.vstack([r[1] for r in all_records])
    y = np.array([r[2] for r in all_records], dtype=float)
    rets = np.array([r[3] for r in all_records], dtype=float)

    base_m = _metrics(rets)

    # Linear MetaLabeler 5-fold Purged OOS comparison
    lin_probs = np.zeros(len(rets), dtype=float)
    for tr_idx, va_idx in purged_kfold_splits(len(X), n_splits=5, embargo=10):
        lm = MetaLabelerModel.fit(X[tr_idx], y[tr_idx], l2_reg=5.0)
        for idx in va_idx:
            lin_probs[idx] = lm.predict_proba(X[idx])
    lin_m = _metrics(rets[lin_probs >= 0.38])

    conf_m = evaluate_conformal_oos(
        X,
        rets,
        alpha=args.alpha,
        min_expected_return=args.min_exp_ret,
        min_lower_bound=args.min_lower_bound,
        n_splits=5,
        embargo=10,
    )

    print(f"\n=== Step 1: 3-Year Purged Walk-Forward OOS Benchmark ({pairs_used} pairs, {len(rets)} trades in {elapsed:.2f}s) ===")
    print(f"  1. Unfiltered MultiPod v2 : {base_m}")
    print(f"  2. Linear MetaLabeler OOS : {lin_m}")
    print(f"  3. Conformal LightGBM OOS : {conf_m} (Target coverage >= {1.0 - args.alpha:.2f})")

    beats_baseline = (
        conf_m["trades"] >= int(0.35 * base_m["trades"])
        and conf_m["pf"] > base_m["pf"]
        and conf_m["mean_ret_pct"] > base_m["mean_ret_pct"]
    )
    print(f"  Strictly beats unfiltered MultiPod v2 OOS (with >=35% trade retention): {beats_baseline}")

    if args.save_shadow or (args.promote and beats_baseline):
        final_sizer = ConformalLightGBMSizer.fit(X, rets, alpha=args.alpha, embargo=10)
        final_sizer.save(args.output)
        print(
            f"  Saved ConformalLightGBMSizer -> {args.output} "
            f"(cal_coverage={final_sizer.empirical_coverage:.3f}, q_lo={final_sizer.q_lower:.4f}, q_hi={final_sizer.q_upper:.4f})"
        )
    elif args.promote:
        print("  Promotion gate HELD: unfiltered MultiPod v2 remains stronger OOS.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
