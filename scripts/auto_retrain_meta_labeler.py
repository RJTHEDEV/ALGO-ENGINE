"""Purged K-Fold Walk-Forward Auto-Retrainer for MetaLabelerModel (Stage 3 — Shadow -> Promote).

Usage:
    python scripts/auto_retrain_meta_labeler.py            # Dry-run shadow comparison vs incumbent
    python scripts/auto_retrain_meta_labeler.py --promote  # Promote challenger ONLY if strictly better OOS

Implements Marcos Lopez de Prado's Purged K-Fold Cross-Validation with Embargo:
- Drops ``embargo_samples`` around every validation fold boundary so overlapping trade horizons
  never leak between training and validation sets.
- Compares Challenger vs Incumbent (``config/meta_labeler_weights.json``) on strict Out-of-Sample
  Profit Factor, Mean Trade Return, and Brier Calibration Score.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from core.models import Side, SignalAction
from data.store import ParquetBarStore
from execution.runner import WatchlistEntry, load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.meta_labeler import MetaLabelerModel, extract_meta_features, extract_meta_features_v2
from strategy.multi_pod import ADXGatedStrategy, MultiPodStrategy


def purged_kfold_splits(
    n_samples: int,
    *,
    n_splits: int = 5,
    embargo: int = 5,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Generate ``(train_idx, val_idx)`` pairs with strict purge + embargo around fold edges."""
    if n_samples < n_splits * 2:
        raise ValueError(f"Not enough samples ({n_samples}) for {n_splits} purged folds.")
    indices = np.arange(n_samples)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1

    start = 0
    for fsize in fold_sizes:
        end = start + int(fsize)
        val_idx = indices[start:end]
        purge_lo = max(0, start - embargo)
        purge_hi = min(n_samples, end + embargo)
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[purge_lo:purge_hi] = False
        yield indices[train_mask], val_idx
        start = end


def evaluate_oos_model(
    X: np.ndarray,
    y: np.ndarray,
    trade_rets: np.ndarray,
    *,
    model: MetaLabelerModel | None = None,
    min_prob: float = 0.34,
    n_splits: int = 5,
    embargo: int = 5,
) -> dict[str, float]:
    """Score either a fixed incumbent ``model`` or freshly fit purged-CV challengers on ``(X, y, trade_rets)``."""
    probs = np.zeros(len(y), dtype=float)
    if model is not None:
        for i in range(len(X)):
            probs[i] = model.predict_proba(X[i])
    else:
        for tr_idx, va_idx in purged_kfold_splits(len(X), n_splits=n_splits, embargo=embargo):
            fold_model = MetaLabelerModel.fit(X[tr_idx], y[tr_idx], l2_reg=5.0)
            for idx in va_idx:
                probs[idx] = fold_model.predict_proba(X[idx])

    taken = probs >= min_prob
    taken_rets = trade_rets[taken]
    wins = taken_rets[taken_rets > 0]
    losses = np.abs(taken_rets[taken_rets <= 0])
    pf = float(np.sum(wins) / np.sum(losses)) if len(losses) > 0 and np.sum(losses) > 0 else 0.0
    brier = float(np.mean((probs - y) ** 2))
    mean_ret = float(np.mean(taken_rets)) if len(taken_rets) > 0 else 0.0
    win_rate = float(np.mean(taken_rets > 0) * 100.0) if len(taken_rets) > 0 else 0.0
    return {
        "oos_pf": round(pf, 3),
        "oos_mean_ret_pct": round(mean_ret * 100.0, 3),
        "oos_win_rate_pct": round(win_rate, 1),
        "oos_brier": round(brier, 4),
        "trades_taken": int(np.sum(taken)),
    }


def _collect_entry_trades(args_tuple: tuple[WatchlistEntry, Path, bool, str]) -> list[tuple[datetime, np.ndarray, float, float]]:
    e, parquet_dir, use_v2, strat_mode = args_tuple
    store = ParquetBarStore(parquet_dir)
    df = store.load_dataframe(e.instrument, e.timeframe)
    if df.empty or len(df) < 200:
        return []
    deriv_path = parquet_dir / "derivatives" / "crypto_perp" / f"{e.instrument.symbol}_1h.parquet"
    deriv_df = pd.read_parquet(deriv_path).sort_values("timestamp") if (use_v2 and deriv_path.exists()) else None

    bars = store.load_bars(e.instrument, e.timeframe)
    if strat_mode == "multipod_v2":
        st_pod = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe=e.timeframe, trend_timeframe="4h", st_multiplier=3.5, adx_threshold=28.0)
        )
        ch_pod = ADXGatedStrategy(
            ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe=e.timeframe, trend_timeframe="4h")),
            min_htf_adx=28.0,
            entry_tf=e.timeframe,
            trend_tf="4h",
        )
        strat: Any = MultiPodStrategy([st_pod, ch_pod], strategy_id="multipod_v2")
    elif strat_mode == "multipod":
        st_pod = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe=e.timeframe, trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)
        )
        ch_pod_raw = ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe=e.timeframe, trend_timeframe="4h"))
        strat = MultiPodStrategy([st_pod, ch_pod_raw], strategy_id="multipod_st_chand")
    else:
        strat = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe=e.timeframe, trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)
        )
    rm = RiskManager(RiskConfig(max_daily_drawdown_pct=0.50, max_position_equity_pct=0.90))
    cfg = BacktestConfig(
        initial_capital=1_000.0,
        max_lookback_window=200,
        bybit_perp_taker_bps=2.0,
        crypto_slippage_bps=1.0,
    )
    res = BacktestEngine(strat, rm, cfg).run(e.instrument, bars)

    ts_to_pos = {t.to_pydatetime(): i for i, t in enumerate(df["timestamp"])}
    out: list[tuple[datetime, np.ndarray, float, float]] = []
    for tr in res.trades:
        idx = ts_to_pos.get(tr.entry_time)
        if idx is None or idx < 70:
            continue
        # Strictly causal slice ending at signal bar (idx - 1), before next-bar open fill at idx
        win_df = df.iloc[max(0, idx - 200) : idx]
        signal_ts = win_df["timestamp"].iloc[-1]
        if use_v2:
            action = SignalAction.LONG if tr.side == Side.BUY else SignalAction.SHORT
            d_slice = (
                deriv_df[deriv_df["timestamp"] <= signal_ts].tail(180)
                if deriv_df is not None
                else None
            )
            feats = extract_meta_features_v2(
                {e.timeframe: win_df},
                action=action,
                derivatives_df=d_slice,
                entry_timeframe=e.timeframe,
                trend_timeframe="4h",
            )
        else:
            feats = extract_meta_features({e.timeframe: win_df}, entry_timeframe=e.timeframe, trend_timeframe="4h")
        if feats is None:
            continue
        notional = max(abs(tr.quantity) * tr.entry_price, 1e-8)
        ret_frac = tr.net_pnl / notional
        out.append((tr.entry_time, feats, 1.0 if tr.net_pnl > 0 else 0.0, ret_frac))
    return out


def collect_labeled_trades(
    watchlist_path: Path,
    parquet_dir: Path,
    *,
    use_v2_derivatives: bool = True,
    strategy_mode: str = "multipod",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Harvest primary strategy trades + causal 8- or 12-feature vectors sorted chronologically."""
    entries = load_watchlist(watchlist_path)
    records: list[tuple[datetime, np.ndarray, float, float]] = []
    jobs = [(e, parquet_dir, use_v2_derivatives, strategy_mode) for e in entries]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for chunk in pool.map(_collect_entry_trades, jobs):
            records.extend(chunk)

    records.sort(key=lambda r: r[0])
    dim = 12 if use_v2_derivatives else 8
    if not records:
        return np.empty((0, dim)), np.empty(0), np.empty(0)
    X = np.vstack([r[1] for r in records])
    y = np.array([r[2] for r in records], dtype=float)
    rets = np.array([r[3] for r in records], dtype=float)
    return X, y, rets


def main() -> int:
    parser = argparse.ArgumentParser(description="Purged Walk-Forward Auto-Retrainer for MetaLabelerModel.")
    parser.add_argument("--watchlist", type=Path, default=Path("config/watchlist.yaml"))
    parser.add_argument("--parquet-dir", type=Path, default=Path("data_store/parquet"))
    parser.add_argument("--weights", type=Path, default=Path("config/meta_labeler_weights.json"))
    parser.add_argument("--strategy", choices=["multipod_v2", "multipod", "supertrend"], default="multipod_v2")
    parser.add_argument("--min-prob", type=float, default=0.38)
    parser.add_argument("--promote", action="store_true", help="Promote challenger weights if strictly better OOS.")
    args = parser.parse_args()

    X12, y, rets = collect_labeled_trades(
        args.watchlist,
        args.parquet_dir,
        use_v2_derivatives=True,
        strategy_mode=args.strategy,
    )
    if len(y) < 50:
        print(f"Insufficient labeled trades ({len(y)}) for purged walk-forward retraining.")
        return 1
    X8 = X12[:, :8]

    incumbent = MetaLabelerModel.load(args.weights) if args.weights.exists() else None
    incumbent_metrics = (
        evaluate_oos_model(X12, y, rets, model=incumbent, min_prob=args.min_prob, n_splits=5, embargo=5)
        if incumbent is not None
        else {"oos_pf": 0.0, "oos_mean_ret_pct": -99.0, "oos_win_rate_pct": 0.0, "oos_brier": 1.0, "trades_taken": 0}
    )
    challenger_8_metrics = evaluate_oos_model(X8, y, rets, model=None, min_prob=args.min_prob, n_splits=5, embargo=5)
    challenger_12_metrics = evaluate_oos_model(X12, y, rets, model=None, min_prob=args.min_prob, n_splits=5, embargo=5)

    print(f"Dataset: {len(y)} chronological {args.strategy} trades across {args.watchlist} (5-fold Purged CV, embargo=5, min_prob={args.min_prob:.2f})")
    print(f"Incumbent (current weights) OOS : {incumbent_metrics}")
    print(f"Challenger v1 (8 OHLCV)     OOS : {challenger_8_metrics}")
    print(f"Challenger v2 (12 OHLCV+OI) OOS : {challenger_12_metrics}")

    # Pick stronger challenger between v2 (12-feat) and v1 (8-feat)
    if challenger_12_metrics["oos_pf"] >= challenger_8_metrics["oos_pf"]:
        best_X, best_name, best_m = X12, "v2 (12-feature OHLCV+Derivatives)", challenger_12_metrics
    else:
        best_X, best_name, best_m = X8, "v1 (8-feature OHLCV)", challenger_8_metrics

    better = (
        best_m["oos_pf"] >= incumbent_metrics["oos_pf"] + 0.02
        and best_m["oos_mean_ret_pct"] >= incumbent_metrics["oos_mean_ret_pct"]
        and best_m["oos_brier"] <= incumbent_metrics["oos_brier"] + 0.01
    )
    print(f"Best Challenger: {best_name}")
    print(f"Promotion Gate : {'PASS (Challenger strictly outperforms Incumbent OOS)' if better else 'HOLD (Keep Incumbent)'}")

    if args.promote and better:
        final_model = MetaLabelerModel.fit(best_X, y, l2_reg=5.0)
        if args.weights.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            backup = args.weights.with_name(f"{args.weights.stem}.bak_{stamp}.json")
            shutil.copy2(args.weights, backup)
            print(f"Backed up incumbent weights to {backup}")
        final_model.save(args.weights)
        print(f"PROMOTED {best_name} weights to {args.weights}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
