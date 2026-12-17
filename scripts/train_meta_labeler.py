"""Train & strictly out-of-sample validate the Meta-Labeling chop filter on 365-day data.

Protocol (Zero Lookahead / Zero Leakage):
- Split each pair's 365-day 1h history chronologically:
    * Train split: first 60% (~219 days) — collect primary SupertrendADX trade outcomes & causal entry features.
    * Test split:  final 40% (~146 days) — strictly out-of-sample evaluation comparing
      Baseline SupertrendADX vs MetaLabeledStrategy(SupertrendADX).
- Saves trained weights to ``config/meta_labeler_weights.json``.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from core.models import AssetClass, Instrument, bars_to_dataframe
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.meta_labeler import (
    FEATURE_NAMES,
    MetaLabeledStrategy,
    MetaLabelerModel,
    MetaLabelFilterConfig,
    extract_meta_features,
)


def _collect_train_samples(args: tuple[dict[str, Any], str]) -> tuple[list[list[float]], list[int]]:
    spec, parquet_dir = args
    inst = Instrument(
        symbol=spec["symbol"],
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=spec["tick_size"],
        qty_step=spec["qty_step"],
        min_qty=spec["min_qty"],
    )
    store = ParquetBarStore(Path(parquet_dir))
    bars = store.load_bars(inst, "1h")
    if len(bars) < 2000:
        return [], []

    split_idx = int(len(bars) * 0.60)
    train_bars = bars[:split_idx]
    strat = SupertrendADXStrategy(
        SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)
    )
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.045,
            max_position_notional_usd=25_000.0,
            max_position_equity_pct=0.90,
            max_portfolio_leverage=3.0,
            max_daily_drawdown_pct=0.10,
        )
    )
    cfg = BacktestConfig(initial_capital=1_000.0, max_lookback_window=200, bybit_perp_taker_bps=2.0, crypto_slippage_bps=1.0)
    res = BacktestEngine(strat, rm, cfg).run(inst, train_bars)

    # Map each trade's entry_time to its bar index and extract causal features strictly up to entry bar
    ts_to_idx = {b.timestamp: i for i, b in enumerate(train_bars)}
    full_df = bars_to_dataframe(train_bars)
    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    for tr in res.trades:
        idx = ts_to_idx.get(tr.entry_time)
        if idx is None or idx < 65:
            continue
        # Use bar strictly BEFORE next-open fill (idx - 1) so zero lookahead
        window = full_df.iloc[max(0, idx - 200) : idx]
        feats = extract_meta_features({"1h": window}, entry_timeframe="1h", trend_timeframe="4h")
        if feats is not None:
            X_rows.append(feats.tolist())
            y_rows.append(1 if tr.net_pnl > 0 else 0)
    return X_rows, y_rows


def _eval_oos_one(args: tuple[dict[str, Any], str, dict[str, Any], float]) -> dict[str, Any] | None:
    spec, parquet_dir, model_dict, min_prob = args
    inst = Instrument(
        symbol=spec["symbol"],
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=spec["tick_size"],
        qty_step=spec["qty_step"],
        min_qty=spec["min_qty"],
    )
    store = ParquetBarStore(Path(parquet_dir))
    bars = store.load_bars(inst, "1h")
    if len(bars) < 2000:
        return None
    split_idx = int(len(bars) * 0.60)
    test_bars = bars[split_idx - 200 :]  # 200-bar warmup prior to OOS window

    def _run(use_meta: bool) -> dict[str, Any]:
        base = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)
        )
        strat = (
            MetaLabeledStrategy(
                base,
                MetaLabelerModel.model_validate(model_dict),
                MetaLabelFilterConfig(min_probability=min_prob, high_conviction_probability=min_prob + 0.14),
            )
            if use_meta
            else base
        )
        rm = RiskManager(
            RiskConfig(
                max_risk_per_trade_pct=0.045,
                max_position_notional_usd=25_000.0,
                max_position_equity_pct=0.90,
                max_portfolio_leverage=3.0,
                max_daily_drawdown_pct=0.10,
                soft_drawdown_throttle_pct=0.08,
                throttle_scale=0.50,
            )
        )
        cfg = BacktestConfig(initial_capital=1_000.0, max_lookback_window=200, bybit_perp_taker_bps=2.0, crypto_slippage_bps=1.0)
        return BacktestEngine(strat, rm, cfg).run(inst, test_bars).summary()

    s_base = _run(False)
    s_meta = _run(True)
    return {
        "symbol": inst.symbol,
        "base_ret": s_base["total_return_pct"],
        "base_dd": s_base["max_drawdown_pct"],
        "base_pf": min(s_base["profit_factor"], 20.0),
        "base_trades": s_base["trade_count"],
        "meta_ret": s_meta["total_return_pct"],
        "meta_dd": s_meta["max_drawdown_pct"],
        "meta_pf": min(s_meta["profit_factor"], 20.0),
        "meta_trades": s_meta["trade_count"],
    }


def main() -> None:
    entries = load_watchlist(Path("config/watchlist.yaml"))
    specs = [
        {
            "symbol": e.instrument.symbol,
            "tick_size": e.instrument.tick_size,
            "qty_step": e.instrument.qty_step,
            "min_qty": e.instrument.effective_min_qty,
        }
        for e in entries
    ]
    parquet_dir = str(Path("data_store/parquet"))
    workers = max(1, min(os.cpu_count() or 4, 12))

    print(f"Step 1: Collecting in-sample training trades (first 60% of 365d) across {len(specs)} pairs...")
    X_all: list[list[float]] = []
    y_all: list[int] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for xs, ys in pool.map(_collect_train_samples, [(s, parquet_dir) for s in specs]):
            X_all.extend(xs)
            y_all.extend(ys)

    model = MetaLabelerModel.fit(np.array(X_all), np.array(y_all), l2_reg=5.0, lr=0.05, epochs=800)
    weights_path = model.save(Path("config/meta_labeler_weights.json"))
    print(f"Trained MetaLabelerModel on {model.train_samples} in-sample trades (win_rate={model.train_win_rate:.1%}). Saved -> {weights_path}")
    print("Feature Weights:", dict(zip(FEATURE_NAMES, [round(w, 3) for w in model.weights])))

    # Evaluate strictly out-of-sample on final 40% (~146 days)
    min_prob = max(0.32, round(model.train_win_rate - 0.02, 2))
    print(f"\nStep 2: Strictly Out-Of-Sample Evaluation (final 40% / ~146 days, min_prob={min_prob:.2f})...")
    model_dict = model.model_dump()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for r in pool.map(_eval_oos_one, [(s, parquet_dir, model_dict, min_prob) for s in specs]) if r]

    print("=" * 98)
    print(f"OUT-OF-SAMPLE META-LABELING VALIDATION ({len(rows)} Pairs, Final 40% of Year)")
    print("=" * 98)
    print(
        f"  Baseline SupertrendADX : AvgRet={np.mean([r['base_ret'] for r in rows]):+6.2f}% | "
        f"AvgDD={np.mean([r['base_dd'] for r in rows]):5.2f}% | "
        f"AvgPF={np.mean([r['base_pf'] for r in rows]):4.2f} | Trades={sum(r['base_trades'] for r in rows)}"
    )
    print(
        f"  Meta-Labeled Filter    : AvgRet={np.mean([r['meta_ret'] for r in rows]):+6.2f}% | "
        f"AvgDD={np.mean([r['meta_dd'] for r in rows]):5.2f}% | "
        f"AvgPF={np.mean([r['meta_pf'] for r in rows]):4.2f} | Trades={sum(r['meta_trades'] for r in rows)}"
    )


if __name__ == "__main__":
    main()
