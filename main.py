"""CLI entrypoint for backtesting, paper trading, and live trading.

Usage:
    python main.py --mode backtest
    python main.py --mode paper
    python main.py --mode live
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from backtest.engine import BacktestConfig, BacktestEngine
from brokers.base import BaseBroker
from brokers.bybit_adapter import BybitAdapter
from brokers.ibkr_adapter import IBKRAdapter
from config.logging_setup import setup_logging
from config.settings import Settings
from data.store import ParquetBarStore
from execution.maker_executor import MakerExecutionConfig, MakerOrderExecutor
from execution.runner import LiveRunner, WatchlistEntry, WebhookAlerter, load_watchlist
from execution.state_db import StateDB
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
from strategy.beta_neutral_stat_arb import BetaNeutralStatArbConfig, BetaNeutralStatArbStrategy
from strategy.conformal_sizer import ConformalLabeledStrategy, ConformalLightGBMSizer, ConformalSizerConfig
from strategy.dispersion_carry import DispersionCarryConfig, DispersionFundingCarryPod
from strategy.meta_labeler import MetaLabeledStrategy, MetaLabelerModel, MetaLabelFilterConfig
from strategy.registry import build_strategy, list_strategies

logger = logging.getLogger("algo_engine")


def _build_strategy(name: str, timeframe: str, settings: Settings) -> BaseStrategy:
    return build_strategy(
        name,
        timeframe,
        target_risk_pct=settings.risk_max_risk_per_trade_pct,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="algo-engine",
        description="Modular algorithmic trading engine for IBKR (equities/futures) and Bybit (crypto).",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["backtest", "paper", "live"],
        help="Execution mode: backtest (offline Parquet), paper (IBKR paper / Bybit testnet), or live.",
    )
    parser.add_argument(
        "--strategy",
        choices=list(list_strategies()),
        default="multipod",
        help=f"Registered strategy ({', '.join(list_strategies())}).",
    )
    parser.add_argument(
        "--maker",
        action="store_true",
        default=True,
        help="Use Dynamic BBO-pegged PostOnly maker orders (enabled by default; captures 2 bps maker fees).",
    )
    parser.add_argument(
        "--taker",
        action="store_true",
        help="Disable maker pegging and submit direct market/taker orders instead.",
    )
    parser.add_argument(
        "--meta-filter",
        action="store_true",
        default=False,
        help="Wrap active strategy with the optional Meta-Labeling chop filter (default OFF for 3-year-validated MultiPod v2).",
    )
    parser.add_argument(
        "--no-meta-filter",
        action="store_true",
        help="Disable the Meta-Labeling chop filter.",
    )
    parser.add_argument(
        "--conformal-filter",
        action="store_true",
        default=False,
        help="Wrap active strategy with ConformalLightGBMSizer uncertainty sizing (loads config/conformal_sizer.json).",
    )
    parser.add_argument(
        "--statarb-pod",
        action="store_true",
        default=False,
        help="Enable Pod B (Beta-Neutral Cross-Sectional Stat-Arb) alongside the primary trend sleeve.",
    )
    parser.add_argument(
        "--dispersion-pod",
        action="store_true",
        default=False,
        help="Enable 1L/1S Market-Neutral 7d RS Dispersion Pod (+98.8% 3Y, -0.07 beta corr) during CHOP.",
    )
    parser.add_argument(
        "--l2-scalper-sleeve",
        action="store_true",
        default=False,
        help="Enable live 1s Stoikov+OFI+OBI L2 Maker Scalper sleeve (+4.32% 12d OOS-validated, PF 1.97) on liquid majors.",
    )
    parser.add_argument(
        "--watchlist",
        type=Path,
        default=None,
        help="Path to watchlist YAML file (defaults to WATCHLIST_PATH / config/watchlist.yaml).",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Optional symbol filter (used in backtest mode).",
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        default=None,
        help="Optional CSV path to export trade log in backtest mode.",
    )
    return parser


def confirm_live_mode(
    settings: Settings,
    *,
    input_fn: Callable[[str], str] = input,
) -> bool:
    """Enforce BOTH `.env` live flags AND interactive `CONFIRM LIVE` acknowledgement."""
    if not settings.live_trading or not settings.is_live:
        logger.error(
            "LIVE mode blocked: set LIVE_TRADING=true and LIVE_TRADING_CONFIRMED=true in .env first."
        )
        return False

    print("\n" + "!" * 72)
    print("WARNING: YOU ARE ABOUT TO START LIVE TRADING WITH REAL CAPITAL.")
    print(f"  IBKR:  {settings.ibkr_host}:{settings.ibkr_port} (account={settings.ibkr_account_id or 'DEFAULT'})")
    print(f"  Bybit: testnet={settings.bybit_testnet}")
    print("!" * 72)
    response = input_fn("Type 'CONFIRM LIVE' to proceed: ").strip()
    if response != "CONFIRM LIVE":
        logger.error("Interactive confirmation failed (received %r). Aborting live startup.", response)
        return False
    return True


def _build_brokers_for_watchlist(
    settings: Settings,
    entries: list[WatchlistEntry],
) -> dict[str, BaseBroker]:
    active_names = {entry.broker.lower() for entry in entries}
    brokers: dict[str, BaseBroker] = {}
    if "ibkr" in active_names:
        brokers["ibkr"] = IBKRAdapter(settings=settings)
    if "bybit" in active_names:
        brokers["bybit"] = BybitAdapter(settings=settings)
    return brokers


def run_backtest_mode(
    settings: Settings,
    entries: list[WatchlistEntry],
    *,
    strategy_name: str = "mtf",
    symbol_filter: str | None = None,
    export_csv: Path | None = None,
) -> int:
    store = ParquetBarStore(settings.data_parquet_dir)
    selected = [
        e for e in entries if symbol_filter is None or e.instrument.symbol.upper() == symbol_filter.upper()
    ]
    if not selected:
        logger.error("No watchlist instruments matched symbol=%r.", symbol_filter)
        return 1

    ran_any = False
    for entry in selected:
        bars = store.load_bars(entry.instrument, entry.timeframe)
        if not bars:
            logger.warning(
                "No Parquet bars found for %s (%s) at %s; skipping.",
                entry.instrument.symbol,
                entry.timeframe,
                store.path_for(entry.instrument, entry.timeframe),
            )
            continue

        ran_any = True
        strategy = _build_strategy(strategy_name, entry.timeframe, settings)
        risk_manager = RiskManager(RiskConfig.from_settings(settings))
        engine = BacktestEngine(strategy, risk_manager, BacktestConfig())
        result = engine.run(entry.instrument, bars)

        print(f"\n=== Backtest Summary: {entry.instrument.symbol} ({entry.timeframe}, {strategy.strategy_id}) ===")
        for key, val in result.summary().items():
            print(f"  {key}: {val}")

        if export_csv is not None:
            out_path = (
                export_csv
                if len(selected) == 1
                else export_csv.with_name(f"{export_csv.stem}_{entry.instrument.symbol}{export_csv.suffix}")
            )
            result.export_trade_log_csv(out_path)
            print(f"  trade_log_csv: {out_path}")

    if not ran_any:
        logger.warning("No cached Parquet bars were available to backtest.")
    return 0


async def run_live_or_paper_mode(
    settings: Settings,
    entries: list[WatchlistEntry],
    *,
    strategy_name: str = "mtf",
    use_maker: bool = False,
    use_meta_filter: bool = False,
    use_conformal_filter: bool = False,
    enable_statarb_pod: bool = False,
    enable_dispersion_pod: bool = False,
    enable_l2_scalper_sleeve: bool = False,
) -> int:
    brokers = _build_brokers_for_watchlist(settings, entries)
    if not brokers:
        logger.error("Watchlist contains no supported brokers.")
        return 1

    timeframe = entries[0].timeframe if entries else "1h"
    strategy = _build_strategy(strategy_name, timeframe, settings)
    if use_conformal_filter:
        conf_path = Path("config/conformal_sizer.json")
        if conf_path.exists():
            sizer = ConformalLightGBMSizer.load(conf_path)
            strategy = ConformalLabeledStrategy(
                strategy,
                sizer,
                ConformalSizerConfig(
                    base_risk_pct=settings.risk_max_risk_per_trade_pct,
                    entry_timeframe=timeframe,
                ),
            )
            logger.info("Conformal LightGBM Meta-Sizer enabled (loaded %s).", conf_path)
        else:
            logger.warning("--conformal-filter requested but %s not found; running unfiltered.", conf_path)
    elif use_meta_filter:
        weights_path = Path("config/meta_labeler_weights.json")
        if weights_path.exists():
            model = MetaLabelerModel.load(weights_path)
            strategy = MetaLabeledStrategy(
                strategy,
                model,
                MetaLabelFilterConfig(
                    base_risk_pct=settings.risk_max_risk_per_trade_pct,
                    entry_timeframe=timeframe,
                ),
            )
            logger.info("Meta-Labeling chop filter enabled (loaded %s).", weights_path)
        else:
            logger.warning("--meta-filter requested but %s not found; running unfiltered.", weights_path)
    risk_manager = RiskManager(RiskConfig.from_settings(settings))
    state_db = StateDB(settings.execution_sqlite_path)
    alerter = WebhookAlerter(settings)
    maker_executor = (
        MakerOrderExecutor(
            MakerExecutionConfig(
                enabled=True,
                timeout_seconds=settings.maker_timeout_seconds,
                max_chase_bps=settings.maker_max_chase_bps,
                max_toxicity_score=settings.maker_max_toxicity_score,
                max_adverse_lead_lag_bps=settings.maker_max_adverse_lead_lag_bps,
                fallback_to_market_on_exit=True,
                fallback_to_market_on_entry=settings.maker_fallback_to_ioc_on_clean_timeout,
            ),
            risk_manager=risk_manager,
        )
        if use_maker
        else None
    )

    # Auto-enable L2 orderbook + trade tape + lead-lag guard when running --maker or --strategy microflow
    if use_maker or strategy_name in {"microflow", "scalper", "scalper_v2"} or enable_l2_scalper_sleeve:
        upd_cfg: dict[str, Any] = {"enable_l2_streams": True, "enable_lead_lag_guard": True}
        if enable_l2_scalper_sleeve:
            upd_cfg["enable_l2_chop_scalper"] = True
        settings = settings.model_copy(update=upd_cfg)

    stat_arb_pod: Any = None
    if enable_dispersion_pod:
        stat_arb_pod = DispersionFundingCarryPod(
            DispersionCarryConfig(
                timeframe=timeframe,
                target_risk_pct=min(0.02, settings.risk_max_risk_per_trade_pct),
            )
        )
        logger.info("1L/1S Market-Neutral 7d RS Dispersion Pod ENABLED alongside primary strategy.")
    elif enable_statarb_pod:
        stat_arb_pod = BetaNeutralStatArbStrategy(
            BetaNeutralStatArbConfig(
                timeframe=timeframe,
                target_risk_pct=min(0.025, settings.risk_max_risk_per_trade_pct),
            )
        )
        logger.info("Pod B (Beta-Neutral Cross-Sectional Stat-Arb) ENABLED alongside primary strategy.")

    runner = LiveRunner(
        settings=settings,
        brokers=brokers,
        watchlist=entries,
        strategy=strategy,
        risk_manager=risk_manager,
        state_db=state_db,
        alerter=alerter,
        maker_executor=maker_executor,
        stat_arb_pod=stat_arb_pod,
    )
    if maker_executor is not None and "bybit" in runner._streams:
        maker_executor._stream_manager = runner._streams["bybit"]
    await runner.run_forever()
    return 0


def _configure_event_loop(use_uvloop: bool = True) -> None:
    """Install uvloop on Linux/macOS for low-latency async I/O (graceful fallback on Windows)."""
    if not use_uvloop or sys.platform == "win32":
        return
    try:
        import uvloop

        uvloop.install()
        logger.info("uvloop event loop enabled.")
    except ImportError:
        logger.debug("uvloop not installed; using default asyncio event loop.")


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    settings: Settings | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = settings or Settings()
    setup_logging(level=cfg.log_level)
    _configure_event_loop(use_uvloop=cfg.use_uvloop)

    watchlist_path = args.watchlist or cfg.watchlist_path
    entries = load_watchlist(watchlist_path)

    if args.mode == "backtest":
        return run_backtest_mode(
            cfg,
            entries,
            strategy_name=args.strategy,
            symbol_filter=args.symbol,
            export_csv=args.export_csv,
        )

    if args.mode == "paper":
        if cfg.is_live:
            logger.error(
                "Refusing to start --mode paper while LIVE_TRADING=true is enabled in .env."
            )
            return 1
        use_maker = bool(args.maker and not args.taker)
        use_meta = bool(args.meta_filter and not args.no_meta_filter)
        return asyncio.run(
            run_live_or_paper_mode(
                cfg,
                entries,
                strategy_name=args.strategy,
                use_maker=use_maker,
                use_meta_filter=use_meta,
                use_conformal_filter=bool(args.conformal_filter),
                enable_statarb_pod=bool(args.statarb_pod),
                enable_dispersion_pod=bool(args.dispersion_pod),
                enable_l2_scalper_sleeve=bool(args.l2_scalper_sleeve),
            )
        )

    if args.mode == "live":
        if not confirm_live_mode(cfg, input_fn=input_fn):
            return 1
        use_maker = bool(args.maker and not args.taker)
        use_meta = bool(args.meta_filter and not args.no_meta_filter)
        return asyncio.run(
            run_live_or_paper_mode(
                cfg,
                entries,
                strategy_name=args.strategy,
                use_maker=use_maker,
                use_meta_filter=use_meta,
                use_conformal_filter=bool(args.conformal_filter),
                enable_statarb_pod=bool(args.statarb_pod),
                enable_dispersion_pod=bool(args.dispersion_pod),
                enable_l2_scalper_sleeve=bool(args.l2_scalper_sleeve),
            )
        )

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
