"""Plugin Strategy Registry & YAML hyperparameter loader.

Strictly decoupled from ``brokers/`` and ``execution/``: strategies register factories
by short CLI name so adding a new strategy never requires editing ``main.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from strategy.base import BaseStrategy
from strategy.crypto_algos import (
    SupertrendADXConfig,
    SupertrendADXStrategy,
    SupertrendEnsembleConfig,
    SupertrendEnsembleStrategy,
    TrendPullbackConfig,
    TrendPullbackStrategy,
)
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.l2_scalper import L2MakerScalperConfig, L2MakerScalperStrategy
from strategy.liquidation_exhaustion import LiquidationExhaustionConfig, LiquidationExhaustionStrategy
from strategy.microstructure_flow import MicrostructureFlowConfig, MicrostructureFlowStrategy
from strategy.mtf_trend_breakout import MTFTrendBreakoutConfig, MTFTrendBreakoutStrategy
from strategy.multi_pod import ADXGatedStrategy, MultiPodStrategy
from strategy.starter_momentum import StarterDonchianATRConfig, StarterDonchianATRStrategy
from strategy.universe_rotator import HurstGatedStrategy, HurstUniverseRotator, UniverseRotatorConfig
from strategy.volume_clock_pod import VolumeClockStrategyAdapter

StrategyFactory = Callable[[str, str, float, dict[str, Any]], BaseStrategy]

_DEFAULT_TREND_TF: dict[str, str] = {
    "1m": "15m",
    "5m": "30m",
    "15m": "1h",
    "30m": "4h",
    "1h": "4h",
    "4h": "1d",
}

_REGISTRY: dict[str, StrategyFactory] = {}


def register_strategy(name: str) -> Callable[[StrategyFactory], StrategyFactory]:
    """Decorator registering a ``BaseStrategy`` factory under a short CLI identifier."""
    key = name.strip().lower()

    def _decorator(fn: StrategyFactory) -> StrategyFactory:
        _REGISTRY[key] = fn
        return fn

    return _decorator


def list_strategies() -> tuple[str, ...]:
    """Return registered strategy names in registration order."""
    return tuple(_REGISTRY.keys())


def load_strategies_yaml(path: Path | str = Path("config/strategies.yaml")) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def build_strategy(
    name: str,
    timeframe: str = "1h",
    *,
    target_risk_pct: float = 0.045,
    yaml_path: Path | str = Path("config/strategies.yaml"),
    overrides: dict[str, Any] | None = None,
) -> BaseStrategy:
    """Instantiate a registered ``BaseStrategy`` with YAML parameters + optional runtime overrides."""
    key = name.strip().lower()
    factory = _REGISTRY.get(key)
    if factory is None:
        raise KeyError(f"Unknown strategy {name!r}. Available: {', '.join(list_strategies())}")

    doc = load_strategies_yaml(yaml_path)
    tf_map = dict(_DEFAULT_TREND_TF)
    if isinstance(doc.get("default_trend_timeframe_map"), dict):
        tf_map.update({str(k): str(v) for k, v in doc["default_trend_timeframe_map"].items()})
    trend_tf = tf_map.get(timeframe, "4h")

    params: dict[str, Any] = {}
    strat_section = doc.get("strategies")
    if isinstance(strat_section, dict) and isinstance(strat_section.get(key), dict):
        params.update(strat_section[key])
    if overrides:
        params.update(overrides)

    return factory(timeframe, trend_tf, target_risk_pct, params)


# ---------------------------------------------------------------------------
# Built-in Registered Strategies
# ---------------------------------------------------------------------------


@register_strategy("supertrend")
def _make_supertrend(tf: str, trend_tf: str, _risk: float, params: dict[str, Any]) -> BaseStrategy:
    cfg_kwargs = {"entry_timeframe": tf, "trend_timeframe": trend_tf, "st_multiplier": 2.5, "adx_threshold": 20.0}
    cfg_kwargs.update(params)
    return SupertrendADXStrategy(SupertrendADXConfig(**cfg_kwargs))


@register_strategy("chandelier")
def _make_chandelier(tf: str, trend_tf: str, _risk: float, params: dict[str, Any]) -> BaseStrategy:
    cfg_kwargs = {
        "entry_timeframe": tf,
        "trend_timeframe": trend_tf,
        "ema_period": 20,
        "atr_period": 22,
        "entry_atr_mult": 1.5,
        "chandelier_mult": 3.0,
    }
    cfg_kwargs.update(params)
    return ChandelierTrendStrategy(ChandelierTrendConfig(**cfg_kwargs))


@register_strategy("ensemble")
def _make_ensemble(tf: str, trend_tf: str, _risk: float, params: dict[str, Any]) -> BaseStrategy:
    cfg_kwargs = {
        "entry_timeframe": tf,
        "trend_timeframe": trend_tf,
        "st_multiplier": 2.5,
        "trend_adx_min": 20.0,
        "range_adx_max": 18.0,
    }
    cfg_kwargs.update(params)
    return SupertrendEnsembleStrategy(SupertrendEnsembleConfig(**cfg_kwargs))


@register_strategy("scalper")
def _make_scalper(tf: str, trend_tf: str, risk: float, params: dict[str, Any]) -> BaseStrategy:
    cfg_kwargs = {"entry_timeframe": tf, "trend_timeframe": trend_tf, "target_risk_pct": risk}
    cfg_kwargs.update(params)
    return L2MakerScalperStrategy(L2MakerScalperConfig(**cfg_kwargs))


@register_strategy("scalper_v2")
def _make_scalper_v2(_tf: str, _trend_tf: str, risk: float, params: dict[str, Any]) -> BaseStrategy:
    base_cfg = L2MakerScalperConfig.champion_v2()
    updates: dict[str, Any] = {"target_risk_pct": min(risk, 0.02)}
    updates.update(params)
    return L2MakerScalperStrategy(base_cfg.model_copy(update=updates))


@register_strategy("microflow")
def _make_microflow(tf: str, _trend_tf: str, risk: float, params: dict[str, Any]) -> BaseStrategy:
    cfg_kwargs = {"timeframe": tf, "target_risk_pct": risk}
    cfg_kwargs.update(params)
    return MicrostructureFlowStrategy(MicrostructureFlowConfig(**cfg_kwargs))


@register_strategy("pullback")
def _make_pullback(tf: str, trend_tf: str, _risk: float, params: dict[str, Any]) -> BaseStrategy:
    cfg_kwargs = {"entry_timeframe": tf, "trend_timeframe": trend_tf}
    cfg_kwargs.update(params)
    return TrendPullbackStrategy(TrendPullbackConfig(**cfg_kwargs))


@register_strategy("mtf")
def _make_mtf(tf: str, trend_tf: str, _risk: float, params: dict[str, Any]) -> BaseStrategy:
    cfg_kwargs = {
        "entry_timeframe": tf,
        "trend_timeframe": trend_tf,
        "trend_ema_fast": 10,
        "trend_ema_slow": 30,
        "breakout_lookback": 20,
        "exit_lookback": 10,
        "atr_period": 14,
        "atr_stop_multiplier": 2.0,
        "atr_tp_multiplier": 3.0,
    }
    cfg_kwargs.update(params)
    return MTFTrendBreakoutStrategy(MTFTrendBreakoutConfig(**cfg_kwargs))


@register_strategy("starter")
def _make_starter(tf: str, _trend_tf: str, risk: float, params: dict[str, Any]) -> BaseStrategy:
    cfg_kwargs = {"timeframe": tf, "target_risk_pct": risk}
    cfg_kwargs.update(params)
    return StarterDonchianATRStrategy(StarterDonchianATRConfig(**cfg_kwargs))


@register_strategy("liq_sniper")
def _make_liq_sniper(tf: str, _trend_tf: str, risk: float, params: dict[str, Any]) -> BaseStrategy:
    cfg_kwargs = {"entry_timeframe": tf, "target_risk_pct": min(risk, 0.03)}
    cfg_kwargs.update(params)
    return LiquidationExhaustionStrategy(LiquidationExhaustionConfig(**cfg_kwargs))


@register_strategy("multipod")
def _make_multipod(tf: str, trend_tf: str, _risk: float, params: dict[str, Any]) -> BaseStrategy:
    """MultiPod v2 coordinator pairing Supertrend(3.5, ADX>=28) and ADX-gated ChandelierTrend."""
    st_pod = SupertrendADXStrategy(
        SupertrendADXConfig(
            entry_timeframe=tf,
            trend_timeframe=trend_tf,
            st_multiplier=float(params.get("st_multiplier", 3.5)),
            adx_threshold=float(params.get("adx_threshold", 28.0)),
        )
    )
    ch_raw = ChandelierTrendStrategy(
        ChandelierTrendConfig(
            entry_timeframe=tf,
            trend_timeframe=trend_tf,
            ema_period=int(params.get("ema_period", 20)),
            atr_period=int(params.get("atr_period", 22)),
            entry_atr_mult=float(params.get("entry_atr_mult", 1.5)),
            chandelier_mult=float(params.get("chandelier_mult", 3.0)),
        )
    )
    ch_adx_min = float(params.get("chandelier_adx_min", 28.0))
    ch_pod: BaseStrategy = (
        ADXGatedStrategy(ch_raw, min_htf_adx=ch_adx_min, entry_tf=tf, trend_tf=trend_tf)
        if ch_adx_min > 0
        else ch_raw
    )
    max_er = float(params.get("max_exhaustion_er", 0.355))
    if max_er < 1.0:
        rotator = HurstUniverseRotator(
            UniverseRotatorConfig(entry_timeframe=tf, max_exhaustion_er=max_er)
        )
        pods: list[BaseStrategy] = [
            HurstGatedStrategy(st_pod, rotator, preserve_strategy_id=True),
            HurstGatedStrategy(ch_pod, rotator, preserve_strategy_id=True),
        ]
    else:
        pods = [st_pod, ch_pod]
    return MultiPodStrategy(
        pods,
        strategy_id="multipod_st_chand",
        prefer_highest_confidence=bool(params.get("prefer_highest_confidence", False)),
    )


@register_strategy("volclock")
def _make_volclock(tf: str, trend_tf: str, risk: float, params: dict[str, Any]) -> BaseStrategy:
    """Information-driven Adaptive Dollar-Volume Clock MultiPod challenger (25.2% 3Y MaxDD)."""
    base_mp = _make_multipod(tf, trend_tf, risk, params)
    return VolumeClockStrategyAdapter(
        base_mp,
        entry_timeframe=tf,
        trend_timeframe=trend_tf,
        bucket_mult=float(params.get("bucket_mult", 1.25)),
        max_merge_bars=int(params.get("max_merge_bars", 4)),
    )
