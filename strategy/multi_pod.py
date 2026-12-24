"""Multi-Pod Directional Coordinator (``MultiPodStrategy``).

Runs multiple orthogonal ``BaseStrategy`` pods (e.g. Pod A Trend ``SupertrendADX+Meta``
and Pod C Contrarian ``LiquidationExhaustion``) under a single ``BaseStrategy`` interface.

Ownership invariant:
- When flat on a symbol, pods are evaluated in priority order (or highest confidence).
- The pod that opens a position owns exit management (``FLAT``/``EXIT``) for that symbol
  until the position closes, preventing a trend pod from immediately killing a contrarian
  bounce (or vice versa).

Strictly decoupled from ``brokers/``, ``execution/``, and ``ui/``.
"""

from __future__ import annotations

import pandas as pd

from core.models import Instrument, Position, Signal, SignalAction
from strategy.base import BaseStrategy
from strategy.crypto_algos import _fast_std_df, _resample_ohlcv, compute_adx_series


class ADXGatedStrategy(BaseStrategy):
    """Wraps any entry strategy with a strict HTF ADX chop filter (never blocks FLAT/EXIT)."""

    def __init__(
        self,
        inner: BaseStrategy,
        *,
        min_htf_adx: float = 28.0,
        entry_tf: str = "1h",
        trend_tf: str = "4h",
    ) -> None:
        self._inner = inner
        self._min_adx = min_htf_adx
        self._entry_tf = entry_tf
        self._trend_tf = trend_tf

    @property
    def strategy_id(self) -> str:
        return f"{self._inner.strategy_id}_adx{int(self._min_adx)}"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return self._inner.timeframes

    @property
    def lookback_bars(self) -> int:
        return self._inner.lookback_bars

    def update_microstructure(self, symbol: str, state: object, mark_price: float | None = None) -> None:
        if hasattr(self._inner, "update_microstructure"):
            self._inner.update_microstructure(symbol, state, mark_price)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        sig = self._inner.on_bars(instrument, bars_by_tf, current_position)
        if sig is None or sig.action in {SignalAction.FLAT, SignalAction.EXIT}:
            return sig
        htf = bars_by_tf.get(self._trend_tf)
        if htf is None or len(htf) < 20:
            ltf = bars_by_tf.get(self._entry_tf)
            if ltf is None or ltf.empty:
                return None
            htf = _resample_ohlcv(_fast_std_df(ltf), self._trend_tf)
        if len(htf) < 20:
            return None
        adx_val = float(compute_adx_series(_fast_std_df(htf), 14)[-1])
        return sig if adx_val >= self._min_adx else None


class MultiPodStrategy(BaseStrategy):
    """Coordinates multiple ``BaseStrategy`` pods with per-symbol pod ownership tracking."""

    def __init__(
        self,
        pods: list[BaseStrategy],
        *,
        strategy_id: str = "multi_pod",
        prefer_highest_confidence: bool = False,
    ) -> None:
        if not pods:
            raise ValueError("MultiPodStrategy requires at least one child pod.")
        self._pods = list(pods)
        self._strategy_id = strategy_id
        self._prefer_highest_confidence = prefer_highest_confidence
        self._owner_pod: dict[str, str] = {}
        self._pod_by_id: dict[str, BaseStrategy] = {p.strategy_id: p for p in self._pods}

    @property
    def strategy_id(self) -> str:
        return self._strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        seen: list[str] = []
        for p in self._pods:
            for tf in p.timeframes:
                if tf not in seen:
                    seen.append(tf)
        return tuple(seen)

    @property
    def lookback_bars(self) -> int:
        return max(p.lookback_bars for p in self._pods)

    def update_microstructure(self, symbol: str, state: object, mark_price: float | None = None) -> None:
        for p in self._pods:
            if hasattr(p, "update_microstructure"):
                p.update_microstructure(symbol, state, mark_price)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        sym = instrument.symbol
        is_open = current_position is not None and not current_position.is_flat

        if is_open:
            owner_id = self._owner_pod.get(sym)
            owner = self._pod_by_id.get(owner_id) if owner_id else self._pods[0]
            if owner is None:
                owner = self._pods[0]
            sig = owner.on_bars(instrument, bars_by_tf, current_position)
            if sig is not None and sig.action in {SignalAction.FLAT, SignalAction.EXIT}:
                self._owner_pod.pop(sym, None)
                return sig
            return None

        # Flat: clear stale ownership and evaluate all pods
        self._owner_pod.pop(sym, None)
        candidates: list[tuple[BaseStrategy, Signal]] = []
        for pod in self._pods:
            sig = pod.on_bars(instrument, bars_by_tf, current_position)
            if sig is not None and sig.action in {SignalAction.LONG, SignalAction.SHORT}:
                candidates.append((pod, sig))
                if not self._prefer_highest_confidence:
                    break

        if not candidates:
            return None

        chosen_pod, chosen_sig = (
            max(
                candidates,
                key=lambda item: float(
                    item[1].metadata.get(
                        "confidence",
                        item[1].metadata.get("meta_prob", item[1].strength),
                    )
                ),
            )
            if self._prefer_highest_confidence
            else candidates[0]
        )
        self._owner_pod[sym] = chosen_pod.strategy_id
        meta = dict(chosen_sig.metadata)
        meta["pod_id"] = chosen_pod.strategy_id
        return chosen_sig.model_copy(update={"metadata": meta})
