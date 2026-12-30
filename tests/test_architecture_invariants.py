"""Automated AST Architecture & Non-Negotiable Safety Invariant Tests.

Fails CI immediately if any future modification:
1. Imports ``brokers`` or ``execution`` inside ``strategy/`` (Strict Strategy/Broker Decoupling).
2. Calls broker order-mutating methods inside ``ui/`` or ``scripts/dashboard.py`` (Read-Only UI).
3. Weakens paper-first defaults in ``config/settings.py`` (``LIVE_TRADING=False``, ``BYBIT_TESTNET=True``, paper IBKR port).
4. Breaks the Strategy Registry or ``config/strategies.yaml`` instantiation contract.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from config.settings import IBKR_PAPER_PORTS, Settings
from core.telemetry_models import L2SymbolTelemetry, RiskThrottleState
from strategy.base import BaseStrategy
from strategy.registry import build_strategy, list_strategies

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_STRATEGY_IMPORTS = frozenset({"brokers", "execution", "ui"})
_FORBIDDEN_UI_MUTATION_CALLS = frozenset(
    {
        "place_order",
        "amend_order",
        "cancel_order",
        "cancel_all_orders",
        "modify_position_sl",
        "enforce_kill_switch",
    }
)
_SECRET_LITERAL_PATTERNS = (
    re.compile(r"\b\d{8,11}:[A-Za-z0-9_-]{30,}\b"),  # Telegram bot token pattern
)


def _iter_imported_top_packages(tree: ast.AST) -> set[str]:
    pkgs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                pkgs.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            pkgs.add(node.module.split(".")[0])
    return pkgs


def test_strategy_package_never_imports_brokers_or_execution() -> None:
    strat_dir = PROJECT_ROOT / "strategy"
    violations: list[str] = []
    for py_file in sorted(strat_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        bad = _iter_imported_top_packages(tree) & _FORBIDDEN_STRATEGY_IMPORTS
        if bad:
            violations.append(f"{py_file.relative_to(PROJECT_ROOT)} imports forbidden package(s): {sorted(bad)}")
    assert violations == [], "\n".join(violations)


def test_dashboard_and_ui_are_strictly_read_only() -> None:
    ui_files = list((PROJECT_ROOT / "ui").rglob("*.py")) + [
        PROJECT_ROOT / "scripts" / "dashboard.py",
        PROJECT_ROOT / "scripts" / "web_dashboard.py",
    ]
    violations: list[str] = []
    for py_file in ui_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in _FORBIDDEN_UI_MUTATION_CALLS:
                    violations.append(
                        f"{py_file.relative_to(PROJECT_ROOT)}:{node.lineno} calls forbidden mutation .{node.func.attr}()"
                    )
    assert violations == [], "\n".join(violations)


def test_paper_first_safety_defaults_and_zero_hardcoded_secrets() -> None:
    default_cfg = Settings(_env_file=None)
    assert default_cfg.live_trading is False
    assert default_cfg.live_trading_confirmed is False
    assert default_cfg.is_live is False
    assert default_cfg.bybit_testnet is True
    assert default_cfg.ibkr_port in IBKR_PAPER_PORTS
    assert default_cfg.bybit_api_key.get_secret_value() == ""
    assert default_cfg.bybit_api_secret.get_secret_value() == ""
    assert default_cfg.telegram_bot_token.get_secret_value() == ""

    scan_dirs = ("core", "config", "data", "brokers", "strategy", "risk", "execution", "backtest", "ui")
    leaks: list[str] = []
    for d in scan_dirs:
        for py_file in (PROJECT_ROOT / d).rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for pat in _SECRET_LITERAL_PATTERNS:
                if pat.search(content):
                    leaks.append(f"Potential hardcoded credential in {py_file.relative_to(PROJECT_ROOT)}")
    assert leaks == [], "\n".join(leaks)


def test_strategy_registry_and_typed_telemetry_models() -> None:
    names = list_strategies()
    assert {"supertrend", "chandelier", "ensemble", "scalper", "microflow", "mtf", "pullback", "starter"}.issubset(
        set(names)
    )
    for name in names:
        strat = build_strategy(name, "1h", target_risk_pct=0.045)
        assert isinstance(strat, BaseStrategy)
        assert len(strat.timeframes) >= 1

    rt = RiskThrottleState(mode="THROTTLED", scale=0.5, peak_drawdown=0.0825)
    parsed = RiskThrottleState.from_wire(rt.to_wire_string())
    assert parsed.mode == "THROTTLED" and parsed.scale == 0.5 and abs(parsed.peak_drawdown - 0.0825) < 1e-6

    sym_t = L2SymbolTelemetry(sprd=1.8, obi=0.22, htf_trend="BULL", htf_adx=33.0, flip_pct=0.84, scan_state="READY_LONG")
    compact = sym_t.to_compact_dict()
    assert compact["scan_state"] == "READY_LONG" and "cvd" not in compact
