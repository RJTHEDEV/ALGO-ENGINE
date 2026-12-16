"""Tests for configuration loading and paper-trading safety gates."""

import pytest
from pydantic import ValidationError

from config.settings import Settings


def test_defaults_enforce_paper_trading() -> None:
    settings = Settings(_env_file=None)
    assert settings.is_live is False
    assert settings.ibkr_port == 7497
    assert settings.bybit_testnet is True


def test_live_trading_requires_explicit_confirmation() -> None:
    with pytest.raises(ValidationError, match="LIVE_TRADING_CONFIRMED=true"):
        Settings(_env_file=None, live_trading=True, live_trading_confirmed=False)


@pytest.mark.parametrize("live_port", [7496, 4001])
def test_ibkr_live_port_blocked_in_paper_mode(live_port: int) -> None:
    with pytest.raises(ValidationError, match="LIVE port"):
        Settings(_env_file=None, ibkr_port=live_port)


def test_bybit_mainnet_blocked_in_paper_mode() -> None:
    with pytest.raises(ValidationError, match="BYBIT_TESTNET=false is forbidden"):
        Settings(_env_file=None, bybit_testnet=False)


def test_live_mode_allowed_when_explicitly_confirmed() -> None:
    settings = Settings(
        _env_file=None,
        live_trading=True,
        live_trading_confirmed=True,
        ibkr_port=7496,
        bybit_testnet=False,
    )
    assert settings.is_live is True
    assert settings.ibkr_port == 7496
    assert settings.bybit_testnet is False
