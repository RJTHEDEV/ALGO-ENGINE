"""Typed settings loader using pydantic-settings with strict paper-trading safety guards."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

IBKR_PAPER_PORTS: frozenset[int] = frozenset({7497, 4002})
IBKR_LIVE_PORTS: frozenset[int] = frozenset({7496, 4001})


class Settings(BaseSettings):
    """Centralized, validated configuration for the trading engine.

    Non-negotiable safety invariants:
    - All credentials, account IDs, and ports are loaded from `.env` or environment variables.
    - Paper trading / testnet is strictly the default.
    - Live trading requires BOTH `LIVE_TRADING=true` AND `LIVE_TRADING_CONFIRMED=true`.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Trading mode gate ---
    live_trading: bool = Field(default=False, description="Master switch for live trading.")
    live_trading_confirmed: bool = Field(
        default=False,
        description="Explicit second confirmation required when live_trading=True.",
    )

    # --- Interactive Brokers ---
    ibkr_host: str = Field(default="127.0.0.1")
    ibkr_port: int = Field(default=7497, ge=1, le=65535)
    ibkr_client_id: int = Field(default=1, ge=0)
    ibkr_account_id: str = Field(default="")

    # --- Bybit ---
    bybit_testnet: bool = Field(default=True)
    bybit_api_key: SecretStr = Field(default=SecretStr(""))
    bybit_api_secret: SecretStr = Field(default=SecretStr(""))

    # --- Risk management (quantitatively tuned MultiPod Preset 2 + 5-slot growth defaults) ---
    risk_max_risk_per_trade_pct: float = Field(default=0.03, gt=0.0, le=0.25)
    risk_max_position_notional_usd: float = Field(default=25_000.0, gt=0.0)
    risk_max_position_equity_pct: float | None = Field(
        default=0.90,
        gt=0.0,
        le=5.0,
        description="Percentage of live equity per position slot for auto-compounding (3Y 40-pair optimal=0.90).",
    )
    risk_max_portfolio_leverage: float = Field(default=3.75, gt=0.0)
    risk_max_daily_drawdown_pct: float = Field(default=0.10, gt=0.0, le=0.50)
    risk_max_open_positions: int = Field(default=5, ge=1)
    risk_duplicate_order_window_seconds: int = Field(default=30, ge=0)
    risk_soft_drawdown_throttle_pct: float = Field(
        default=0.12,
        gt=0.0,
        le=0.50,
        description="Peak-to-trough drawdown threshold that halves position sizing until recovery (clears at half).",
    )
    risk_throttle_scale: float = Field(default=0.5, gt=0.0, le=1.0)
    risk_max_correlation: float = Field(
        default=0.75,
        gt=0.0,
        le=1.0,
        description="Rolling return correlation above which same-direction entries are scaled down.",
    )
    risk_correlation_scale: float = Field(default=0.5, gt=0.0, le=1.0)
    risk_max_same_direction_positions: int | None = Field(
        default=3,
        ge=1,
        description="Cap on concurrent positions in the same direction (LONG or SHORT) to prevent beta concentration.",
    )
    risk_max_spread_bps: float = Field(
        default=25.0,
        gt=0.0,
        description="Reject new entries when live bid-ask spread exceeds this basis-point limit.",
    )
    risk_max_adverse_funding_rate: float = Field(
        default=0.0005,
        gt=0.0,
        description="Reject new perp entries when paying more than this 8h funding rate (0.0005 = 0.05%).",
    )
    trailing_stop_enabled: bool = Field(
        default=True,
        description="Dynamically ratchet server-side stop-losses (breakeven at +1.5R, 2x ATR trail).",
    )
    partial_tp_enabled: bool = Field(
        default=True,
        description="Bank 20% climax slice via reduce-only maker order at +4.0R while keeping 80% runner.",
    )
    partial_tp_r_multiple: float = Field(default=4.0, gt=0.5, le=15.0)
    partial_tp_fraction: float = Field(default=0.20, gt=0.0, lt=1.0)
    partial_tp_stage2_enabled: bool = Field(
        default=True,
        description="Bank second 25% parabolic climax slice at +7.0R when runner clears $5 min notional.",
    )
    partial_tp_stage2_r_multiple: float = Field(default=7.0, gt=0.5, le=25.0)
    partial_tp_stage2_fraction: float = Field(default=0.25, gt=0.0, lt=1.0)
    risk_vol_target_enabled: bool = Field(
        default=True,
        description="Scale position sizes inversely to realized asset volatility (Volatility-Targeted Risk Parity).",
    )
    risk_target_annual_vol: float = Field(
        default=0.55,
        gt=0.05,
        le=3.0,
        description="Target annualized volatility per slot for inverse-volatility risk parity sizing (Preset 2 MultiPod optimal=0.55).",
    )
    risk_kelly_fraction: float = Field(
        default=0.25,
        gt=0.0,
        le=1.0,
        description="Fractional Kelly multiplier (0.25 = Quarter-Kelly) for conviction scaling.",
    )
    risk_kelly_payoff_ratio: float = Field(
        default=1.65,
        gt=0.1,
        le=10.0,
        description="Empirical average-win / average-loss payoff ratio used in Fractional Kelly sizing.",
    )
    beta_hedge_enabled: bool = Field(
        default=False,
        description="Enable automatic BTCUSDT crash-beta overlay hedge when Deribit DVOL enters TAIL_STRESS.",
    )
    beta_hedge_ratio: float = Field(
        default=0.70,
        gt=0.0,
        le=1.0,
        description="Fraction of net unhedged portfolio dollar BTC-beta neutralized during TAIL_STRESS.",
    )

    # --- Storage & execution ---
    watchlist_path: Path = Field(default=Path("config/watchlist.yaml"))
    data_parquet_dir: Path = Field(default=Path("data_store/parquet"))
    execution_sqlite_path: Path = Field(default=Path("data_store/trades.db"))
    reconciliation_interval_seconds: int = Field(default=5, ge=1)
    heartbeat_interval_seconds: int = Field(default=15, ge=1)
    log_level: str = Field(default="INFO")
    use_uvloop: bool = Field(
        default=True,
        description="Enable uvloop event loop on Linux/macOS (graceful fallback on Windows).",
    )

    # --- Microstructure, Dynamic Maker & Lead-Lag ---
    enable_l2_streams: bool = Field(
        default=True,
        description="Subscribe to L2 orderbook.50 and publicTrade streams for live microstructure tracking.",
    )
    enable_lead_lag_guard: bool = Field(
        default=True,
        description="Watch external reference venue (Binance BBO) for cross-venue lead-lag quote pulling.",
    )
    maker_timeout_seconds: float = Field(default=45.0, gt=1.0)
    maker_max_chase_bps: float = Field(default=16.0, ge=0.0)
    maker_max_toxicity_score: float = Field(default=0.75, gt=0.0, le=1.0)
    maker_max_adverse_lead_lag_bps: float = Field(default=16.0, gt=0.0)
    maker_fallback_to_ioc_on_clean_timeout: bool = Field(
        default=True,
        description="Cross remaining unfilled breakout entry size via IOC when a 45s PostOnly quote times out cleanly (no toxicity/OFI/lead-lag pull and <=25bp drift).",
    )
    enable_l2_chop_scalper: bool = Field(
        default=False,
        description="Enable live 1s Stoikov+OFI+OBI L2 maker scalper sleeve on tight-spread majors during CHOP.",
    )
    l2_scalper_chop_only: bool = Field(
        default=True,
        description="Restrict live L2 scalper sleeve new entries to MEAN_REVERTING_CHOP regime so MultiPod v2 owns trends.",
    )
    dynamic_watchlist_enabled: bool = Field(
        default=True,
        description="Scan all ~850+ Bybit USDT linear perpetuals every 15m and hot-plug surging, dumping & new high-volume pairs.",
    )
    dynamic_watchlist_max_pairs: int = Field(
        default=15,
        ge=0,
        le=60,
        description="Maximum rotating dynamic hot-mover slots alongside the Core static watchlist.",
    )
    dynamic_watchlist_interval_seconds: int = Field(
        default=900,
        ge=60,
        le=86400,
        description="Exchange-wide dynamic hot-mover scan cadence in seconds (900 = 15m).",
    )
    dynamic_watchlist_min_turnover_usd: float = Field(
        default=15_000_000.0,
        ge=0.0,
        description="Minimum 24h USD turnover required for dynamic watchlist inclusion.",
    )
    dynamic_watchlist_min_move_pct: float = Field(
        default=6.0,
        ge=0.0,
        description="Minimum |24h % move| for SURGE/DUMP dynamic discovery (<$50M mega-vol pairs).",
    )
    dynamic_watchlist_min_age_hours: float = Field(
        default=96.0,
        ge=1.0,
        description="Minimum listing age in hours (96h = 4 days) so 1h/4h indicators are warmed up before trading new listings.",
    )
    signal_batch_window_seconds: float = Field(
        default=1.2,
        ge=0.0,
        le=15.0,
        description="Micro-batch window (s) to rank simultaneous bar-close signals by MetaLabeler P(win).",
    )

    # --- Optional Webhook Alerting & Dead-Man's Switch ---
    discord_webhook_url: SecretStr = Field(default=SecretStr(""))
    telegram_webhook_url: SecretStr = Field(default=SecretStr(""))
    telegram_bot_token: SecretStr = Field(default=SecretStr(""))
    telegram_chat_id: str = Field(default="")
    heartbeat_ping_url: SecretStr = Field(
        default=SecretStr(""),
        description="Optional external dead-man's-switch URL (e.g. Healthchecks.io) pinged on healthy heartbeats.",
    )

    # --- Optional Gemini Structured-Output Catalyst & Black-Swan Veto Guard (Step 6) ---
    gemini_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Optional Gemini API key for structured-output black-swan announcement vetoing.",
    )
    catalyst_guard_enabled: bool = Field(
        default=True,
        description="Poll public exchange announcements for delistings, exploits, or halts (veto/BE-lock only).",
    )
    catalyst_guard_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Gemini Interactions API model used for structured announcement risk classification.",
    )

    @property
    def is_live(self) -> bool:
        """True only when live trading is both enabled and explicitly confirmed."""
        return self.live_trading and self.live_trading_confirmed

    @model_validator(mode="after")
    def _enforce_paper_trading_safety(self) -> "Settings":
        if self.live_trading and not self.live_trading_confirmed:
            raise ValueError(
                "LIVE_TRADING=true requires explicit confirmation via "
                "LIVE_TRADING_CONFIRMED=true."
            )

        if not self.is_live:
            if self.ibkr_port in IBKR_LIVE_PORTS:
                raise ValueError(
                    f"IBKR port {self.ibkr_port} is a LIVE port. Use paper port "
                    f"{sorted(IBKR_PAPER_PORTS)} or explicitly enable and confirm LIVE_TRADING."
                )
            if not self.bybit_testnet:
                raise ValueError(
                    "BYBIT_TESTNET=false is forbidden while LIVE_TRADING is not enabled "
                    "and confirmed."
                )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from environment / `.env`."""
    return Settings()
