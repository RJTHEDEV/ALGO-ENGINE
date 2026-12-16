"""Application configuration loaded exclusively from environment / .env."""

from config.settings import Settings, get_settings

__all__ = ["Settings", "get_settings"]
