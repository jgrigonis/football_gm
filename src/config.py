# src/config.py
"""App settings, read from the environment and the project's .env file."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

from src.util.locations import PROJECT_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # The app's database.
    database_url: str = "postgresql://localhost:5432/football_gm"

    # Port for the local dev server (python -m src.api). Not 8000, which is
    # often taken by other local projects.
    api_port: int = 8100

    # A database the tests may wipe. Empty means tests marked "db" are skipped.
    database_test_url: str = ""


settings = Settings()
