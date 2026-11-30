# src/db/connection.py
"""Opening Postgres connections."""

from __future__ import annotations

import psycopg
from psycopg.rows import dict_row

from src.config import settings


def connect(url: str | None = None) -> psycopg.Connection:
    """A new connection to the given database, or the app's database."""
    return psycopg.connect(url or settings.database_url, row_factory=dict_row)


def database_ok(url: str | None = None) -> bool:
    """True when the database answers a trivial query."""
    try:
        with connect(url) as conn:
            return conn.execute("SELECT 1 AS ok").fetchone()["ok"] == 1
    except psycopg.OperationalError:
        return False
