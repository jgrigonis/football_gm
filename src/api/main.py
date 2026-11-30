# src/api/main.py
"""The web app. For now it only reports that it is up.

Run locally with:  uv run uvicorn src.api.main:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI

from src.db.connection import database_ok

app = FastAPI(title="Football GM")


@app.get("/health")
def health() -> dict[str, str]:
    """The app is up; says whether the database answers too."""
    return {"status": "ok", "database": "ok" if database_ok() else "unreachable"}
