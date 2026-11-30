# src/api/main.py
"""The web app: health, simmed games with their replays, and the viewer.

Run locally with:  uv run python -m src.api   then open /viewer
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse

from src.api.games import router as games_router
from src.db.connection import database_ok

VIEWER = Path(__file__).resolve().parent.parent / "web" / "viewer.html"

app = FastAPI(title="Football GM")
app.include_router(games_router)


@app.get("/health")
def health() -> dict[str, str]:
    """The app is up; says whether the database answers too."""
    return {"status": "ok", "database": "ok" if database_ok() else "unreachable"}


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/viewer")


@app.get("/viewer", response_class=HTMLResponse)
def viewer() -> HTMLResponse:
    """The replay viewer. It sims a game through the API when opened."""
    return HTMLResponse(VIEWER.read_text())
