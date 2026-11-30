# tests/api/test_health.py
from fastapi.testclient import TestClient

from src.api import main
from src.api.main import app


def test_health_reports_ok(monkeypatch):
    monkeypatch.setattr(main, "database_ok", lambda: True)
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_health_reports_unreachable_database(monkeypatch):
    monkeypatch.setattr(main, "database_ok", lambda: False)
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["database"] == "unreachable"
