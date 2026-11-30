# tests/db/test_connection.py
import pytest

from src.db.connection import connect, database_ok


@pytest.mark.db
def test_test_database_answers(test_db_url):
    assert database_ok(test_db_url)
    with connect(test_db_url) as conn:
        assert conn.execute("SELECT 2 + 2 AS four").fetchone()["four"] == 4


def test_unreachable_database_is_reported():
    assert not database_ok("postgresql://nobody@127.0.0.1:1/none?connect_timeout=1")
