# tests/conftest.py
import pytest

# Settings also read the project's .env, which on a dev machine may hold
# local values. Tests expect the defaults plus the environment, so reload
# settings without it. Set before anything else imports settings.
from src.config import Settings, settings

for _name, _value in Settings(_env_file=None).model_dump().items():
    setattr(settings, _name, _value)


@pytest.fixture
def test_db_url() -> str:
    """The test database's URL; skips the test when none is configured."""
    if not settings.database_test_url:
        pytest.skip("DATABASE_TEST_URL isn't set")
    return settings.database_test_url
