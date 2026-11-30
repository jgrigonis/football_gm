import json

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.web.export import MARKER, export_page


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(scope="module")
def game(client) -> dict:
    created = client.post("/api/games", params={"seed": 3})
    assert created.status_code == 200
    game_id = created.json()["id"]
    response = client.get(f"/api/games/{game_id}")
    assert response.status_code == 200
    return response.json()


def test_game_lists_every_play_with_the_score_before_and_after(game):
    plays = game["plays"]
    assert [p["index"] for p in plays] == list(range(len(plays)))
    assert plays[0]["play_type"] == "kickoff"
    assert plays[0]["score_before"] == [0, 0]
    for before, after in zip(plays, plays[1:]):
        assert after["score_before"] == before["score_after"]
    assert plays[-1]["score_after"] == game["final"]
    assert len(game["teams"]) == 2


def test_every_snap_has_a_replay_and_kickoffs_do_not(client, game):
    engine = {
        "pass",
        "run",
        "kneel",
        "spike",
        "two_point",
        "punt",
        "field_goal",
        "pat_kick",
    }
    passes = [p for p in game["plays"] if p["play_type"] == "pass"]
    runs = [p for p in game["plays"] if p["play_type"] == "run"]
    assert passes and runs
    assert all(p["has_replay"] for p in passes + runs)
    assert not any(
        p["has_replay"] for p in game["plays"] if p["play_type"] not in engine
    )

    play = passes[0]
    replay = client.get(f"/api/games/{game['id']}/plays/{play['index']}/replay").json()
    assert replay["ball_on"] == play["ball_on"]
    assert len(replay["players"]) == 22
    assert all(len(f["p"]) == 44 for f in replay["frames"])
    assert replay["frames"][-1]["t"] == pytest.approx(play["play_time"], abs=0.06)


def test_missing_games_and_replays_are_404s(client, game):
    assert client.get("/api/games/999999").status_code == 404
    kick = next(p for p in game["plays"] if not p["has_replay"])
    url = f"/api/games/{game['id']}/plays/{kick['index']}/replay"
    assert client.get(url).status_code == 404
    url = f"/api/games/{game['id']}/plays/{len(game['plays'])}/replay"
    assert client.get(url).status_code == 404


def test_viewer_page_is_served(client):
    response = client.get("/viewer")
    assert response.status_code == 200
    assert "three.min.js" in response.text
    assert client.get("/", follow_redirects=False).headers["location"] == "/viewer"


def test_export_bakes_the_whole_game_into_the_page():
    page = export_page(seed=3)
    assert MARKER not in page
    start = page.index("window.FOOTBALL_DATA=") + len("window.FOOTBALL_DATA=")
    end = page.index(";</script>", start)
    data = json.loads(page[start:end])
    with_replays = [p["index"] for p in data["plays"] if p["has_replay"]]
    assert sorted(int(k) for k in data["replays"]) == with_replays


def test_split_export_writes_the_game_beside_the_page(tmp_path):
    from src.web.export import export_split

    data_file = export_split(seed=3, out=tmp_path / "index.html")
    page = (tmp_path / "index.html").read_text()
    assert 'window.FOOTBALL_DATA_URL="game.json"' in page
    assert json.loads(data_file.read_text())["replays"]
