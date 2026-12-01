import pytest
from fastapi.testclient import TestClient

from src.api.coach import Session
from src.api.main import app
from src.game.human import Mode


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def poll(client, game_id, after=-1):
    r = client.get(f"/api/coach/{game_id}", params={"after": after, "wait": 20})
    assert r.status_code == 200
    return r.json()


def test_a_full_game_through_the_api(client):
    r = client.post("/api/coach", json={"team": 1, "mode": "key_moments", "seed": 5})
    game_id = r.json()["id"]
    view = poll(client, game_id)
    answered = 0
    while not view["done"]:
        p = view["prompt"]
        assert p and p["team"] == 1
        body = {"version": view["version"], "choice": p["hint"]}
        if p["tempo"]:
            body["tempo"] = p["hint_tempo"]
        assert client.post(f"/api/coach/{game_id}/answer", json=body).status_code == 200
        answered += 1
        view = poll(client, game_id, view["version"])
    assert answered > 10 and not view["error"]
    assert view["state"]["over"]
    plays = view["game"]["plays"]
    assert view["game"]["final"] == plays[-1]["score_after"]
    watched = [p["index"] for p in plays if p["has_replay"]]
    assert watched
    replay = client.get(f"/api/coach/{game_id}/plays/{watched[0]}/replay")
    assert replay.status_code == 200 and replay.json()["frames"]


def test_a_sim_game_needs_no_answers(client):
    game_id = client.post("/api/coach", json={"mode": "sim", "seed": 2}).json()["id"]
    view = poll(client, game_id)
    assert view["done"] and view["prompt"] is None


def test_bad_answers_are_refused(client):
    r = client.post(
        "/api/coach", json={"mode": "coach", "seed": 1, "at_the_line": False}
    )
    game_id = r.json()["id"]
    view = poll(client, game_id)
    url = f"/api/coach/{game_id}/answer"
    v = view["version"]
    assert (
        client.post(url, json={"version": v, "choice": "Moonshot"}).status_code == 400
    )
    assert (
        client.post(
            url, json={"version": v - 1, "choice": view["prompt"]["hint"]}
        ).status_code
        == 409
    )
    assert (
        client.post(
            url, json={"version": v, "choice": view["prompt"]["hint"]}
        ).status_code
        == 200
    )
    assert client.delete(f"/api/coach/{game_id}").status_code == 200
    assert client.get(f"/api/coach/{game_id}").status_code == 404
    assert client.post("/api/coach", json={"team": 2}).status_code == 400


def test_an_abandoned_game_stops():
    session = Session(0, Mode.COACH, seed=4, idle=0.2)
    session.thread.join(timeout=30)
    assert not session.thread.is_alive()
    view = session.view()
    assert view["done"] and not view["error"] and not view["state"]["over"]


def test_the_coach_page_is_the_viewer_in_coach_mode(client):
    page = client.get("/coach").text
    assert "window.FOOTBALL_COACH = true" in page and 'id="call"' in page
    assert "window.FOOTBALL_COACH = true" not in client.get("/viewer").text
