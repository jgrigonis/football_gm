import threading
import time

import pytest
from fastapi.testclient import TestClient

from src.api.live import Clock, LiveGame
from src.api.main import app
from src.game.human import Mode


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def poll(client, game_id, seat, after=-1):
    r = client.get(
        f"/api/live/{game_id}", params={"seat": seat, "after": after, "wait": 20}
    )
    assert r.status_code == 200
    return r.json()


def take_hint(client, game_id, seat, view):
    p = view["prompt"]
    body = {"seat": seat, "version": view["version"], "choice": p["hint"]}
    if p["tempo"]:
        body["tempo"] = p["hint_tempo"]
    return client.post(f"/api/live/{game_id}/answer", json=body)


def test_a_full_game_against_the_ai_through_the_api(client):
    r = client.post("/api/live", json={"team": 1, "mode": "key_moments", "seed": 5})
    game_id, seat = r.json()["id"], r.json()["seat"]
    view = poll(client, game_id, seat)
    answered = 0
    while not view["done"]:
        p = view["prompt"]
        if p is None:
            view = poll(client, game_id, seat, view["version"])
            continue
        assert p["team"] == 1 and p["time_left"] is None  # no clock vs AI
        assert take_hint(client, game_id, seat, view).status_code == 200
        answered += 1
        view = poll(client, game_id, seat, view["version"])
    assert answered > 10 and not view["error"]
    assert view["state"]["over"]
    assert not view["opponent"]["person"]
    plays = view["game"]["plays"]
    assert view["game"]["final"] == plays[-1]["score_after"]
    watched = [p["index"] for p in plays if p["has_replay"]]
    replay = client.get(
        f"/api/live/{game_id}/plays/{watched[0]}/replay", params={"seat": seat}
    )
    assert replay.status_code == 200 and replay.json()["frames"]


def test_two_people_play_a_full_game(client):
    r = client.post(
        "/api/live",
        json={"team": 0, "opponent": "person", "mode": "coach", "seed": 8,
              "clock": "off"},
    ).json()  # fmt: skip
    game_id, host = r["id"], r["seat"]
    first = poll(client, game_id, host)
    assert not first["started"] and first["opponent"] == {
        "person": True, "joined": False, "away": False, "calling": False,
    }  # fmt: skip
    info = client.get(f"/api/live/{game_id}/info").json()
    assert [s["open"] for s in info["seats"]] == [False, True]
    joined = client.post(f"/api/live/{game_id}/join").json()
    assert joined["team"] == 1
    assert client.post(f"/api/live/{game_id}/join").status_code == 409
    seats = {0: host, 1: joined["seat"]}
    kinds = {0: {}, 1: {}}
    errors = []

    def coach(team):
        try:
            view = poll(client, game_id, seats[team])
            while not view["done"]:
                p = view["prompt"]
                if p is None:  # the other side is calling
                    view = poll(client, game_id, seats[team], view["version"])
                    continue
                key = (p["kind"], p["info"].get("step", ""))
                kinds[team][key] = kinds[team].get(key, 0) + 1
                assert take_hint(client, game_id, seats[team], view).status_code == 200
                view = poll(client, game_id, seats[team], view["version"])
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=coach, args=(t,)) for t in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert not errors
    end = poll(client, game_id, seats[0])
    assert end["done"] and not end["error"] and end["state"]["over"]
    for team in (0, 1):
        # Defense in three steps: blind, then the match, then the line.
        assert kinds[team][("defense", "blind")] > 20
        assert kinds[team][("defense", "match")] > 20
        assert kinds[team][("shift", "")] > 10
        assert kinds[team][("audible", "")] > 10
    assert ("defense", "call") not in kinds[0]  # never one call alone


def run_both(live: LiveGame, answer, until=None, limit=60.0):
    """Answer for both seats from two threads; ``answer(team, prompt)``
    returns a choice, or None to leave the prompt to run out."""
    seats = {s.team: s.token for s in live.seats}
    stop = time.monotonic() + limit

    def coach(team):
        after = -1
        while time.monotonic() < stop:
            view = live.view(seats[team], after, 0.5)
            if view["done"] or (until and until(live)):
                return
            p = view["prompt"]
            if p is None:
                after = view["version"]
                continue
            choice = answer(team, p)
            if choice is None:
                after = view["version"]
                continue
            try:
                live.answer(
                    seats[team],
                    view["version"],
                    choice,
                    p["hint_tempo"] if p["tempo"] else "",
                )
            except Exception:  # noqa: BLE001  raced a play clock
                pass
            after = view["version"]

    threads = [threading.Thread(target=coach, args=(t,), daemon=True) for t in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=limit + 5)


def two_people(**kw) -> LiveGame:
    live = LiveGame((True, True), **kw)
    live.take_seat(0)
    live.take_seat(1)
    return live


def test_both_sides_are_asked_at_once():
    live = two_people(seed=3, clock=Clock.OFF)
    seen = []

    def answer(team, p):
        if p["kind"] == "defense" and p["info"]["step"] == "blind":
            with live.cond:
                offense = live.seats[1 - team].prompt
                seen.append(offense is not None and offense.kind == "offense")
        return p["hint"]

    run_both(live, answer, until=lambda g: len(seen) >= 5, limit=60)
    live.close()
    assert len(seen) >= 5 and all(seen)


def test_a_play_clock_that_runs_out_makes_the_call():
    live = LiveGame((True, False), clock=Clock.STANDARD, seed=2)
    live.take_seat(0)
    from src.game import human

    windows = dict(human.WINDOWS)
    try:
        for k in human.WINDOWS:
            human.WINDOWS[k] = 0.05
        live_seat = live.seats[0].token
        deadline = time.monotonic() + 30
        made = 0
        last = -1
        while made < 6 and time.monotonic() < deadline:
            view = live.view(live_seat, last, 2)  # polls, never answers
            if view["prompt"]:
                assert view["prompt"]["time_left"] is not None
                last = view["version"]
                made += 1
        assert made >= 6  # the game kept moving with nobody answering
    finally:
        human.WINDOWS.update(windows)
        live.close()


def test_the_ai_covers_a_person_who_goes_away():
    live = LiveGame((True, True), seed=4, away=0.2, clock=Clock.OFF)
    a, b = live.take_seat(0), live.take_seat(1)
    deadline = time.monotonic() + 60
    snapped = 0
    while snapped < 20 and time.monotonic() < deadline:
        view = live.view(a.token, -1, 1)  # only team 0 is here
        if view["prompt"]:
            try:
                live.answer(a.token, view["version"], view["prompt"]["hint"])
            except Exception:  # noqa: BLE001
                pass
        snapped = len(view["game"]["plays"])
    assert snapped >= 20
    assert live.view(a.token)["opponent"]["away"]
    live.view(b.token)  # back
    assert not live.view(a.token)["opponent"]["away"]
    live.close()


def test_a_mode_change_needs_the_other_person():
    live = two_people(seed=6, mode=Mode.COACH, clock=Clock.OFF)
    a, b = (s.token for s in live.seats)
    live.propose(a, Mode.SIM)
    assert live.view(b)["proposal"] == {"mode": "sim", "by": 0}
    assert live.mode == Mode.COACH
    with pytest.raises(Exception):
        live.respond(a, True)  # not your own proposal
    live.respond(b, True)
    assert live.mode == Mode.SIM and all(
        c.mode == Mode.SIM for c in live.people.values()
    )
    run_both(live, lambda team, p: p["hint"], limit=60)
    view = live.view(a)
    assert view["done"] and "sim" in view["notice"]


def test_bad_requests_are_refused(client):
    r = client.post(
        "/api/live", json={"mode": "coach", "seed": 1, "at_the_line": False}
    ).json()
    game_id, seat = r["id"], r["seat"]
    view = poll(client, game_id, seat)
    url = f"/api/live/{game_id}/answer"
    v = view["version"]
    hint = view["prompt"]["hint"]
    assert (
        client.post(
            url, json={"seat": seat, "version": v, "choice": "Moonshot"}
        ).status_code
        == 400
    )
    assert (
        client.post(
            url, json={"seat": "nope", "version": v, "choice": hint}
        ).status_code
        == 403
    )
    assert (
        client.post(
            url, json={"seat": seat, "version": v - 1, "choice": hint}
        ).status_code
        == 409
    )
    assert (
        client.post(url, json={"seat": seat, "version": v, "choice": hint}).status_code
        == 200
    )
    assert client.post(f"/api/live/{game_id}/join").status_code == 409  # vs AI: no seat
    assert (
        client.delete(f"/api/live/{game_id}", params={"seat": seat}).status_code == 200
    )
    assert client.post("/api/live", json={"team": 2}).status_code == 400
    assert client.get("/api/live/nosuchgame/info").status_code == 404


def test_the_coach_page_is_the_viewer_in_coach_mode(client):
    page = client.get("/coach").text
    assert "window.FOOTBALL_COACH = true" in page and 'id="call"' in page
    assert "window.FOOTBALL_COACH = true" not in client.get("/viewer").text


def test_against_the_ai_the_game_waits_for_a_person_who_is_slow_to_call(client):
    """Watching replays and thinking take a while; nobody else is waiting, so
    the AI doesn't step in and play on without the person."""
    live = LiveGame((True, False), seed=3, away=0.2, clock=Clock.OFF)
    try:
        seat = live.take_seat(0)
        view = live.view(seat.token, -1, 5)
        while not view["prompt"]:
            view = live.view(seat.token, view["version"], 5)
        time.sleep(1.0)  # well past ``away``
        again = live.view(seat.token)
        assert again["prompt"] == view["prompt"] | {"time_left": None}
        assert len(again["game"]["plays"]) == len(view["game"]["plays"])
    finally:
        live.close()


def test_the_page_checks_in_while_it_plays_replays(client):
    r = client.post("/api/live", json={"mode": "coach", "seed": 2}).json()
    url = f"/api/live/{r['id']}/here"
    assert client.post(url, json={"seat": r["seat"]}).status_code == 200
    assert client.post(url, json={"seat": "nope"}).status_code == 403
