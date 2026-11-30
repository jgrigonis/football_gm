from collections import Counter

import pytest

from src.engine.plays import PASS_PLAYS_BY_NAME, RUN_PLAYS_BY_NAME
from src.engine.resolver import PlayEngineResolver
from src.game.ai.coordinator import (
    Coordinator,
    GamePlan,
    Personality,
    Situation,
    situation_fit,
    success,
)
from src.game.calls import PlayType
from src.game.game import Game
from src.game.state import ClockStatus, GameState, Phase


def sit(down=1, distance=10, to_goal=60, hurrying=False, killing=False):
    return Situation(down, distance, to_goal, hurrying, killing)


def test_situation_fit():
    sneak = RUN_PLAYS_BY_NAME["QB Sneak"]
    assert situation_fit(sneak, sit(3, 1)) > 1 and situation_fit(sneak, sit(2, 9)) == 0
    verts = PASS_PLAYS_BY_NAME["Four Verticals"]
    assert situation_fit(verts, sit(to_goal=8)) < 0.2 * situation_fit(verts, sit())
    draw = RUN_PLAYS_BY_NAME["Draw"]
    assert situation_fit(draw, sit(2, 12)) > situation_fit(draw, sit(3, 1))
    pa = PASS_PLAYS_BY_NAME["Boot"]
    assert situation_fit(pa, sit(hurrying=True)) < situation_fit(pa, sit())


def test_success_rate_yardsticks():
    assert success(1, 10, 4) and not success(1, 10, 3)
    assert success(2, 5, 3) and not success(3, 5, 4)


class _FakeGame:
    def __init__(self, state):
        self.state = state
        self.events = []


def _state(**kw):
    s = GameState(phase=Phase.SCRIMMAGE, ball_on=40, down=1, distance=10)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_what_works_gets_more_weight_as_far_as_adaptability_allows():
    game = _FakeGame(_state())
    sharp = Coordinator(1, personality=Personality(adaptability=90))
    stubborn = Coordinator(1, personality=Personality(adaptability=0))
    for c in (sharp, stubborn):
        c.results["Smash"] = [True] * 6
        c.results["Mesh"] = [False] * 6
    w = sharp.weights(game, 0, PlayType.PASS)
    base = Coordinator(1).weights(game, 0, PlayType.PASS)
    assert w["Smash"] / base["Smash"] > 1.5
    assert w["Mesh"] / base["Mesh"] < 0.8
    assert stubborn.weights(game, 0, PlayType.PASS)["Smash"] == pytest.approx(
        base["Smash"]
    )


def test_self_scouting_and_favorites():
    game = _FakeGame(_state())
    c = Coordinator(1, plan=GamePlan(favorites={"Stick": 3.0}))
    base = Coordinator(1).weights(game, 0, PlayType.PASS)
    assert c.weights(game, 0, PlayType.PASS)["Stick"] == pytest.approx(
        3 * base["Stick"]
    )
    c.calls += ["Stick", "Stick"]
    assert c.weights(game, 0, PlayType.PASS)["Stick"] == pytest.approx(
        3 * 0.36 * base["Stick"]
    )


def test_hail_mary_on_the_last_snap_of_the_half():
    s = _state(quarter=2, clock=4.0, ball_on=50, clock_status=ClockStatus.STOPPED)
    c = Coordinator(2)
    assert c.play_name(_FakeGame(s), 0, PlayType.PASS) == "Hail Mary"


def test_a_coordinated_game_calls_plays_that_fit():
    c0, c1 = Coordinator(5), Coordinator(6)
    game = Game((c0, c1), PlayEngineResolver(5), seed=5).play()
    assert game.state.phase == Phase.OVER
    calls = Counter(c0.calls + c1.calls)
    assert len(calls) >= 15  # spread across the playbook
    assert max(calls.values()) < 0.15 * sum(calls.values())
    sneaks = [
        e for e in game.events if e.replay is not None and e.replay.play == "QB Sneak"
    ]
    assert all(e.distance <= 1 for e in sneaks)
    # Both coaches scored their own plays as the game went.
    assert c0.results and c1.results
