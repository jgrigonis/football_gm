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


# ------------------------------------------------------------ pre-snap motion


def _motion_shares(plan, play, n=2000, **state):
    from src.game.calls import OffenseCall, Tempo

    c = Coordinator(3, plan=plan)
    game = _FakeGame(_state(**state))
    call = OffenseCall(PlayType.PASS, Tempo.NORMAL, play.name)
    picks = [c._motions(game, 0, play, call) for _ in range(n)]
    return (
        sum(bool(s) for s, _ in picks) / n,
        sum(bool(m) for _, m in picks) / n,
        picks,
    )


def test_motion_calls_follow_the_game_plan_and_stay_legal():
    from src.engine.motion import legal_call

    play = PASS_PLAYS_BY_NAME["Slant-Flat"]
    sets, snaps, picks = _motion_shares(GamePlan(), play)
    # Plays with motions drawn up use them more often than the league rate
    # (SET_REACH, SNAP_REACH), so the league share comes out at the rate.
    assert 0.6 < sets < 0.74 and 0.28 < snaps < 0.39
    for s, m in picks:
        assert legal_call(play, s, m) == (s, m)
    none = _motion_shares(GamePlan(motion_rate=0.0, snap_motion_rate=0.0), play)
    assert none[:2] == (0.0, 0.0)


def test_hurrying_with_the_clock_running_never_shifts():
    play = PASS_PLAYS_BY_NAME["Slant-Flat"]
    calm, _, _ = _motion_shares(GamePlan(), play, n=500)
    hurry, _, _ = _motion_shares(
        GamePlan(),
        play,
        n=500,
        quarter=4,
        clock=90,
        score=[0, 7],
        clock_status=ClockStatus.RUNNING,
    )
    assert calm > 0.5 and hurry == 0.0


def test_jet_sweep_brings_its_own_motion():
    jet = RUN_PLAYS_BY_NAME["Jet Sweep"]
    sets, snaps, _ = _motion_shares(GamePlan(), jet, n=200)
    assert sets == 0.0 and snaps == 0.0  # the play's snap motion is built in
    assert "Jet Sweep" in Coordinator(1).by_name


def test_qb_read_checks_out_of_a_play_built_for_the_other_coverage():
    from src.game.calls import DefenseCall, OffenseCall

    smash = OffenseCall(PlayType.PASS, play_name="Smash", set_motion="H across")
    checks = Counter()
    for seed in range(60):
        c = Coordinator(seed, personality=Personality(play_calling=100))
        game = _FakeGame(_state())
        game.qb_read = "man"
        out = c.audible(game, 0, smash, DefenseCall())
        checks[out.play_name] += 1
        assert out.set_motion == "H across"
    moved = {n for n in checks if n != "Smash"}
    assert sum(checks[n] for n in moved) > 40
    assert all(PASS_PLAYS_BY_NAME[n].formation == "Shotgun Doubles" for n in moved)
    from src.engine.plays import BEATS

    assert all(BEATS[n] == "man" for n in moved)
    # Unsure, or already the right play: stay.
    c = Coordinator(1, personality=Personality(play_calling=100))
    game.qb_read = "unsure"
    assert c.audible(game, 0, smash, DefenseCall()) is smash
    game.qb_read = "zone"
    assert c.audible(game, 0, smash, DefenseCall()) is smash


def test_defense_answers_motion_at_the_game_plan_rates():
    from src.engine.defense import DEFENSE_CALLS_BY_NAME

    c = Coordinator(2, plan=GamePlan(bump_rate=0.5, disguise_rate=0.3))
    man = [n for n, d in DEFENSE_CALLS_BY_NAME.items() if "bump" in d.answers][0]
    zone = [n for n, d in DEFENSE_CALLS_BY_NAME.items() if "slide" in d.answers][0]
    bumps = Counter(c._motion_answer(man) for _ in range(1000))
    hides = Counter(c._motion_answer(zone) for _ in range(1000))
    assert set(bumps) == {"", "bump"} and 0.4 < bumps["bump"] / 1000 < 0.6
    assert set(hides) == {"", "disguise"} and 0.22 < hides["disguise"] / 1000 < 0.38


def test_the_ai_only_calls_motions_drawn_up_for_the_play():
    from src.engine.motionfit import ai_motions

    fit = {"Slant-Flat": {"set": {"H across": -3.0, "Y across": 0.5}, "snap": {}}}
    assert ai_motions(fit, "Slant-Flat") == (["Y across"], [])
    assert ai_motions(fit, "Mesh") is None  # not measured: any legal motion
