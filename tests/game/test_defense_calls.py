from collections import Counter

from src.engine.defense import DEFENSE_CALLS_BY_NAME
from src.engine.formations import FORMATIONS
from src.engine.plays import PASS_PLAYS_BY_NAME, RUN_PLAYS_BY_NAME
from src.engine.resolver import PlayEngineResolver
from src.game.ai.coordinator import Coordinator, GamePlan, Personality
from src.game.events import Event, EventKind
from src.game.game import Game
from src.game.state import ClockStatus, GameState, Phase


class _FakeGame:
    def __init__(self, state, personnel=""):
        self.state = state
        self.events = []
        self.offense_personnel = personnel


def _state(**kw):
    s = GameState(phase=Phase.SCRIMMAGE, possession=1, ball_on=40, down=1, distance=10)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_predicts_pass_from_situation_and_personnel():
    c = Coordinator(1)
    long = c.predict_pass(_FakeGame(_state(down=3, distance=10)), 0, "10")
    heavy = c.predict_pass(_FakeGame(_state()), 0, "22")
    assert long > 0.9 and heavy < 0.35


def test_tendencies_shift_the_read_as_far_as_adaptability_allows():
    s = _state()
    game = _FakeGame(s)
    sharp = Coordinator(1, personality=Personality(adaptability=90))
    stubborn = Coordinator(1, personality=Personality(adaptability=0))
    base = Coordinator(1).predict_pass(game, 0, "11")
    for c in (sharp, stubborn):
        c.tendencies["1st"] = [True] * 10  # they throw every 1st down
    assert sharp.predict_pass(game, 0, "11") > base + 0.15
    assert stubborn.predict_pass(game, 0, "11") == base


def _front_shares(c, state, personnel):
    weights = c.defense_weights(_FakeGame(state, personnel), 0, personnel)
    shares = Counter()
    for n, w in weights.items():
        shares[DEFENSE_CALLS_BY_NAME[n].front] += w / sum(weights.values())
    return shares


def _fronts(c, state, personnel):
    """The fronts the call sheet leans on (others are rare change-ups)."""
    return {f for f, share in _front_shares(c, state, personnel).items() if share > 0.1}


def test_the_front_matches_the_personnel():
    c = Coordinator(1)
    assert _fronts(c, _state(), "11") == {"Nickel"}
    assert _fronts(c, _state(down=3, distance=12), "10") <= {"Dime", "Nickel"}
    assert _fronts(c, _state(), "21") == {"4-3", "3-4"}
    assert _fronts(c, _state(ball_on=99, distance=1), "22") == {"Goal Line"}


def test_off_fronts_are_rare_change_ups():
    shares = _front_shares(Coordinator(1), _state(), "11")
    assert 0 < 1 - shares["Nickel"] < 0.15
    goal = _front_shares(Coordinator(1), _state(ball_on=99, distance=1), "22")
    assert set(goal) == {"Goal Line"}


def test_prevent_at_the_end_of_the_half():
    c = Coordinator(1)
    s = _state(quarter=2, clock=12, ball_on=40, clock_status=ClockStatus.STOPPED)
    w = c.defense_weights(_FakeGame(s, "11"), 0, "11")
    best = max(w, key=w.get)
    call = DEFENSE_CALLS_BY_NAME[best]
    assert call.pressure == "4-man rush" and call.coverage in (
        "Cover 2",
        "Cover 4",
        "Cover 6",
        "Tampa 2",
        "2-Man",
    )


def test_calls_the_offense_keeps_beating_lose_weight():
    game = _FakeGame(_state(), "11")
    c = Coordinator(1)
    base = c.defense_weights(game, 0, "11")
    c.def_results["Nickel Cover 3"] = [True] * 6
    assert (
        c.defense_weights(game, 0, "11")["Nickel Cover 3"]
        < 0.5 * base["Nickel Cover 3"]
    )


def test_blitz_rate_follows_the_game_plan():
    game = _FakeGame(_state(down=2, distance=6), "11")

    def blitz_share(rate):
        w = Coordinator(1, plan=GamePlan(blitz_rate=rate)).defense_weights(
            game, 0, "11"
        )
        blitz = sum(
            v for n, v in w.items() if DEFENSE_CALLS_BY_NAME[n].pressure != "4-man rush"
        )
        return blitz / sum(w.values())

    assert blitz_share(0.6) > 2 * blitz_share(0.15)


def test_observing_an_opponent_snap():
    c = Coordinator(1)
    c._def_pending = "Nickel Cover 2"
    e = Event(
        EventKind.PLAY, 1, 600, team=1, down=1, distance=10, play_type="pass", yards=12
    )
    game = _FakeGame(_state())
    game.events = [e]
    c.observe(game, 0)
    assert c.tendencies["1st"] == [True]
    assert c.def_results["Nickel Cover 2"] == [True]


def test_in_a_game_the_defense_matches_what_it_sees():
    game = Game((Coordinator(3), Coordinator(4)), PlayEngineResolver(3), seed=3).play()
    plays = {**PASS_PLAYS_BY_NAME, **RUN_PLAYS_BY_NAME}
    seen = Counter()
    light, light_off, heavy, heavy_off = 0, [], 0, []
    for e in game.events:
        r = e.replay
        if r is None or r.play not in plays or e.down == 0:
            continue
        personnel = FORMATIONS[plays[r.play].formation].personnel
        front = DEFENSE_CALLS_BY_NAME[r.coverage].front
        seen[(personnel, front)] += 1
        # The matching front, with an occasional off-front change-up.
        if personnel in ("10", "11"):
            light += 1
            if front not in ("Nickel", "Dime", "Goal Line"):
                light_off.append((r.play, r.coverage))
        # Base fronts against two backs or two tight ends, unless it's an
        # obvious passing down (then nickel or dime is the right answer).
        if personnel in ("21", "22") and 1 < e.distance < 8 and 100 - e.ball_on > 2:
            heavy += 1
            if front not in ("4-3", "3-4"):
                heavy_off.append((r.play, r.coverage))
    assert len(light_off) <= 0.15 * light, light_off
    assert len(heavy_off) <= max(1, 0.15 * heavy), heavy_off
    assert len({f for _, f in seen}) >= 3


def _stunt_share(c, state, personnel):
    w = c.defense_weights(_FakeGame(state, personnel), 0, personnel)
    four = {
        n: v for n, v in w.items() if DEFENSE_CALLS_BY_NAME[n].pressure == "4-man rush"
    }
    return sum(v for n, v in four.items() if DEFENSE_CALLS_BY_NAME[n].stunt) / sum(
        four.values()
    )


def test_line_games_lean_on_passing_downs_and_follow_the_game_plan():
    c = Coordinator(1)
    long = _stunt_share(c, _state(down=3, distance=12), "11")
    short = _stunt_share(c, _state(down=3, distance=1), "11")
    assert 0.25 < long < 0.45 and short < long - 0.1
    none = Coordinator(1, plan=GamePlan(stunt_rate=0.0))
    assert _stunt_share(none, _state(down=3, distance=12), "11") == 0
