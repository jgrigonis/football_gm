from src.game.ai import film
from src.game.ai.coordinator import Coordinator, Personality
from src.game.calls import PlayType
from src.game.events import Event, EventKind
from src.game.state import GameState, Phase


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


def _snap(team, play="", call="", personnel="11", **kw):
    return Event(
        EventKind.PLAY,
        1,
        600,
        team=team,
        down=kw.get("down", 1),
        distance=kw.get("distance", 10),
        play_type=kw.get("play_type", "pass"),
        yards=kw.get("yards", 0),
        personnel=personnel,
        play=play,
        call=call,
    )


def test_the_table_covers_the_playbook_and_the_usual_mix():
    """Rerun ``python -m src.game.ai.film`` when the playbook changes."""
    raw = film._raw()
    assert raw["plays"] == [p.name for p in film.table_plays()]
    assert raw["calls"] == [c.name for c in film.table_calls()]
    usage = film.usage()
    assert set(usage["calls"]) == {"1st", "short", "medium", "long"}
    assert {"11", "12", "21"} <= set(usage["plays"])
    for group in (*usage["plays"].values(), *usage["calls"].values()):
        assert abs(sum(group.values()) - 1) < 0.01


def test_the_usual_mix_shows_no_edge_and_a_habit_does():
    prior = film.usage()["calls"]["1st"]
    plays = list(film.load())
    usual = film.tendency_edge(
        film.load(), {c: 100 * w for c, w in prior.items()}, prior, plays
    )
    assert max(abs(v) for v in usual.values()) < 0.02
    spam = film.tendency_edge(
        film.load(), {"Nickel Cover 0 overload": 12}, prior, plays
    )
    table = film.load()
    total = sum(prior.values())

    def gain(p):  # against Cover 0, beyond against the usual mix
        usual = sum(w * table[p].get(c, 0.0) for c, w in prior.items()) / total
        return table[p]["Nickel Cover 0 overload"] - usual

    beater = max(plays, key=gain)
    assert spam[beater] == max(spam.values()) > 0.3


def test_a_couple_of_snaps_say_little():
    prior = film.usage()["calls"]["1st"]
    plays = list(film.load())
    one = film.tendency_edge(film.load(), {"Nickel Cover 0 overload": 1}, prior, plays)
    ten = film.tendency_edge(film.load(), {"Nickel Cover 0 overload": 10}, prior, plays)
    assert max(one.values()) < 0.5 * max(ten.values())


def test_the_defense_counters_a_play_the_offense_keeps_running():
    def after(play):
        game = _FakeGame(_state(), "11")
        c = Coordinator(1)
        game.events = [_snap(1, play=play) for _ in range(10)]
        c.observe(game, 0)
        w = c.defense_weights(game, 0, "11")
        return {n: v / sum(w.values()) for n, v in w.items()}

    # The same ten passes, with and without the play's name on film.
    blind, seen = after(""), after("Fade")
    view = film.defense_view()
    best = max(blind, key=lambda n: view[n]["Fade"])
    worst = min(blind, key=lambda n: view[n]["Fade"])
    assert seen[best] > 1.5 * blind[best]
    assert seen[worst] < 0.67 * blind[worst]


def test_the_offense_counters_a_call_the_defense_keeps_making():
    game = _FakeGame(_state(possession=0))
    c = Coordinator(1)
    base = c.weights(game, 0, PlayType.PASS)
    game.events = [_snap(0, call="Nickel Cover 0 overload") for _ in range(10)]
    c.observe(game, 0)
    after = c.weights(game, 0, PlayType.PASS)
    table = film.load()
    best = max(base, key=lambda n: table[n]["Nickel Cover 0 overload"])
    assert after[best] / sum(after.values()) > 1.5 * base[best] / sum(base.values())


def test_the_offense_passes_more_against_a_call_built_to_stop_the_run():
    game = _FakeGame(_state(possession=0))
    c = Coordinator(1, personality=Personality(adaptability=90))
    base = c.pass_rate(game, 0)
    game.events = [_snap(0, call="Base Cover 1 Mike blitz") for _ in range(10)]
    c.observe(game, 0)
    # The Mike blitz from base stuffs runs on film and gives up big plays
    # to the right passes, so a defense that keeps calling it sees more
    # passes.
    assert c.pass_rate(game, 0) > base + 0.05
    stubborn = Coordinator(1, personality=Personality(adaptability=0))
    before = stubborn.pass_rate(_FakeGame(_state(possession=0)), 0)
    stubborn.observe(game, 0)
    assert stubborn.pass_rate(game, 0) == before


def test_a_coach_who_doesnt_adapt_ignores_the_film():
    game = _FakeGame(_state(), "11")
    c = Coordinator(1, personality=Personality(adaptability=0))
    base = c.defense_weights(game, 0, "11")
    game.events = [_snap(1, play="Fade") for _ in range(10)]
    c.observe(game, 0)
    assert c.defense_weights(game, 0, "11") == base


def test_the_coordinator_leans_on_plays_that_work():
    game = _FakeGame(_state(possession=0))
    values = film.play_values("1st")
    sharp = Coordinator(1, personality=Personality(play_calling=90))
    dull = Coordinator(1, personality=Personality(play_calling=10))
    a = sharp.weights(game, 0, PlayType.PASS)
    b = dull.weights(game, 0, PlayType.PASS)
    best = max(a, key=lambda n: values[n])
    worst = min(a, key=lambda n: values[n])
    assert a[best] / a[worst] > b[best] / b[worst]
