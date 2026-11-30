import copy

import numpy as np
import pytest

from src.engine import adjust
from src.engine.defense import DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME
from src.engine.engine import PassPlaySim
from src.engine.mistakes import blown_chance
from src.engine.players import DEFENSE_SLOTS, OFFENSE_SLOTS, Skill, identical_lineup
from src.engine.plays import PASS_PLAYS_BY_NAME, RUN_PLAYS
from src.engine.rungame import RunPlaySim
from src.game.calls import Outcome

OFFENSE = identical_lineup(OFFENSE_SLOTS)
DEFENSE = identical_lineup(DEFENSE_SLOTS)
MAN, ZONE = "Nickel Cover 1", "Nickel Cover 3"


def sim(play, call, seed=0, offense=OFFENSE, defense=DEFENSE, cls=PassPlaySim):
    plays = PASS_PLAYS_BY_NAME if cls is PassPlaySim else {p.name: p for p in RUN_PLAYS}
    return cls(
        plays[play],
        DEFENSE_CALLS_BY_NAME[call] if isinstance(call, str) else call,
        offense,
        defense,
        30,
        np.random.default_rng(seed),
    )


@pytest.fixture
def no_misreads(monkeypatch):
    monkeypatch.setattr(adjust, "misread_chance", lambda skill: 0.0)


def _ran(s, slot):
    s.run()
    return s.read_as.get(s.index[slot]), s.route_sits[s.index[slot]]


def test_crossers_sit_against_zone_and_run_against_man(no_misreads):
    assert _ran(sim("Y-Cross", ZONE), "Y") == ("zone", True)
    assert _ran(sim("Y-Cross", MAN), "Y") == ("man", False)


def test_a_choice_route_breaks_away_from_man(no_misreads):
    s = sim("Stick", MAN)
    y = s.index["Y"]
    start = s.pos[y].copy()
    s.run()
    assert s.read_as[y] == "man" and not s.route_sits[y]
    end = s.route_points[y][-1]
    assert abs(end[1] - start[1]) > 5  # worked across, away from his man
    s = sim("Stick", ZONE)
    s.run()
    assert s.read_as[s.index["Y"]] == "zone" and s.route_sits[s.index["Y"]]


def test_misreads_follow_awareness():
    assert adjust.misread_chance(90) < adjust.misread_chance(60)
    assert adjust.misread_chance(60) < adjust.misread_chance(30)


def test_when_the_qb_reads_it_differently_the_ball_misses(monkeypatch, no_misreads):
    """Throw only to the crosser: on a crossed read the ball goes to the
    window he would have sat in, not where he is."""
    play = PASS_PLAYS_BY_NAME["Y-Cross"]
    only_y = copy.replace(play, reads=[("Y", 2.1)])
    caught = {True: 0, False: 0}
    for crossed in (True, False):
        for seed in range(30):
            s = PassPlaySim(
                only_y,
                DEFENSE_CALLS_BY_NAME[MAN],
                OFFENSE,
                DEFENSE,
                30,
                np.random.default_rng(seed),
            )
            s.qb_misread = crossed
            result, _ = s.run()
            if s.throw_target == s.index["Y"]:
                caught[crossed] += result.outcome == Outcome.PASS_COMPLETE
    assert caught[True] < caught[False] / 2


def test_blown_assignments_follow_awareness():
    assert blown_chance(90, 0.01) < blown_chance(60, 0.01) < blown_chance(30, 0.01)
    assert blown_chance(60, 0.01) == pytest.approx(0.01)


def _count(events, text):
    return sum(text in e for _, e in events)


def test_sloppy_defenders_bust_coverages_sharp_ones_rarely():
    def busts(aw):
        d = copy.deepcopy(DEFENSE)
        for p in d.players.values():
            p.skills[Skill.AWARENESS] = aw
        n = 0
        for k in range(60):
            s = sim("Curl-Flat", DEFENSE_CALLS[k % len(DEFENSE_CALLS)], k, defense=d)
            s.run()
            n += _count(s.events, "busts the coverage")
        return n

    assert busts(20) > 3 * max(1, busts(90))


def test_a_missed_pickup_lets_the_rusher_in_unseen():
    o = copy.deepcopy(OFFENSE)
    for p in o.players.values():
        p.skills[Skill.AWARENESS] = 5
    seen = 0
    for seed in range(60):
        s = sim("Curl-Flat", "Okie fire zone", seed, offense=o)
        missed = [e for _, e in s.events if "misses the pickup" in e]
        if missed:
            seen += 1
            free = {s.slots[r] for r in s.free_rushers}
            assert any(m.split(" on ")[1] in free for m in missed)
    assert seen >= 3


def test_wrong_gap_defenders_flow_away_from_the_play():
    d = copy.deepcopy(DEFENSE)
    for p in d.players.values():
        p.skills[Skill.AWARENESS] = 5
    checked = 0
    for seed in range(40):
        s = sim("Inside Zone", "Base Cover 3", seed, defense=d, cls=RunPlaySim)
        if not s.wrong_gap:
            continue
        free = [j for j in s.wrong_gap if j in s.fillers]
        if not free:
            continue
        j = free[0]
        y0 = s.pos[j][1]
        _, replay = s.run()
        ys = [f.positions[2 * j + 1] for f in replay.frames if f.t <= 1.0]
        assert min((y - y0) * s.side for y in ys) < -0.5
        checked += 1
    assert checked >= 3
