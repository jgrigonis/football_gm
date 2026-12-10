import copy

import numpy as np
import pytest

from src.engine.defense import DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME
from src.engine.players import DEFENSE_SLOTS, OFFENSE_SLOTS, Skill, identical_lineup
from src.engine.plays import RUN_PLAYS, RUN_PLAYS_BY_NAME
from src.engine.replay import Body
from src.engine.rungame import RunPlaySim
from src.game.calls import Outcome

OFFENSE = identical_lineup(OFFENSE_SLOTS)
DEFENSE = identical_lineup(DEFENSE_SLOTS)
RUNS = [p for p in RUN_PLAYS if "short" not in p.tags]


def sim(play="Inside Zone", call="Base Cover 3", seed=0, mirror=False, **kw):
    return RunPlaySim(
        RUN_PLAYS_BY_NAME[play],
        DEFENSE_CALLS_BY_NAME[call],
        kw.get("offense", OFFENSE),
        kw.get("defense", DEFENSE),
        kw.get("ball_on", 25),
        np.random.default_rng(seed),
        mirror=mirror,
    )


def ypc(offense=OFFENSE, defense=DEFENSE, n=280, seed=0):
    rng = np.random.default_rng(seed)
    yards = []
    for k in range(n):
        s = RunPlaySim(
            RUNS[k % len(RUNS)],
            DEFENSE_CALLS[k % len(DEFENSE_CALLS)],
            offense,
            defense,
            25,
            rng,
            mirror=bool(k // len(RUNS) % 2),
        )
        yards.append(s.run()[0].yards)
    return float(np.mean(yards))


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("play", [p.name for p in RUN_PLAYS])
def test_every_run_works_against_every_call(play, mirror):
    for k, call in enumerate(DEFENSE_CALLS):
        s = sim(play, call.name, seed=k, mirror=mirror)
        result, replay = s.run()
        assert result.outcome in (Outcome.RUN, Outcome.FUMBLE_LOST)
        assert -25 <= result.yards <= 75
        assert len(replay.players) == 22
        assert all(len(f.positions) == 44 for f in replay.frames)
        carriers = {f.carrier for f in replay.frames[1:] if f.carrier >= 0}
        expected = "QB" if play == "QB Sneak" else RUN_PLAYS_BY_NAME[play].carrier
        assert s.slots[s.carrier] == expected
        assert s.index[expected] in carriers


def test_handoff_happens_behind_the_line_and_hands_the_ball_over():
    s = sim("Inside Zone")
    _, replay = s.run()
    handoff = next(t for t, e in replay.events if e.startswith("Handoff"))
    assert 0.3 <= handoff <= 1.0
    frame = next(f for f in replay.frames if f.t >= handoff)
    rb = s.index["RB"]
    assert frame.carrier == rb
    assert frame.positions[2 * rb] < -2.0


def test_toss_is_pitched_through_the_air():
    s = sim("Toss")
    _, replay = s.run()
    pitched = [f for f in replay.frames if f.carrier == -1]
    assert pitched and all(f.ball[2] > 1.0 for f in pitched)


def test_linemen_block_and_defenders_fight_off_blocks():
    engaged = shed = 0
    for seed in range(20):
        s = sim("Inside Zone", seed=seed)
        _, replay = s.run()
        line = [s.index[x] for x in ("LT", "LG", "C", "RG", "RT")]
        engaged += any(f.bodies[i] == Body.ENGAGED for f in replay.frames for i in line)
        shed += any("sheds" in e for _, e in replay.events)
    assert engaged == 20
    assert 0 < shed < 20


def test_power_pulls_the_backside_guard_and_kicks_out_the_end():
    s = sim("Power")
    lg = s.index["LG"]
    assert lg in s.pullers
    assert s.slots[s.assign[s.index["FB"]]].startswith("DE")
    _, replay = s.run()
    ys = [f.positions[2 * lg + 1] for f in replay.frames[:30]]
    assert max(ys) > 2.0  # crossed the formation to the play side


def test_mirrored_runs_go_the_other_way():
    right = sim("Outside Zone", seed=3)
    left = sim("Outside Zone", seed=3, mirror=True)
    assert right.aim_y > 0 > left.aim_y


def test_all_average_runs_gain_about_league_average():
    assert 3.5 < ypc() < 6.0


def ypc2(offense=OFFENSE):
    """Two seeds: one is too noisy to rank three teams."""
    return (ypc(offense) + ypc(offense, seed=1)) / 2


def test_better_run_blocking_and_vision_gain_more():
    base = ypc2()
    strong = copy.deepcopy(OFFENSE)
    weak = copy.deepcopy(OFFENSE)
    # An 85 line gains only about 0.2 yds a carry over an average one,
    # inside the noise of two seeds; the ends of the scale rank cleanly.
    for slot in ("LT", "LG", "C", "RG", "RT"):
        strong.players[slot].skills[Skill.RUN_BLOCKING] = 95
        weak.players[slot].skills[Skill.RUN_BLOCKING] = 25
    assert ypc2(strong) > base > ypc2(weak)
    seeing = copy.deepcopy(OFFENSE)
    blind = copy.deepcopy(OFFENSE)
    seeing.players["RB"].skills[Skill.VISION] = 90
    blind.players["RB"].skills[Skill.VISION] = 30
    assert ypc2(seeing) > ypc2(blind)


def test_a_lineman_comes_off_a_double_team_for_a_blitzer():
    """A blitzing linebacker shooting a gap gets picked up instead of
    running free at the mesh."""
    picked = 0
    for seed in range(12):
        s = sim(
            "Inside Zone", "Nickel Cover 0 overload", seed=seed, mirror=bool(seed % 2)
        )
        assert s.blitzers
        s.event("Snap")
        while s.phase != "dead" and s.t < 1.2:
            s.tick()
        picked += any(j in s.blitzers for j in s.assign.values()) or any(
            j in s.blitzers for j in s.engaged
        )
    assert picked >= 9


def test_runs_against_the_all_out_blitz_still_gain_some():
    rng = np.random.default_rng(4)
    yards = [
        RunPlaySim(
            RUN_PLAYS_BY_NAME["Inside Zone"],
            DEFENSE_CALLS_BY_NAME["Nickel Cover 0 overload"],
            OFFENSE,
            DEFENSE,
            25,
            rng,
            mirror=bool(k % 2),
        )
        .run()[0]
        .yards
        for k in range(120)
    ]
    assert np.mean(yards) > 2.5
