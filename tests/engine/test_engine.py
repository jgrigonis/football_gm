import json

import numpy as np
import pytest

from src.engine.engine import DT, PassPlaySim
from src.engine.players import (
    DEFENSE_SLOTS,
    OFFENSE_SLOTS,
    Skill,
    identical_lineup,
    identical_player,
)
from src.engine.defense import DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME, FRONTS
from src.engine.plays import PASS_PLAYS, PASS_PLAYS_BY_NAME
from src.engine.replay import Body
from src.engine.resolver import PassOnlyCoach, PlayEngineResolver
from src.game.boxscore import box_score
from src.game.calls import Outcome
from src.game.events import EventKind
from src.game.game import Game
from src.game.simple_coach import SimpleCoach
from src.game.state import Phase

OFFENSE = identical_lineup(OFFENSE_SLOTS)
DEFENSE = identical_lineup(DEFENSE_SLOTS)


def run(play="Slant-Flat", coverage="Nickel Cover 3", ball_on=25, seed=0, mirror=False):
    sim = PassPlaySim(
        PASS_PLAYS_BY_NAME[play],
        DEFENSE_CALLS_BY_NAME[coverage],
        OFFENSE,
        DEFENSE,
        ball_on,
        np.random.default_rng(seed),
        mirror=mirror,
    )
    result, replay = sim.run()
    return sim, result, replay


def test_every_play_runs_against_every_defensive_call():
    for play in PASS_PLAYS:
        for k, call in enumerate(DEFENSE_CALLS):
            _, result, replay = run(play.name, call.name, mirror=bool(k % 2))
            assert result.outcome in {
                Outcome.PASS_COMPLETE,
                Outcome.PASS_INCOMPLETE,
                Outcome.SACK,
                Outcome.INTERCEPTION,
                Outcome.FUMBLE_LOST,
            }
            assert 0 < result.play_time <= 14.0
            assert replay.frames[-1].t == pytest.approx(result.play_time, abs=0.06)


def test_a_play_is_deterministic_for_a_seed():
    a = run(seed=11)[2].to_dict()
    b = run(seed=11)[2].to_dict()
    assert a == b


def test_replay_has_every_player_every_tick_and_serializes():
    sim, result, replay = run(seed=3)
    assert len(replay.players) == 22
    assert sum(p["team"] == 0 for p in replay.players) == 11
    times = [f.t for f in replay.frames]
    assert times[0] == 0 and all(
        b - a == pytest.approx(DT) for a, b in zip(times, times[1:])
    )
    for f in replay.frames:
        assert len(f.positions) == 44 and len(f.bodies) == 22
    text = json.dumps(replay.to_dict())
    assert '"frames"' in text and replay.events[0][1] == "Snap"


def test_players_never_overlap_much():
    _, _, replay = run(seed=5)
    for f in replay.frames[::5]:
        pos = np.array(f.positions).reshape(22, 2)
        d = np.hypot(*(pos[:, None, :] - pos[None, :, :]).transpose(2, 0, 1))
        np.fill_diagonal(d, 9)
        # Bodies in contact by design: blocks, wraps, and the ball carrier.
        upright = [
            i for i in range(22) if f.bodies[i] == Body.RUNNING and i != f.carrier
        ]
        assert d[np.ix_(upright, upright)].min() > 0.3


def test_nobody_outruns_their_top_speed():
    sim, _, replay = run(play="Four Verticals", seed=2)
    top = sim.top_speed.max()
    frames = replay.frames
    for a, b in zip(frames, frames[1:]):
        pa = np.array(a.positions).reshape(22, 2)
        pb = np.array(b.positions).reshape(22, 2)
        speeds = np.hypot(*(pb - pa).T) / DT
        # Allow for bodies being pushed apart in a collision.
        assert speeds.max() < top * 1.6


def test_completion_yards_match_where_the_carrier_ended():
    for seed in range(30):
        sim, result, replay = run(seed=seed)
        if result.outcome == Outcome.PASS_COMPLETE:
            end_x = replay.frames[-1].positions[2 * sim.carrier]
            assert abs(result.yards - end_x) <= 1.0 or result.yards == 75
            return
    pytest.fail("no completion in 30 plays")


def test_touchdowns_cap_at_the_goal_line():
    for seed in range(40):
        _, result, _ = run(
            play="Slant-Flat", coverage="Nickel Cover 2", ball_on=92, seed=seed
        )
        if result.outcome == Outcome.PASS_COMPLETE:
            assert result.yards <= 8


def test_better_pass_rush_gets_more_sacks():
    # Only fronts whose rushers are the four linemen rated here: in the 3-4
    # the nose and an outside backer rush too, and dilute the difference.
    four_down = [
        c
        for c in DEFENSE_CALLS
        if set(FRONTS[c.front].linemen) == {"DE_L", "DT_L", "DT_R", "DE_R"}
    ][:9]

    def sack_rate(rush):
        defense = identical_lineup(DEFENSE_SLOTS)
        for slot in ("DE_L", "DT_L", "DT_R", "DE_R"):
            defense.players[slot].skills[Skill.PASS_RUSH] = rush
        rng = np.random.default_rng(7)
        dropbacks = [p for p in PASS_PLAYS if p.group == "dropback"]
        sacks = 0
        for k in range(200):
            sim = PassPlaySim(
                dropbacks[k % len(dropbacks)],
                four_down[k % len(four_down)],
                OFFENSE,
                defense,
                25,
                rng,
            )
            sacks += sim.run()[0].outcome == Outcome.SACK
        return sacks

    assert sack_rate(95) > sack_rate(25)


def test_heavier_players_are_slower():
    assert identical_player("OL", 70).top_speed < identical_player("CB", 20).top_speed


def test_a_full_game_of_pass_plays_runs_end_to_end():
    resolver = PlayEngineResolver(seed=1)
    game = Game(
        (PassOnlyCoach(SimpleCoach(1)), PassOnlyCoach(SimpleCoach(2))),
        resolver,
        seed=1,
    ).play()
    assert game.state.phase == Phase.OVER
    plays = [e for e in game.events if e.kind == EventKind.PLAY]
    replayed = [e for e in plays if e.replay is not None]
    assert resolver.plays_run == len(replayed) > 80
    kinds = ("pass", "kneel", "spike", "two_point", "punt", "field_goal", "pat_kick")
    kinds += ("kickoff", "onside_kick", "safety_kick")
    assert all(e.play_type in kinds for e in replayed)
    # No runs were called from scrimmage.
    assert not any(e.play_type == "run" for e in plays)
    box = box_score(game.events, game.time_of_possession)
    assert [t.points for t in box] == game.state.score


def test_no_rusher_waits_next_to_the_qb_without_a_sack():
    """A defender at the QB's elbow is either blocked, sacks him, or the ball
    comes out; he never just stands there (the wide end cutting inside)."""
    lingering = 0
    for seed in range(60):
        for play in PASS_PLAYS:
            call = DEFENSE_CALLS[seed % len(DEFENSE_CALLS)]
            _, _, replay = run(play.name, call.name, seed=seed, mirror=seed % 2 == 1)
            qb = next(i for i, p in enumerate(replay.players) if p["slot"] == "QB")
            close = 0
            for f in replay.frames:
                if f.carrier != qb:
                    break
                qx, qy = f.positions[2 * qb], f.positions[2 * qb + 1]
                near = any(
                    p["team"] == 1
                    and f.bodies[i] == Body.RUNNING
                    and np.hypot(f.positions[2 * i] - qx, f.positions[2 * i + 1] - qy)
                    < 1.3
                    for i, p in enumerate(replay.players)
                )
                close = close + 1 if near else 0
                if close * DT >= 0.4:
                    lingering += 1
                    break
    assert lingering == 0


def test_tall_linemen_bat_down_more_passes(monkeypatch):
    def batted(height):
        defense = identical_lineup(DEFENSE_SLOTS)
        for slot in ("DE_L", "DT_L", "DT_R", "DE_R"):
            defense.players[slot].height = height
        rng = np.random.default_rng(3)
        n = 0
        for k in range(150):
            sim = PassPlaySim(
                PASS_PLAYS[k % len(PASS_PLAYS)],
                DEFENSE_CALLS[k % 7],
                OFFENSE,
                defense,
                25,
                rng,
            )
            result, replay = sim.run()
            if sim.ball is not None and sim.ball.batted:
                assert result.outcome == Outcome.PASS_INCOMPLETE
                assert any("Batted down" in text for _, text in replay.events)
                n += 1
        return n

    monkeypatch.setattr(PassPlaySim, "BAT_CHANCE", 0.5)
    assert batted(81) > batted(72) > 0


def test_a_qb_gets_to_his_reads_sooner_against_a_look_he_keeps_seeing():
    from src.engine.defense import DEFENSE_CALLS_BY_NAME
    from src.engine.resolver import RECOGNITION_MAX, PlayEngineResolver

    r = PlayEngineResolver(1)
    call = DEFENSE_CALLS_BY_NAME["Nickel Cover 0 overload"]
    assert r._read_ahead(1, call) == 0.0
    for _ in range(10):
        r._seen_call(1, call)
    assert r._read_ahead(1, call) == RECOGNITION_MAX
    other = DEFENSE_CALLS_BY_NAME["Nickel Cover 3"]
    assert (
        0.0
        < r._read_ahead(1, DEFENSE_CALLS_BY_NAME["Goal line Cover 0"])
        < RECOGNITION_MAX
    )
    assert r._read_ahead(1, other) == 0.0
