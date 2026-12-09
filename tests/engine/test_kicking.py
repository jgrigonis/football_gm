from dataclasses import replace

import numpy as np

from src.engine.kicking import (
    CROSSBAR,
    POST_HALF_WIDTH,
    FieldGoalSim,
    Flight,
    PuntSim,
    FG_DRAG,
    PUNT_DRAG,
)
from src.engine.players import (
    DEFENSE_SLOTS,
    OFFENSE_SLOTS,
    Lineup,
    Skill,
    identical_lineup,
)
from src.engine.resolver import PlayEngineResolver
from src.game.calls import Outcome
from src.game.events import EventKind
from src.game.game import Game
from src.game.simple_coach import SimpleCoach
from src.game.stub import field_goal_probability

OFFENSE = identical_lineup(OFFENSE_SLOTS)
DEFENSE = identical_lineup(DEFENSE_SLOTS)


def field_goal(distance, seed, kicking=OFFENSE):
    sim = FieldGoalSim(kicking, DEFENSE, 117 - distance, np.random.default_rng(seed))
    result, replay = sim.run()
    return sim, result, replay


def punt(ball_on, seed):
    sim = PuntSim(OFFENSE, DEFENSE, ball_on, np.random.default_rng(seed))
    result, replay = sim.run()
    return sim, result, replay


def make_rate(distance, n, kicking=OFFENSE):
    good = 0
    for seed in range(n):
        _, r, _ = field_goal(distance, seed, kicking)
        good += r.outcome == Outcome.FIELD_GOAL_GOOD
    return good / n


def test_a_kicked_ball_flies_and_comes_down():
    f = Flight((0, 0, 0.1), (23.0, 0.0, 20.0), 1.0, FG_DRAG)
    assert f.land_t > 3.0 and 50 < f.land[0] < 65
    peak = max(f.position(t)[2] for t in np.arange(1.0, f.land_t, 0.1))
    assert 10 < peak < 20


def test_field_goals_get_harder_with_distance():
    short, mid, long = (make_rate(d, 120) for d in (25, 45, 63))
    assert short > 0.93 > mid > 0.7 > 0.2 > long


def test_misses_come_wide_or_short_at_the_real_goalposts():
    wide = short = 0
    for seed in range(200):
        sim, r, replay = field_goal(62, seed)
        if r.outcome == Outcome.FIELD_GOAL_GOOD:
            _, y, z = sim.cross
            assert abs(y) < POST_HALF_WIDTH + 0.1 and z > CROSSBAR
            continue
        if sim.blocked:
            continue
        if sim.cross is None or sim.cross[2] < CROSSBAR:
            short += 1
        else:
            wide += 1
    assert short > wide  # a 62-yarder mostly comes up short


def test_a_better_kicker_makes_more():
    strong = identical_lineup(OFFENSE_SLOTS)
    strong.players["K"].skills[Skill.KICK_POWER] = 90
    strong.players["K"].skills[Skill.KICK_ACCURACY] = 90
    assert make_rate(56, 150, strong) > make_rate(56, 150) + 0.1


def test_the_coach_knows_the_make_curve():
    for d in (30, 45, 58):
        assert abs(make_rate(d, 150) - field_goal_probability(d)) < 0.1


def test_some_kicks_are_blocked_and_the_ball_comes_loose():
    blocked = [seed for seed in range(600) if field_goal(40, seed)[0].blocked]
    assert 0.002 < len(blocked) / 600 < 0.05
    sim, r, replay = field_goal(40, blocked[0])
    assert r.blocked and r.outcome == Outcome.FIELD_GOAL_MISSED
    assert any("Blocked" in text for _, text in replay.events)


def test_extra_points():
    good = 0
    for seed in range(200):
        sim = FieldGoalSim(
            OFFENSE, DEFENSE, 85, np.random.default_rng(seed), extra_point=True
        )
        r, _ = sim.run()
        good += r.outcome == Outcome.TRY_GOOD
    assert 0.88 < good / 200 < 0.99


def test_punts_hang_and_travel():
    hang, gross = [], []
    for seed in range(80):
        sim, r, _ = punt(25, seed)
        if sim.blocked:
            continue
        hang.append(sim.field_t - sim.kick_t)
        gross.append(min(r.kick_yards, 75))
    assert 4.2 < np.mean(hang) < 5.0
    assert 43 < np.mean(gross) < 52


def test_from_midfield_the_punter_pins_them_deep():
    inside_20 = touchbacks = 0
    n = 80
    for seed in range(n):
        sim, r, _ = punt(52, seed)
        if sim.touchback:
            touchbacks += 1
        elif 100 - (52 + r.kick_yards) + r.return_yards <= 20:
            inside_20 += 1
    assert inside_20 / n > 0.5 and touchbacks / n < 0.25


def test_every_kind_of_punt_ending_happens():
    seen = set()
    for seed in range(120):
        sim, r, replay = punt(30, seed)
        assert len(replay.frames) > 40 and len(replay.players) == 22
        if r.fair_catch:
            seen.add("fair catch")
        elif r.downed:
            seen.add("downed")
        elif sim.touchback:
            seen.add("touchback")
        elif r.return_yards:
            seen.add("return")
    assert seen >= {"fair catch", "return", "downed"}


def test_a_fair_catch_stays_in_the_returners_hands():
    # The replay ends with the ball held, not left in the air to drop.
    caught = 0
    for seed in range(120):
        sim, r, replay = punt(30, seed)
        if not r.fair_catch:
            continue
        caught += 1
        last = replay.frames[-1]
        assert last.carrier == sim.returner
        assert last.ball[2] > 0.5
    assert caught


def test_a_returned_punt_is_an_ordinary_carry():
    for seed in range(60):
        sim, r, replay = punt(30, seed)
        if sim.carrier != sim.returner or sim.fumble or sim.end_reason == "touchdown":
            continue
        assert sim.end_reason in ("tackle", "out of bounds")
        end = sim.pos[sim.returner][0]
        assert r.return_yards == round(sim.catch_x - end)
        return
    raise AssertionError("no returns")


def test_kicks_in_a_game_run_in_the_play_engine():
    game = Game((SimpleCoach(1), SimpleCoach(2)), PlayEngineResolver(5), seed=5).play()
    kinds = {
        e.play_type
        for e in game.events
        if e.kind == EventKind.PLAY and e.replay is not None
    }
    assert {"punt", "pat_kick"} <= kinds


def _rate_in(distance, conditions, n=120):
    good = 0
    for seed in range(n):
        sim = FieldGoalSim(
            OFFENSE, DEFENSE, 117 - distance, np.random.default_rng(seed)
        )
        sim.conditions = conditions
        r, _ = sim.run()
        good += r.outcome == Outcome.FIELD_GOAL_GOOD
    return good / n


def test_wind_and_cold_change_a_kickers_range():
    from src.engine.conditions import MPH, PlayConditions

    wind = 15 * MPH * 0.6
    calm = _rate_in(54, PlayConditions())
    behind = _rate_in(54, PlayConditions(wind=(wind, 0.0)))
    facing = _rate_in(54, PlayConditions(wind=(-wind, 0.0)))
    cold = _rate_in(54, PlayConditions(temperature=10))
    assert facing < calm - 0.12 and behind >= calm - 0.03
    assert cold < calm
    # A crosswind is played, mostly: still makes most of the short ones.
    across = _rate_in(35, PlayConditions(wind=(0.0, wind)))
    assert across > 0.8


def test_the_wind_carries_a_punt():
    def carry(wind):
        v = 33.0
        f = Flight((0, 0, 1.0), (v * 0.545, 0.0, v * 0.839), 0.0, PUNT_DRAG, wind=wind)
        return f.land[0], f.land[1]

    calm, behind, facing = carry((0.0, 0.0)), carry((4.0, 0.0)), carry((-4.0, 0.0))
    assert behind[0] > calm[0] + 3 and facing[0] < calm[0] - 3
    assert carry((0.0, 4.0))[1] > 2  # a crosswind drifts it


def test_the_return_team_stays_clear_of_a_punt_let_go():
    """Nobody on the return team gets near enough to touch it; now and then
    a bounce comes at one of them."""
    seen = close = 0
    for seed in range(100):
        sim, r, replay = punt(55, seed)
        texts = [text for _, text in sim.events]
        if "Let it bounce" not in texts or sim.blocked or sim.muffed:
            continue
        let_go = next(t for t, text in sim.events if text == "Let it bounce")
        seen += 1
        nearest = 99.0
        for f in replay.frames:
            if f.t < let_go + 0.8:
                continue  # time to react
            bx, by, _ = f.ball
            for i in sim.unit(1):
                if i != sim.returner:
                    x, y = f.positions[2 * i], f.positions[2 * i + 1]
                    nearest = min(nearest, float(np.hypot(x - bx, y - by)))
        assert nearest > 0.8, seed
        close += nearest < 1.5
    assert seen >= 20 and close <= seen * 0.15


def test_the_punter_has_the_ball_in_his_hands_until_he_kicks():
    sim, r, replay = punt(30, 1)
    kick = next(t for t, text in sim.events if text == "Punt away")
    p = sim.punter
    for f in replay.frames:
        if 0.8 <= f.t < kick:
            x = f.positions[2 * p]
            assert 0.3 < f.ball[0] - x < 0.7  # just in front of him


def test_kicker_approaches_from_his_side_of_the_holder():
    """Right-footed (unmirrored) the kicker comes from the left and the holder
    kneels on the right; mirrored (left-footed) it's the other way round. The
    kicker never crosses to the holder's side of the spot."""
    for mirror in (False, True):
        side = 1.0 if mirror else -1.0
        for seed in range(10):
            sim = FieldGoalSim(
                OFFENSE, DEFENSE, 85, np.random.default_rng(seed), mirror=mirror
            )
            _, replay = sim.run()
            k, h = sim.kicker, sim.holder
            for f in replay.frames:
                if f.t > sim.kick_t:
                    break
                assert f.positions[2 * k + 1] * side > 0.1
                if f.t > 0.5:
                    assert f.positions[2 * h + 1] * side < 0


def test_unit_lines_up_for_the_kickers_foot():
    """Left unset, the field goal unit follows the kicker: a right-footer
    comes from the left of the spot, a left-footer from the right."""
    lefty = dict(OFFENSE.players)
    lefty["K"] = replace(lefty["K"], left_footed=True)
    for lineup, side in ((OFFENSE, -1.0), (Lineup(lefty), 1.0)):
        for seed in range(3):
            sim = FieldGoalSim(lineup, DEFENSE, 85, np.random.default_rng(seed))
            assert sim.kick_side == side
            assert sim.pos[sim.kicker][1] * side > 1.0
