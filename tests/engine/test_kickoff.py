import numpy as np

from src.engine.kicking import FieldGoalSim, PuntSim
from src.engine.kickoff import KickoffSim, free_kick_lineup
from src.engine.players import DEFENSE_SLOTS, OFFENSE_SLOTS, identical_lineup
from src.engine.resolver import PlayEngineResolver
from src.game.calls import FAKE_PUNT, OffenseCall, Outcome, PlayType
from src.game.events import EventKind
from src.game.game import Game
from src.game.simple_coach import SimpleCoach
from src.game.state import Phase

OFFENSE = identical_lineup(OFFENSE_SLOTS)
DEFENSE = identical_lineup(DEFENSE_SLOTS)
TEAM = free_kick_lineup(OFFENSE, DEFENSE)


def kick(seed, kind="kickoff", ball_on=35):
    sim = KickoffSim(TEAM, TEAM, ball_on, np.random.default_rng(seed), kind=kind)
    result, replay = sim.run()
    return sim, result, replay


def test_dynamic_kickoffs_are_mostly_returned_from_inside_the_10():
    returned, touchbacks, spots, catches = 0, 0, [], []
    n = 150
    for seed in range(n):
        sim, r, replay = kick(seed)
        assert len(replay.players) == 22
        if r.outcome == Outcome.KICK_TOUCHBACK:
            touchbacks += 1
        elif r.outcome == Outcome.KICK_RETURN and not r.kicking_team_ball:
            returned += 1
            spots.append(r.return_spot)
            catches.append(sim.goal_x - sim.catch_x)
    assert 0.65 < returned / n < 0.92 and 0.08 < touchbacks / n < 0.3
    assert 22 < np.mean(spots) < 30
    assert np.mean(catches) < 8
    assert sum(s >= 100 for s in spots) <= 3


def test_nobody_moves_before_the_ball_comes_down():
    seed = next(s for s in range(50) if kick(s)[1].outcome == Outcome.KICK_RETURN)
    sim, r, replay = kick(seed)
    caught = next(t for t, e in sim.events if e.startswith(("Fielded", "It's down")))
    first = replay.frames[0].positions
    for f in replay.frames:
        if f.t >= caught - 0.05:
            break
        for i in range(22):
            if i == sim.kicker or i in sim.returners:
                continue
            assert abs(f.positions[2 * i] - first[2 * i]) < 0.01


def test_a_knee_in_the_end_zone():
    # Caught on the fly and downed: a touchback to the 35. Landed in the zone
    # and rolled in, then downed: out to the 20 (downed=True).
    fly = rolled = 0
    for seed in range(300):
        sim, r, _ = kick(seed)
        if r.outcome != Outcome.KICK_TOUCHBACK:
            continue
        assert r.downed == sim.downed_in_end_zone
        if any(e == "Downed in the end zone" for _, e in sim.events):
            fly += not r.downed
            rolled += r.downed
    assert fly > 10 and rolled <= fly


def test_onside_kicks_are_long_shots():
    rec = 0
    for seed in range(200):
        sim, r, _ = kick(seed, "onside")
        if r.outcome == Outcome.ONSIDE_RECOVERED:
            rec += 1
            assert sim.dead_spot >= 10  # it had to go ten yards
            assert r.return_spot == round(35 + sim.dead_spot)
        else:
            assert r.outcome == Outcome.KICK_RETURN and r.return_spot > 40
    assert 0.03 < rec / 200 < 0.2


def test_safety_kicks_are_punted_and_returned():
    spots = []
    for seed in range(60):
        sim, r, _ = kick(seed, "safety", ball_on=20)
        if r.outcome == Outcome.KICK_RETURN and not r.kicking_team_ball:
            spots.append(r.return_spot)
    assert 25 < np.mean(spots) < 42


def test_fake_punts_and_field_goals_run_from_the_kicking_formation():
    gains = []
    for seed in range(40):
        sim = PuntSim(OFFENSE, DEFENSE, 40, np.random.default_rng(seed), fake=True)
        r, replay = sim.run()
        assert r.outcome in (Outcome.RUN, Outcome.FUMBLE_LOST)
        assert sim.slots[sim.carrier] == "FB"
        gains.append(r.yards)
    assert 0.4 < np.mean(np.array(gains) >= 4) < 0.95
    sim = FieldGoalSim(OFFENSE, DEFENSE, 70, np.random.default_rng(0), fake=True)
    r, _ = sim.run()
    assert r.outcome in (Outcome.RUN, Outcome.FUMBLE_LOST)
    assert sim.slots[sim.carrier] == "P"  # the holder


def test_free_kicks_in_a_game_run_in_the_play_engine():
    game = Game((SimpleCoach(1), SimpleCoach(2)), PlayEngineResolver(5), seed=5).play()
    kicks = [
        e for e in game.events if e.kind == EventKind.PLAY and e.play_type == "kickoff"
    ]
    assert kicks and all(e.replay is not None for e in kicks)


def test_the_resolver_runs_a_called_fake():
    game = Game((SimpleCoach(1), SimpleCoach(2)), PlayEngineResolver(5), seed=5)
    s = game.state
    s.phase, s.possession, s.ball_on, s.down, s.distance = Phase.SCRIMMAGE, 0, 40, 4, 3
    r = game.resolver.resolve(
        game, OffenseCall(PlayType.PUNT, play_name=FAKE_PUNT), None
    )
    assert r.outcome in (Outcome.RUN, Outcome.FUMBLE_LOST)
