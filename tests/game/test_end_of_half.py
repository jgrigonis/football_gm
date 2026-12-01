"""End-of-half scenarios: AI-vs-AI games make sensible calls (the milestone's
exit bar). Each drops two coordinators into a set situation, plays it out with
the play engine over several seeds, and checks the calls."""

from src.engine.defense import DEFENSE_CALLS_BY_NAME
from src.engine.resolver import PlayEngineResolver
from src.game.ai.coordinator import Coordinator
from src.game.events import EventKind
from src.game.game import Game
from src.game.state import ClockStatus, GameState, Phase

SEEDS = range(6)


def scenario(seed, quarter, clock, ball_on, lead, down=1, distance=10, **kw):
    """Team 0 has the ball, leading by ``lead``."""
    game = Game((Coordinator(seed), Coordinator(seed + 50)), PlayEngineResolver(seed))
    s = GameState(
        phase=Phase.SCRIMMAGE,
        quarter=quarter,
        clock=clock,
        possession=0,
        ball_on=ball_on,
        down=down,
        distance=distance,
        clock_status=kw.pop("status", ClockStatus.RUNNING),
        two_minute_warning_done=clock <= 120,
    )
    s.score = [20 + max(lead, 0), 20 + max(-lead, 0)]
    for k, v in kw.items():
        setattr(s, k, v)
    game.state = s
    return game


def play_out(game):
    """Run to the end of the half or regulation; return the new events."""
    start = len(game.events)
    quarter = game.state.quarter
    while game.state.phase != Phase.OVER and game.state.quarter == quarter:
        game.step()
    return game.events[start:]


def plays(events, team=None):
    return [
        e
        for e in events
        if e.kind == EventKind.PLAY and (team is None or e.team == team)
    ]


def test_a_team_that_can_kneel_it_out_does():
    for seed in SEEDS:
        game = scenario(seed, 4, 95, 30, lead=4, timeouts=[3, 0])
        events = play_out(game)
        assert [e.play_type for e in plays(events)] == ["kneel"] * len(plays(events))
        assert game.state.phase == Phase.OVER and game.state.lead(0) == 4


def test_two_minute_drill_down_three():
    """Down 3 from his own 25 with 1:40 left: hurry, never kneel or punt
    early, stop the clock, and kick the tying field goal rather than let
    the clock run out in range."""
    stopped_clock = 0
    for seed in SEEDS:
        game = scenario(seed, 4, 100, 25, lead=-3, timeouts=[1, 3])
        events = play_out(game)
        ours = plays(events, team=0)
        # (A drive that wins it and gets the ball back may kneel.)
        assert not any(
            e.play_type == "kneel" and e.score[0] <= e.score[1] for e in ours
        )
        assert all(e.play_type != "punt" or e.down == 4 for e in ours)
        # Hurry-up: the clock barely runs between our snaps, unless we sub
        # and the officials hold the snap for the defense to match.
        prev = ""
        for e in ours:
            if e.play_type in ("run", "pass"):
                subbed = prev and e.personnel != prev
                assert e.runoff <= (19 if subbed else 13), (seed, e)
            prev = e.personnel
        stopped_clock += sum(e.play_type == "spike" for e in ours) + sum(
            e.kind == EventKind.TIMEOUT and e.team == 0 for e in events
        )
        last = ours[-1] if ours else None
        in_range = last is not None and game.field_goal_distance(last.ball_on) <= 50
        kicked = last is not None and last.play_type == "field_goal"
        lost_it = last is not None and last.turnover  # the drive ended another way
        if game.state.lead(0) < 0 and in_range and not (kicked or lost_it):
            # Ran out of time in range only if the drive's last snap came
            # with almost no clock left.
            assert last.clock <= 6, (seed, last)
    assert stopped_clock >= 3


def test_field_goal_on_the_last_snap_of_the_first_half():
    for seed in SEEDS:
        game = scenario(seed, 2, 7, 75, lead=0, down=2, status=ClockStatus.STOPPED)
        first = plays(play_out(game))[0]
        assert first.play_type == "field_goal"


def test_hail_mary_from_midfield_on_the_last_snap():
    for seed in SEEDS:
        game = scenario(seed, 2, 5, 50, lead=0, down=2, status=ClockStatus.STOPPED)
        first = plays(play_out(game))[0]
        assert first.play_type == "pass" and first.replay.play == "Hail Mary"


def test_milking_a_lead():
    runs = snaps = 0
    for seed in SEEDS:
        game = scenario(seed, 4, 300, 30, lead=7)
        start = len(game.events)
        while game.state.possession == 0 and game.state.phase == Phase.SCRIMMAGE:
            game.step()
        ours = [
            e for e in plays(game.events[start:], 0) if e.play_type in ("run", "pass")
        ]
        for e in ours:
            snaps += 1
            runs += e.play_type == "run"
            if e.runoff:
                assert e.runoff >= 38  # snapped late in the play clock
    assert runs / snaps >= 0.6


def test_a_trailing_defense_uses_its_timeouts():
    used = 0
    for seed in SEEDS:
        # Team 1 trails by 4 and is on defense with 2:40 left.
        game = scenario(seed, 4, 160, 35, lead=4, timeouts=[3, 3])
        events = play_out(game)
        used += sum(e.kind == EventKind.TIMEOUT and e.team == 1 for e in events)
    assert used >= 2 * len(SEEDS)


def test_prevent_defense_at_the_end_of_the_half():
    for seed in SEEDS:
        game = scenario(seed, 2, 20, 30, lead=0, status=ClockStatus.STOPPED)
        events = play_out(game)
        for e in plays(events, team=0):
            if e.replay is None or e.play_type != "pass":
                continue
            call = DEFENSE_CALLS_BY_NAME.get(e.replay.coverage)
            if call is not None and 100 - e.ball_on >= 35:
                assert call.pressure == "4-man rush", call
