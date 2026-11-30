from src.game.calls import OffenseCall, Outcome, PlayResult, PlayType, Tempo
from src.game.events import EventKind
from src.game.state import ClockStatus, Phase
from tests.game.helpers import scrimmage_game, snap


def kinds(game):
    return [e.kind for e in game.events]


def run(yards=3, t=6.0, oob=False):
    return PlayResult(Outcome.RUN, yards=yards, play_time=t, out_of_bounds=oob)


def test_two_minute_warning_after_a_play_that_crosses_it():
    game, res, (home, _) = scrimmage_game(quarter=4, clock=124.0)
    snap(game, res, home, run(t=6.0))
    assert game.state.clock == 118.0
    assert kinds(game) == [EventKind.PLAY, EventKind.TWO_MINUTE_WARNING]
    assert game.state.clock_status == ClockStatus.STOPPED


def test_two_minute_warning_stops_the_running_clock_before_the_snap():
    game, res, (home, _) = scrimmage_game(
        quarter=2, clock=130.0, status=ClockStatus.RUNNING
    )
    snap(game, res, home, run())
    # The clock ran to 2:00 and stopped; no snap happened.
    assert game.state.clock == 120.0
    assert kinds(game) == [EventKind.TWO_MINUTE_WARNING]
    # The next snap comes with the clock stopped: no time runs off.
    home.calls.clear()
    game.step()
    play = game.events[-1]
    assert play.kind == EventKind.PLAY and play.runoff == 0
    assert play.clock == 120.0


def test_no_two_minute_warning_in_the_first_or_third_quarter():
    for quarter in (1, 3):
        game, res, (home, _) = scrimmage_game(quarter=quarter, clock=124.0)
        snap(game, res, home, run())
        assert EventKind.TWO_MINUTE_WARNING not in kinds(game)


def test_two_minute_warning_happens_once_per_half():
    game, res, (home, _) = scrimmage_game(quarter=4, clock=124.0)
    snap(game, res, home, run(t=6.0))
    snap(game, res, home, run(t=6.0))
    assert kinds(game).count(EventKind.TWO_MINUTE_WARNING) == 1


def test_out_of_bounds_restarts_on_ready_outside_the_late_windows():
    for quarter, clock in [(1, 300.0), (2, 400.0), (3, 100.0), (4, 400.0)]:
        game, res, (home, _) = scrimmage_game(quarter=quarter, clock=clock)
        snap(game, res, home, run(oob=True))
        assert game.state.clock_status == ClockStatus.RESTART_ON_READY, quarter


def test_out_of_bounds_stops_the_clock_late_in_each_half():
    for quarter, clock in [(2, 110.0), (4, 290.0), (5, 200.0)]:
        game, res, (home, _) = scrimmage_game(quarter=quarter, clock=clock)
        snap(game, res, home, run(oob=True))
        assert game.state.clock_status == ClockStatus.STOPPED, quarter


def test_restart_on_ready_runs_less_clock_than_a_running_clock():
    game, res, (home, _) = scrimmage_game(clock=600.0)
    snap(game, res, home, run(oob=True))
    snap(game, res, home, run())
    restart = game.events[-1].runoff
    snap(game, res, home, run())
    running = game.events[-1].runoff
    assert 0 < restart < running


def test_incomplete_pass_stops_the_clock_until_the_snap():
    game, res, (home, _) = scrimmage_game(status=ClockStatus.RUNNING)
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.PASS_INCOMPLETE, play_time=4.0),
        call=OffenseCall(PlayType.PASS),
    )
    assert game.state.clock_status == ClockStatus.STOPPED
    snap(game, res, home, run())
    assert game.events[-1].runoff == 0


def test_tempo_sets_how_much_clock_runs_between_plays():
    runoffs = {}
    for tempo in Tempo:
        game, res, (home, _) = scrimmage_game(status=ClockStatus.RUNNING)
        snap(game, res, home, run(), tempo=tempo)
        runoffs[tempo] = game.events[-1].runoff
    assert runoffs[Tempo.HURRY] < runoffs[Tempo.NORMAL] < runoffs[Tempo.MILK] < 40


def test_timeout_stops_the_clock_and_costs_one():
    game, res, (home, away) = scrimmage_game(status=ClockStatus.RUNNING)
    away.timeout_next = True
    snap(game, res, home, run())
    assert game.events[0].kind == EventKind.TIMEOUT
    assert game.events[1].runoff == 0
    assert game.state.timeouts == [3, 2]


def test_kneel_downs_run_out_the_clock():
    from src.game.simple_coach import SimpleCoach
    from src.game.stub import StubResolver

    game, _, _ = scrimmage_game(
        quarter=4,
        clock=85.0,
        score=(24, 20),
        status=ClockStatus.RUNNING,
        timeouts=(1, 0),
    )
    game.state.two_minute_warning_done = True
    game.coaches = (SimpleCoach(1), SimpleCoach(2))
    game.resolver = StubResolver(3)
    game.play()
    plays = [e for e in game.events if e.kind == EventKind.PLAY]
    assert 1 <= len(plays) <= 3
    assert all(p.play_type == "kneel" for p in plays)
    assert all(p.team == 0 for p in plays)
    assert game.state.phase == Phase.OVER and game.state.winner == 0


def test_kneeling_is_not_possible_when_the_defense_can_stop_the_clock():
    from src.game.simple_coach import SimpleCoach

    game, _, _ = scrimmage_game(
        quarter=4, clock=85.0, score=(24, 20), status=ClockStatus.RUNNING
    )
    game.state.two_minute_warning_done = True
    assert not SimpleCoach().can_kneel_out(game, 0)


def test_spike_costs_a_down_and_stops_the_clock():
    game, res, (home, _) = scrimmage_game(
        quarter=4, clock=30.0, status=ClockStatus.RUNNING
    )
    game.state.two_minute_warning_done = True
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.SPIKE, play_time=1.0),
        call=OffenseCall(PlayType.SPIKE, Tempo.HURRY),
    )
    s = game.state
    assert (s.down, s.clock_status) == (2, ClockStatus.STOPPED)
    assert s.clock < 29.0


def test_clock_running_out_before_the_snap_ends_the_period():
    game, res, (home, _) = scrimmage_game(
        quarter=1, clock=20.0, status=ClockStatus.RUNNING
    )
    snap(game, res, home, run())
    assert game.state.clock == 0 and not game.events
    game.step()
    assert game.events[-1].kind == EventKind.END_OF_QUARTER
    s = game.state
    # Same possession and spot carry over into the 2nd quarter.
    assert (s.quarter, s.clock, s.possession, s.ball_on) == (2, 900.0, 0, 25)
