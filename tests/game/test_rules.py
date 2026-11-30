from src.game.calls import (
    OffenseCall,
    Outcome,
    Penalty,
    PlayResult,
    PlayType,
    Side,
)
from src.game.events import EventKind
from src.game.state import ClockStatus, Phase
from tests.game.helpers import scrimmage_game, snap

PASS = OffenseCall(PlayType.PASS)


def run(yards, **kw):
    return PlayResult(Outcome.RUN, yards=yards, play_time=5.0, **kw)


def situation(game):
    s = game.state
    return (s.possession, s.ball_on, s.down, s.distance)


def test_downs_and_first_downs():
    game, res, (home, _) = scrimmage_game(ball_on=25)
    snap(game, res, home, run(4))
    assert situation(game) == (0, 29, 2, 6)
    snap(game, res, home, run(6))
    assert situation(game) == (0, 35, 1, 10)
    assert game.events[-1].first_down


def test_goal_to_go_distance():
    game, res, (home, _) = scrimmage_game(ball_on=85)
    snap(game, res, home, run(10))
    assert situation(game) == (0, 95, 1, 5)


def test_turnover_on_downs_flips_the_field():
    game, res, (home, _) = scrimmage_game(ball_on=60, down=4, distance=3)
    snap(game, res, home, run(1))
    assert situation(game) == (1, 39, 1, 10)
    assert game.state.clock_status == ClockStatus.STOPPED


def test_touchdown_try_and_kickoff():
    game, res, (home, _) = scrimmage_game(ball_on=95)
    snap(game, res, home, run(5))
    assert game.state.score == [6, 0] and game.state.phase == Phase.TRY
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.TRY_GOOD),
        call=OffenseCall(PlayType.PAT_KICK),
    )
    assert game.state.score == [7, 0]
    assert (game.state.phase, game.state.possession) == (Phase.KICKOFF, 0)


def test_two_point_try_is_worth_two():
    game, res, (home, _) = scrimmage_game(ball_on=95)
    snap(game, res, home, run(5))
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.TRY_GOOD),
        call=OffenseCall(PlayType.TWO_POINT),
    )
    assert game.state.score == [8, 0]


def test_tries_take_no_time_even_at_zero():
    game, res, (home, _) = scrimmage_game(quarter=4, clock=3.0)
    game.state.two_minute_warning_done = True
    snap(game, res, home, run(80, out_of_bounds=False))
    assert game.state.clock == 0 and game.state.phase == Phase.TRY
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.TRY_GOOD),
        call=OffenseCall(PlayType.PAT_KICK),
    )
    assert game.state.score == [7, 0]
    game.step()
    assert game.state.phase == Phase.OVER


def test_safety_scores_two_and_the_scored_on_team_kicks():
    game, res, (home, _) = scrimmage_game(ball_on=3)
    snap(game, res, home, PlayResult(Outcome.SACK, yards=-3, play_time=4.0), call=PASS)
    s = game.state
    assert s.score == [0, 2]
    assert (s.phase, s.possession, s.ball_on) == (Phase.SAFETY_KICK, 0, 20)


def test_kickoff_touchback_comes_out_to_the_35():
    game, res, (home, _) = scrimmage_game()
    game.state.phase, game.state.ball_on, game.state.down = Phase.KICKOFF, 35, 0
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.KICK_TOUCHBACK, play_time=5.0),
        call=OffenseCall(PlayType.KICKOFF),
    )
    assert situation(game) == (1, 35, 1, 10)
    assert game.state.clock == 600.0  # no time off a touchback


def test_interception_in_the_end_zone_is_a_touchback():
    game, res, (home, _) = scrimmage_game(ball_on=80)
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.INTERCEPTION, yards=25, play_time=5.0, return_yards=0),
        call=PASS,
    )
    assert situation(game) == (1, 20, 1, 10)


def test_interception_return_for_a_touchdown():
    game, res, (home, _) = scrimmage_game(ball_on=50)
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.INTERCEPTION, yards=10, play_time=9.0, return_yards=60),
        call=PASS,
    )
    assert game.state.score == [0, 6]
    assert (game.state.phase, game.state.possession) == (Phase.TRY, 1)


def test_missed_field_goal_goes_back_to_the_spot_of_the_kick():
    game, res, (home, _) = scrimmage_game(ball_on=60, down=4)
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.FIELD_GOAL_MISSED, play_time=5.0),
        call=OffenseCall(PlayType.FIELD_GOAL),
    )
    # Snapped at the opponent's 40, kicked from its 47.
    assert situation(game) == (1, 47, 1, 10)


def test_missed_short_field_goal_comes_out_to_the_20():
    game, res, (home, _) = scrimmage_game(ball_on=95, down=4, distance=5)
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.FIELD_GOAL_MISSED, play_time=5.0),
        call=OffenseCall(PlayType.FIELD_GOAL),
    )
    assert situation(game) == (1, 20, 1, 10)


def test_punt_touchback_and_return():
    game, res, (home, _) = scrimmage_game(ball_on=60, down=4)
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.PUNT, kick_yards=45, play_time=8.0),
        call=OffenseCall(PlayType.PUNT),
    )
    assert situation(game) == (1, 20, 1, 10)
    game2, res2, (home2, _) = scrimmage_game(ball_on=30, down=4)
    snap(
        game2,
        res2,
        home2,
        PlayResult(Outcome.PUNT, kick_yards=45, return_yards=10, play_time=8.0),
        call=OffenseCall(PlayType.PUNT),
    )
    assert situation(game2) == (1, 35, 1, 10)


# Penalties -------------------------------------------------------------


def foul(name, against, yards, **kw):
    return Penalty(name=name, against=against, yards=yards, **kw)


def test_false_start_replays_the_down_with_no_time_off():
    game, res, (home, _) = scrimmage_game(ball_on=40, down=2, distance=7)
    snap(
        game,
        res,
        home,
        run(5, penalty=foul("False start", Side.OFFENSE, 5, pre_snap=True)),
    )
    assert situation(game) == (0, 35, 2, 12)
    assert game.state.clock == 600.0


def test_half_the_distance_to_the_goal():
    game, res, (home, _) = scrimmage_game(ball_on=6)
    snap(game, res, home, run(2, penalty=foul("Holding", Side.OFFENSE, 10)))
    assert situation(game) == (0, 3, 1, 13)


def test_defensive_foul_with_automatic_first_down():
    game, res, (home, _) = scrimmage_game(ball_on=40, down=3, distance=8)
    snap(
        game,
        res,
        home,
        PlayResult(
            Outcome.PASS_INCOMPLETE,
            play_time=4.0,
            penalty=foul(
                "Defensive holding", Side.DEFENSE, 5, automatic_first_down=True
            ),
        ),
        call=PASS,
    )
    assert situation(game) == (0, 45, 1, 10)
    assert game.events[-1].penalty_accepted


def test_pass_interference_in_the_end_zone_goes_to_the_1():
    game, res, (home, _) = scrimmage_game(ball_on=80, down=3, distance=6)
    snap(
        game,
        res,
        home,
        PlayResult(
            Outcome.PASS_INCOMPLETE,
            play_time=4.0,
            penalty=foul("DPI", Side.DEFENSE, 25, spot=25, automatic_first_down=True),
        ),
        call=PASS,
    )
    assert situation(game) == (0, 99, 1, 1)


def test_offense_declines_a_foul_when_the_play_was_better():
    game, res, (home, _) = scrimmage_game(ball_on=30)
    snap(
        game,
        res,
        home,
        run(
            40,
            penalty=foul(
                "Defensive holding", Side.DEFENSE, 5, automatic_first_down=True
            ),
        ),
    )
    assert situation(game) == (0, 70, 1, 10)
    assert not game.events[-1].penalty_accepted


def test_defense_accepts_holding_that_wipes_out_a_touchdown():
    game, res, (home, _) = scrimmage_game(ball_on=80)
    snap(game, res, home, run(20, penalty=foul("Holding", Side.OFFENSE, 10)))
    assert game.state.score == [0, 0]
    assert situation(game) == (0, 70, 1, 20)


def test_loss_of_down_on_fourth_down_turns_it_over():
    game, res, (home, _) = scrimmage_game(ball_on=50, down=4, distance=5)
    snap(
        game,
        res,
        home,
        PlayResult(
            Outcome.PASS_INCOMPLETE,
            play_time=4.0,
            penalty=foul("Intentional grounding", Side.OFFENSE, 10, loss_of_down=True),
        ),
        call=PASS,
    )
    assert situation(game) == (1, 60, 1, 10)


def test_defensive_foul_as_time_expires_gives_an_untimed_down():
    game, res, (home, _) = scrimmage_game(quarter=2, clock=3.0, ball_on=60)
    game.state.two_minute_warning_done = True
    snap(
        game,
        res,
        home,
        PlayResult(
            Outcome.PASS_INCOMPLETE,
            play_time=5.0,
            penalty=foul("DPI", Side.DEFENSE, 20, spot=20, automatic_first_down=True),
        ),
        call=PASS,
    )
    assert game.state.clock == 0 and game.state.untimed_down
    snap(game, res, home, run(3))  # the untimed down
    assert [e.kind for e in game.events].count(EventKind.PLAY) == 2
    game.step()
    assert game.state.quarter == 3


def test_offensive_foul_as_time_expires_ends_the_half():
    game, res, (home, _) = scrimmage_game(quarter=2, clock=3.0, ball_on=60)
    game.state.two_minute_warning_done = True
    snap(game, res, home, run(3, penalty=foul("Holding", Side.OFFENSE, 10)))
    assert not game.state.untimed_down
    game.step()
    assert game.state.quarter == 3


# Halves and overtime ---------------------------------------------------


def test_halftime_resets_timeouts_and_the_opening_receiver_kicks():
    game, res, (home, _) = scrimmage_game(quarter=2, clock=0.0, timeouts=(1, 0))
    game.state.opening_kicker = 1
    game.step()
    s = game.state
    assert (s.quarter, s.clock, s.timeouts) == (3, 900.0, [3, 3])
    assert (s.phase, s.possession) == (Phase.KICKOFF, 0)


def test_tied_after_regulation_goes_to_overtime():
    game, res, (home, _) = scrimmage_game(quarter=4, clock=0.0, score=(17, 17))
    game.step()
    s = game.state
    assert (s.quarter, s.clock, s.timeouts) == (5, 600.0, [2, 2])
    assert s.phase == Phase.KICKOFF


def ot_game(clock=600.0, **kw):
    game, res, coaches = scrimmage_game(quarter=5, clock=clock, **kw)
    game.state.ot_possessions = [1, 0]  # home received the overtime kickoff
    return game, res, coaches


def test_overtime_first_possession_touchdown_does_not_end_it():
    game, res, (home, away) = ot_game(ball_on=95, score=(10, 10))
    snap(game, res, home, run(5))
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.TRY_GOOD),
        call=OffenseCall(PlayType.PAT_KICK),
    )
    assert game.state.phase == Phase.KICKOFF  # the away team still gets a turn
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.KICK_TOUCHBACK),
        call=OffenseCall(PlayType.KICKOFF),
    )
    # Away answers with only a field goal: game over.
    game.state.ball_on = 80
    snap(
        game,
        res,
        away,
        PlayResult(Outcome.FIELD_GOAL_GOOD, play_time=5.0),
        call=OffenseCall(PlayType.FIELD_GOAL),
    )
    assert game.state.phase == Phase.OVER and game.state.winner == 0


def test_overtime_matching_scores_goes_to_sudden_death():
    game, res, (home, away) = ot_game(ball_on=80, score=(10, 10))
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.FIELD_GOAL_GOOD, play_time=5.0),
        call=OffenseCall(PlayType.FIELD_GOAL),
    )
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.KICK_TOUCHBACK),
        call=OffenseCall(PlayType.KICKOFF),
    )
    game.state.ball_on = 80
    snap(
        game,
        res,
        away,
        PlayResult(Outcome.FIELD_GOAL_GOOD, play_time=5.0),
        call=OffenseCall(PlayType.FIELD_GOAL),
    )
    assert game.state.phase == Phase.KICKOFF  # 13-13, keep playing
    snap(
        game,
        res,
        away,
        PlayResult(Outcome.KICK_TOUCHBACK),
        call=OffenseCall(PlayType.KICKOFF),
    )
    game.state.ball_on = 80
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.FIELD_GOAL_GOOD, play_time=5.0),
        call=OffenseCall(PlayType.FIELD_GOAL),
    )
    assert game.state.phase == Phase.OVER and game.state.winner == 0


def test_overtime_safety_on_the_first_possession_ends_it():
    game, res, (home, _) = ot_game(ball_on=2, score=(10, 10))
    snap(game, res, home, run(-2))
    assert game.state.phase == Phase.OVER and game.state.winner == 1


def test_overtime_second_team_wins_with_a_touchdown_in_reply_to_a_field_goal():
    game, res, (home, away) = ot_game(ball_on=80, score=(10, 10))
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.FIELD_GOAL_GOOD, play_time=5.0),
        call=OffenseCall(PlayType.FIELD_GOAL),
    )
    snap(
        game,
        res,
        home,
        PlayResult(Outcome.KICK_TOUCHBACK),
        call=OffenseCall(PlayType.KICKOFF),
    )
    game.state.ball_on = 90
    snap(game, res, away, run(10))
    assert game.state.phase == Phase.TRY  # the try is still played
    snap(
        game,
        res,
        away,
        PlayResult(Outcome.TRY_FAILED),
        call=OffenseCall(PlayType.PAT_KICK),
    )
    assert game.state.phase == Phase.OVER and game.state.winner == 1


def test_overtime_can_end_in_a_tie():
    game, res, (home, _) = ot_game(clock=0.0, score=(20, 20))
    game.step()
    assert game.state.phase == Phase.OVER and game.state.winner is None


def _punt(game, resolver, coach, **kw):
    snap(
        game,
        resolver,
        coach,
        PlayResult(Outcome.PUNT, play_time=8.0, **kw),
        call=OffenseCall(PlayType.PUNT),
    )


def test_a_fair_catch_and_a_downed_punt_give_the_ball_at_the_spot():
    game, resolver, (home, _) = scrimmage_game(ball_on=30, down=4, distance=6)
    _punt(game, resolver, home, kick_yards=48, fair_catch=True)
    s = game.state
    assert (
        s.possession == 1 and s.ball_on == 22 and "fair catch" in game.events[-1].text
    )
    game, resolver, (home, _) = scrimmage_game(ball_on=50, down=4, distance=6)
    _punt(game, resolver, home, kick_yards=46, downed=True)
    assert game.state.ball_on == 4 and "downed" in game.events[-1].text


def test_a_muffed_punt_recovered_by_the_kicking_team_is_a_new_set_of_downs():
    game, resolver, (home, _) = scrimmage_game(ball_on=30, down=4, distance=6)
    _punt(game, resolver, home, kick_yards=44, kicking_team_ball=True)
    s = game.state
    assert s.possession == 0 and s.ball_on == 74 and s.down == 1


def test_a_blocked_punt():
    # Recovered by the return team behind the line, and run in.
    game, resolver, (home, _) = scrimmage_game(ball_on=20, down=4, distance=6)
    _punt(game, resolver, home, blocked=True, kick_yards=-12, return_yards=12)
    s = game.state
    assert s.score == [0, 6] and s.possession == 1
    # Recovered by the kicking team short of the line to gain: turned over.
    game, resolver, (home, _) = scrimmage_game(ball_on=40, down=4, distance=6)
    _punt(game, resolver, home, blocked=True, kick_yards=-9, kicking_team_ball=True)
    s = game.state
    assert s.possession == 1 and s.ball_on == 69


def test_a_blocked_field_goal_returned():
    game, resolver, (home, _) = scrimmage_game(ball_on=70, down=4, distance=6)
    snap(
        game,
        resolver,
        home,
        PlayResult(
            Outcome.FIELD_GOAL_MISSED,
            blocked=True,
            kick_yards=-8,
            return_yards=20,
            play_time=5.0,
        ),
        call=OffenseCall(PlayType.FIELD_GOAL),
    )
    s = game.state
    assert s.possession == 1 and s.ball_on == 100 - 62 + 20
    assert "blocked" in game.events[-1].text


def _kickoff(result, call=PlayType.KICKOFF):
    game, res, (home, _) = scrimmage_game()
    game.state.phase, game.state.ball_on, game.state.down = Phase.KICKOFF, 35, 0
    snap(game, res, home, result, call=OffenseCall(call))
    return game


def test_dynamic_kickoff_spots():
    # Landed in the zone and downed in the end zone: the 20.
    game = _kickoff(PlayResult(Outcome.KICK_TOUCHBACK, downed=True))
    assert situation(game) == (1, 20, 1, 10)
    # Short of the landing zone: the 40, like out of bounds.
    game = _kickoff(PlayResult(Outcome.KICK_SHORT, play_time=3.0))
    assert situation(game) == (1, 40, 1, 10)
    game = _kickoff(PlayResult(Outcome.KICK_OUT_OF_BOUNDS, play_time=3.0))
    assert situation(game) == (1, 40, 1, 10)


def test_a_loose_kickoff_recovered_by_the_kicking_team():
    game = _kickoff(
        PlayResult(
            Outcome.KICK_RETURN, return_spot=72, kicking_team_ball=True, play_time=6.0
        )
    )
    assert situation(game) == (0, 72, 1, 10)
    assert game.events[-1].text.startswith("Loose ball")


def test_a_failed_onside_kick():
    game = _kickoff(
        PlayResult(Outcome.KICK_RETURN, return_spot=53, play_time=3.0),
        call=PlayType.ONSIDE_KICK,
    )
    assert situation(game) == (1, 53, 1, 10)
    assert "Onside kick recovered by the receiving team" in game.events[-1].text


def test_fakes_are_runs():
    game, resolver, (home, _) = scrimmage_game(ball_on=40, down=4, distance=3)
    snap(game, resolver, home, run(7), call=OffenseCall(PlayType.PUNT))
    assert situation(game) == (0, 47, 1, 10)
    assert game.events[-1].text.startswith("Fake punt!")
    game, resolver, (home, _) = scrimmage_game(ball_on=75, down=4, distance=2)
    snap(game, resolver, home, run(1), call=OffenseCall(PlayType.FIELD_GOAL))
    assert situation(game) == (1, 24, 1, 10)
    assert game.events[-1].text.startswith("Fake field goal!")
