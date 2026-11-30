import pytest

from src.game.ai.coordinator import Coordinator, GamePlan, Personality
from src.game.ai.management import conversion_chance
from src.game.calls import PlayType
from src.game.game import Game
from src.game.simple_coach import SimpleCoach
from src.game.state import ClockStatus, GameState, Phase
from src.game.stub import StubResolver


def _game(state):
    g = Game((SimpleCoach(), SimpleCoach()), StubResolver(0))
    g.state = state
    return g


def fourth(quarter, clock, ball_on, distance, lead=0):
    s = GameState(
        phase=Phase.SCRIMMAGE,
        quarter=quarter,
        clock=clock,
        ball_on=ball_on,
        down=4,
        distance=distance,
        clock_status=ClockStatus.STOPPED,
    )
    s.score = [10 + max(lead, 0), 10 + max(-lead, 0)]
    return _game(s)


def call(coach, game):
    choice = coach._fourth_down(game, 0)
    return "go" if choice is None else choice.value


CAUTIOUS = Coordinator(1, personality=Personality(aggressiveness=20))
TYPICAL = Coordinator(1)
BOLD = Coordinator(1, personality=Personality(aggressiveness=85))


def test_conversion_chance_falls_with_distance():
    assert conversion_chance(1) > 0.65 > conversion_chance(4) > conversion_chance(10)


@pytest.mark.parametrize(
    "spot, expected",
    [
        ((1, 600, 99, 1), {"go"}),  # 4th and goal at the 1
        ((1, 600, 70, 8), {"field_goal"}),  # 4th and 8 at their 30
        ((1, 600, 50, 3), {"punt"}),  # 4th and 3 at midfield
        ((4, 90, 40, 10, -7), {"go"}),  # down 7, 1:30 left: no punting
        ((4, 90, 60, 6, -4), {"go"}),  # down 4: a field goal doesn't help
    ],
)
def test_everyone_agrees_on_the_clear_calls(spot, expected):
    game = fourth(*spot)
    for coach in (CAUTIOUS, TYPICAL, BOLD):
        assert call(coach, game) in expected, coach.personality


def test_personality_decides_the_close_ones():
    own_30 = fourth(1, 600, 30, 1)  # 4th and 1 at his own 30
    assert call(CAUTIOUS, own_30) == "punt"
    assert call(BOLD, own_30) == "go"
    plan_bold = Coordinator(1, plan=GamePlan(aggressiveness=1.0))
    assert call(plan_bold, fourth(1, 600, 65, 4)) == "go"
    assert call(CAUTIOUS, fourth(1, 600, 65, 4)) == "field_goal"


def _try(quarter, clock, lead_after_td):
    s = GameState(phase=Phase.TRY, quarter=quarter, clock=clock, ball_on=98)
    s.score = [20 + max(lead_after_td, 0), 20 + max(-lead_after_td, 0)]
    return _game(s)


def test_two_point_chart_late_and_kicks_early():
    c = Coordinator(1)
    assert c.go_for_two(_try(4, 300, -2), 0)  # tie it
    assert c.go_for_two(_try(4, 300, 5), 0)  # up 7 instead of 6
    assert not c.go_for_two(_try(4, 300, 6), 0)
    assert not c.go_for_two(_try(1, 600, -2), 0)


def test_penalties_by_win_probability():
    c = Coordinator(1)
    s = GameState(phase=Phase.SCRIMMAGE, ball_on=40, down=3, distance=8)
    better = s.copy()
    better.ball_on, better.down, better.distance = 55, 1, 10
    assert c.accept_penalty(_game(s), 0, better, s)
    assert not c.accept_penalty(_game(s), 1, better, s)


def test_clock_management_sets_the_milk_window_and_timeout_discipline():
    sharp = Coordinator(1, personality=Personality(clock_management=95))
    weak = Coordinator(1, personality=Personality(clock_management=10))
    assert sharp.milk_window() > weak.milk_window()

    late = GameState(
        phase=Phase.SCRIMMAGE,
        quarter=4,
        clock=100,
        possession=1,
        clock_status=ClockStatus.RUNNING,
    )
    late.score = [10, 17]  # team 0 on defense, down 7: should stop the clock
    used = {
        name: sum(c.wants_timeout(_game(late), 0) for _ in range(200))
        for name, c in (("sharp", sharp), ("weak", weak))
    }
    assert used["sharp"] == 200 and used["weak"] < 160

    idle = GameState(
        phase=Phase.SCRIMMAGE, quarter=1, clock=500, clock_status=ClockStatus.RUNNING
    )
    wasted = {
        name: sum(c.wants_timeout(_game(idle), 0) for _ in range(2000))
        for name, c in (("sharp", sharp), ("weak", weak))
    }
    assert wasted["sharp"] == 0 and wasted["weak"] > 0
    assert TYPICAL.wants_timeout(_game(idle), 0) is False


def test_the_fourth_down_options_cover_kicks_only_in_range():
    deep = Coordinator(1).fourth_down_options(fourth(1, 600, 20, 5), 0)
    assert PlayType.FIELD_GOAL not in deep and PlayType.PUNT in deep
