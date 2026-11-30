import pytest

from src.game.boxscore import box_score, format_box_score
from src.game.events import EventKind, play_by_play
from src.game.game import Game
from src.game.simple_coach import SimpleCoach
from src.game.state import Phase
from src.game.stub import StubResolver


def make_game(i: int) -> Game:
    return Game(
        (SimpleCoach(4 * i + 1), SimpleCoach(4 * i + 2)),
        StubResolver(4 * i + 3),
        seed=i,
        abbrevs=("HOM", "AWY"),
    )


def check_game(game: Game) -> None:
    game.play()  # check_invariants runs after every step
    s = game.state
    assert s.phase == Phase.OVER
    totals = [0, 0]
    for e in game.events:
        for team, pts in e.points.items():
            totals[team] += pts
    assert totals == s.score
    box = box_score(game.events, game.time_of_possession)
    assert [t.points for t in box] == s.score
    played = sum(game.time_of_possession)
    regulation = 4 * game.rules.quarter_seconds
    assert played <= regulation + game.rules.overtime_seconds + 1e-6
    if s.quarter == 4:
        assert played == pytest.approx(regulation, abs=1e-6)
        assert s.winner is not None


def test_a_game_is_deterministic_for_a_seed():
    a = [e.text for e in make_game(7).play().events]
    b = [e.text for e in make_game(7).play().events]
    assert a == b


def test_play_by_play_and_box_score_render():
    game = make_game(3).play()
    lines = play_by_play(game.events, game.abbrevs)
    assert lines[0].startswith("Q1 15:00")
    assert "Final:" in lines[-1]
    text = format_box_score(
        box_score(game.events, game.time_of_possession), game.abbrevs
    )
    assert "First downs" in text and "HOM" in text


def test_500_stub_games_follow_the_rules():
    for i in range(500):
        check_game(make_game(i))


@pytest.mark.slow
def test_10000_stub_games_follow_the_rules():
    events = {EventKind.TWO_MINUTE_WARNING: 0}
    for i in range(10_000):
        game = make_game(i)
        check_game(game)
        events[EventKind.TWO_MINUTE_WARNING] += sum(
            e.kind == EventKind.TWO_MINUTE_WARNING for e in game.events
        )
    assert events[EventKind.TWO_MINUTE_WARNING] >= 19_000
