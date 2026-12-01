import pytest

from src.engine import fouls
from src.engine.players import identical_player
from src.engine.resolver import PlayEngineResolver
from src.game.boxscore import box_score
from src.game.calls import OffenseCall, PlayType, Tempo
from src.game.events import EventKind
from src.game.game import Game
from src.game.simple_coach import SimpleCoach
from src.game.state import ClockStatus, GameState, Phase

RATES = (
    "FALSE_START",
    "OFFSIDE",
    "DELAY_OF_GAME",
    "HOLD_PER_SECOND",
    "ILLEGAL_FORMATION",
    "ILLEGAL_SHIFT",
    "ILLEGAL_HANDS",
    "DEF_HOLD",
    "DPI",
    "OPI",
    "ROUGHING",
    "PERSONAL_FOUL",
    "GROUNDING",
)


@pytest.fixture
def only(monkeypatch):
    """Turn every foul off but the ones named."""

    def set_rates(**rates):
        for name in RATES:
            monkeypatch.setattr(fouls, name, rates.get(name, 0.0))
        for name, value in rates.items():
            monkeypatch.setattr(fouls, name, value)

    return set_rates


class _Fixed(SimpleCoach):
    def __init__(self, play_type, name=""):
        super().__init__(0)
        self.call = OffenseCall(play_type, Tempo.NORMAL, name)

    def offense_call(self, game, team):
        return self.call


def _game(play_type=PlayType.RUN, name="Inside Zone", seed=1, ball_on=40):
    game = Game((_Fixed(play_type, name), SimpleCoach(2)), PlayEngineResolver(seed))
    game.state = GameState(
        phase=Phase.SCRIMMAGE,
        possession=0,
        ball_on=ball_on,
        down=2,
        distance=8,
        clock=600.0,
        clock_status=ClockStatus.STOPPED,
        timeouts=[3, 3],
    )
    return game


def _snap(game):
    game.step()
    return [e for e in game.events if e.kind == EventKind.PLAY][-1]


def test_low_discipline_draws_more_flags():
    sloppy, clean = identical_player("OL", 70, 30), identical_player("OL", 71, 90)
    assert fouls.discipline(sloppy) > 1.0 > fouls.discipline(clean)


def test_a_false_start_kills_the_play(only):
    only(FALSE_START=1.0)
    game = _game()
    e = _snap(game)
    assert e.penalty == "False start" and e.penalty_accepted
    assert "No play." in e.text and "(#" in e.text
    assert e.replay.dead_ball and e.play_time == 0
    assert game.state.ball_on == 35 and game.state.down == 2


def test_offensive_holding_takes_the_play_back(only):
    only(HOLD_PER_SECOND=50.0)
    game = _game()
    e = _snap(game)
    assert e.penalty == "Offensive holding"
    if e.penalty_accepted:
        assert game.state.ball_on == 30 and game.state.distance == 18


def test_a_personal_foul_on_the_tackle_adds_on(only):
    only(PERSONAL_FOUL=1.0)
    for seed in range(1, 12):
        game = _game(seed=seed)
        e = _snap(game)
        if e.penalty and e.penalty_add_on:
            break
    else:
        pytest.fail("no personal foul after a run in 11 tries")
    assert e.penalty_accepted and e.penalty_yards == 15
    end = 40 + e.yards
    assert game.state.ball_on == end + min(15, (100 - end) // 2)
    assert game.state.down == 1
    team = box_score(game.events)[0]
    assert team.rushes == 1 and team.rush_yards == e.yards  # the run still counts


def test_pass_interference_is_a_spot_foul(only, monkeypatch):
    only(DPI=1.0)
    monkeypatch.setattr(fouls, "CATCH_POINT", 50.0)
    for seed in range(1, 30):
        game = _game(PlayType.PASS, "Four Verticals", seed=seed, ball_on=30)
        e = _snap(game)
        if e.penalty == "Defensive pass interference":
            break
    else:
        pytest.fail("no interference in 29 deep incompletions")
    if e.penalty_accepted:
        assert game.state.ball_on == min(30 + e.penalty_yards, 99)
        assert game.state.down == 1


def test_the_flag_shows_on_the_replay(only):
    only(HOLD_PER_SECOND=50.0)
    e = _snap(_game())
    assert any(
        text.startswith("Flag: Offensive holding") for _, text in e.replay.events
    )


def test_flags_in_a_full_game():
    game = Game((SimpleCoach(1), SimpleCoach(2)), PlayEngineResolver(3), seed=3).play()
    flagged = [e for e in game.events if e.kind == EventKind.PLAY and e.penalty]
    assert flagged
    assert all(e.replay is not None for e in flagged)
    sides = {e.penalty_team == e.team for e in flagged}
    assert sides == {True, False}  # both offense and defense get flagged
