import numpy as np

from src.engine.conditions import MPH
from src.game.state import Phase
from src.game.weather import (
    CLIMATES,
    INDOORS,
    STADIUMS,
    Roof,
    Sky,
    Stadium,
    Weather,
    game_day_weather,
    sample_game_weather,
)
from tests.game.helpers import scrimmage_game

WINDY = Weather(temperature=40, wind=20, wind_toward=0, sky=Sky.CLEAR)


def test_a_dome_has_no_weather():
    dome = Stadium("Dome", "great lakes", Roof.DOME)
    for seed in range(20):
        assert game_day_weather(dome, 12, np.random.default_rng(seed)) == INDOORS
    c = INDOORS.conditions(1)
    assert c.wind == (0.0, 0.0) and c.wet == 0 and c.snow == 0


def test_snow_only_when_it_is_cold_and_retractable_roofs_close():
    lakes = Stadium("Lakes", "great lakes")
    roof = Stadium("Roof", "great lakes", Roof.RETRACTABLE)
    for seed in range(300):
        w = game_day_weather(lakes, 12, np.random.default_rng(seed))
        if w.sky == Sky.SNOW:
            assert w.temperature <= 33
        r = game_day_weather(roof, 12, np.random.default_rng(seed))
        assert r.indoors or (r.sky == Sky.CLEAR and 50 <= r.temperature <= 85)
    january = [game_day_weather(lakes, 1, np.random.default_rng(s)) for s in range(200)]
    september = [
        game_day_weather(lakes, 9, np.random.default_rng(s)) for s in range(200)
    ]
    assert (
        np.mean([w.temperature for w in january])
        < np.mean([w.temperature for w in september]) - 25
    )
    assert set(CLIMATES) >= {s.climate for s in STADIUMS}


def test_the_wind_changes_ends_with_the_quarters():
    game, _, _ = scrimmage_game()
    game.weather = WINDY
    assert game.conditions().wind[0] > 2  # home team, 1st quarter: at its back
    game.state.possession = 1
    assert game.conditions().wind[0] < -2
    game.state.quarter = 2
    assert game.conditions().wind[0] > 2
    assert abs(game.conditions().wind[0]) == WINDY.wind * MPH * 0.6


def test_coaches_judge_range_with_the_wind():
    game, _, _ = scrimmage_game(ball_on=65)
    game.weather = WINDY
    with_it = game.effective_fg_distance(65)
    game.state.possession = 1
    into_it = game.effective_fg_distance(65)
    assert with_it < game.field_goal_distance(65) < into_it


def test_every_snap_carries_its_weather_on_the_replay():
    from src.engine.resolver import PlayEngineResolver
    from src.game.calls import DefenseCall, OffenseCall, PlayType
    from src.game.game import Game
    from src.game.simple_coach import SimpleCoach

    snowy = Weather(temperature=25, wind=10, sky=Sky.SNOW, intensity=0.8)
    game = Game((SimpleCoach(1), SimpleCoach(2)), PlayEngineResolver(1), seed=1)
    game.weather = snowy
    s = game.state
    s.phase, s.possession, s.ball_on, s.down, s.distance = Phase.SCRIMMAGE, 0, 30, 1, 10
    r = game.resolver.resolve(game, OffenseCall(PlayType.RUN), DefenseCall())
    c = r.replay.conditions
    assert c["snow"] == 0.8 and c["wet"] == 0.8 and c["temperature"] == 25


def test_calibration_weather_is_a_mix():
    kinds = {sample_game_weather(seed)[2].sky for seed in range(60)}
    assert {Sky.INDOORS, Sky.CLEAR} <= kinds and kinds & {Sky.RAIN, Sky.SNOW}
