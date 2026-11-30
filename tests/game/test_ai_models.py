import pytest

from src.game.ai.fit import fit_wp, next_score_rows
from src.game.ai.models import (
    TRY_KICK_VALUE,
    expected_points,
    scrimmage_ep,
    win_probability,
)
from src.game.state import GameState, Phase


def test_expected_points_follow_field_position_down_and_distance():
    by_spot = [scrimmage_ep(b, 1, 10) for b in (5, 25, 50, 75, 90)]
    assert by_spot == sorted(by_spot)
    assert scrimmage_ep(5, 1, 10) < 0.5  # backed up: the other team scores next
    assert 4.0 < scrimmage_ep(95, 1, 5) < 7.0
    assert scrimmage_ep(50, 1, 10) > scrimmage_ep(50, 3, 10) > scrimmage_ep(50, 4, 10)
    assert scrimmage_ep(50, 3, 2) > scrimmage_ep(50, 3, 12)


def test_tries_and_kickoffs_have_values():
    assert expected_points(GameState(phase=Phase.TRY)) == TRY_KICK_VALUE
    assert expected_points(GameState(phase=Phase.KICKOFF)) < 0


def test_win_probability_is_symmetric_and_sensible():
    start = GameState(phase=Phase.KICKOFF)
    assert win_probability(start, 0) + win_probability(start, 1) == pytest.approx(1)
    assert 0.4 < win_probability(start, 0) < 0.6
    late = GameState(
        phase=Phase.SCRIMMAGE, quarter=4, clock=60, possession=0, ball_on=40
    )
    late.score = [24, 17]
    assert win_probability(late, 0) > 0.95
    early = late.copy()
    early.quarter, early.clock = 1, 600
    assert 0.5 < win_probability(early, 0) < win_probability(late, 0)


def test_win_probability_at_the_final_whistle():
    over = GameState(phase=Phase.OVER)
    over.score = [20, 17]
    assert win_probability(over, 0) == 1 and win_probability(over, 1) == 0


def _row(q, phase, team, ball_on, down, s0, s1):
    return (q, 600.0, phase.value, team, ball_on, down, 10, s0, s1, 3, 3)


def test_next_score_counts_the_try_and_stops_at_the_half():
    rows = [
        _row(1, Phase.SCRIMMAGE, 0, 60, 1, 0, 0),
        _row(1, Phase.TRY, 0, 98, 0, 6, 0),  # touchdown
        _row(2, Phase.SCRIMMAGE, 1, 30, 1, 7, 0),
        _row(3, Phase.SCRIMMAGE, 1, 50, 1, 7, 0),  # half over: no score
        _row(3, Phase.SCRIMMAGE, 0, 20, 1, 7, 0),
    ]
    out = next_score_rows(rows, [7, 3])
    assert out[0][3] == pytest.approx(6 + TRY_KICK_VALUE)
    assert out[1][3] == 0  # team 1's drive in the 2nd quarter: nothing scored
    assert out[2][3] == 3  # team 1 kicks a field goal later in the half
    assert out[3][3] == -3


def test_logistic_fit_recovers_a_known_slope():
    import numpy as np

    rng = np.random.default_rng(0)
    xs = rng.normal(0, 3, 4000)
    samples = [
        ([x, 0.0, 0.0], float(rng.random() < 1 / (1 + np.exp(-0.5 * x)))) for x in xs
    ]
    w = fit_wp(samples)
    assert w[0] == pytest.approx(0.5, abs=0.06)
