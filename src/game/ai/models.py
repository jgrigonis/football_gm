"""Expected points and win probability.

Both are small fitted models, like the baseball sim's run expectancy and
win expectancy tables. ``python -m src.game.ai.fit`` sims a league with
the play engine and refits them into ``data/models.json``.

- Expected points: the net points of the next score in the half for the
  team with the ball, from down, distance and field position.
- Win probability: a logistic model of the point-adjusted lead (score
  margin plus the value of the position) against time left and timeouts.
"""

import json
import math
from functools import cache
from pathlib import Path

from src.game.state import GameState, Phase

MODEL_FILE = Path(__file__).parent / "data" / "models.json"
REGULATION = 3600.0
TRY_KICK_VALUE = 0.95  # an extra point
KICKOFF_START = 30  # where a receiving team usually starts


def ep_features(ball_on: int, down: int, distance: int) -> list[float]:
    x = ball_on / 100.0
    goal_to_go = 1.0 if distance >= 100 - ball_on else 0.0
    ld = math.log(max(distance, 1))
    return [
        1.0,
        x,
        x * x,
        x * x * x,
        float(down == 2),
        float(down == 3),
        float(down == 4),
        ld,
        ld * (down - 1),
        goal_to_go,
    ]


def seconds_left(state: GameState) -> float:
    """Game seconds left in regulation (overtime counts as its own clock)."""
    if state.quarter >= 5:
        return state.clock
    return (4 - state.quarter) * 900.0 + state.clock


def half_seconds_left(state: GameState) -> float:
    if state.quarter >= 5:
        return state.clock
    return (2 - (state.quarter - 1) % 2 - 1) * 900.0 + state.clock


def wp_features(margin: float, secs: float, timeouts_edge: int) -> list[float]:
    """``margin`` is the point-adjusted lead for the team being scored."""
    t = max(secs, 0.0) / REGULATION
    return [
        margin,
        margin / math.sqrt(t + 0.01),
        timeouts_edge * (1 - t),
    ]


@cache
def _model() -> dict:
    return json.loads(MODEL_FILE.read_text())


def scrimmage_ep(ball_on: int, down: int, distance: int) -> float:
    coef = _model()["expected_points"]
    return sum(c * f for c, f in zip(coef, ep_features(ball_on, down, distance)))


def expected_points(state: GameState) -> float:
    """Value of the position, in points, for the team with the ball (on a
    kickoff, the kicking team)."""
    if state.phase == Phase.TRY:
        return TRY_KICK_VALUE
    if state.phase in (Phase.KICKOFF, Phase.SAFETY_KICK):
        return -scrimmage_ep(KICKOFF_START, 1, 10)
    if state.phase == Phase.OVER:
        return 0.0
    return scrimmage_ep(state.ball_on, state.down, max(state.distance, 1))


def win_probability(state: GameState, team: int) -> float:
    """Chance ``team`` wins from here (a tie counts as half)."""
    if state.phase == Phase.OVER:
        lead = state.lead(team)
        return 1.0 if lead > 0 else 0.0 if lead < 0 else 0.5
    sign = 1 if state.possession == team else -1
    margin = state.lead(team) + sign * expected_points(state)
    edge = state.timeouts[team] - state.timeouts[1 - team]
    secs = seconds_left(state)
    if state.quarter >= 5:
        secs = min(secs, 300.0)  # overtime plays like a short fourth quarter
    coef = _model()["win_probability"]
    z = sum(c * f for c, f in zip(coef, wp_features(margin, secs, edge)))
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))
