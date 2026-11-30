"""A stub resolver that returns random, roughly NFL-shaped results.

It stands in for the play engine (milestone 2) and the fast engine
(milestone 8) so the shared game layer can be exercised end to end. The
numbers are only plausible, not calibrated.
"""

import math

import numpy as np

from src.game.calls import (
    DefenseCall,
    OffenseCall,
    Outcome,
    Penalty,
    PlayResult,
    PlayType,
    Side,
    Tempo,
)
from src.game.state import Phase

# (name, against, yards, pre_snap, automatic first down, relative weight)
PENALTIES = [
    ("False start", Side.OFFENSE, 5, True, False, 22),
    ("Offensive holding", Side.OFFENSE, 10, False, False, 24),
    ("Defensive offside", Side.DEFENSE, 5, True, False, 10),
    ("Defensive holding", Side.DEFENSE, 5, False, True, 9),
    ("Delay of game", Side.OFFENSE, 5, True, False, 5),
    ("Unnecessary roughness", Side.DEFENSE, 15, False, True, 7),
    ("Defensive pass interference", Side.DEFENSE, 0, False, True, 9),
    ("Roughing the passer", Side.DEFENSE, 15, False, True, 4),
    ("Intentional grounding", Side.OFFENSE, 10, False, False, 3),
]
PENALTY_RATE = 0.06


def field_goal_probability(distance: int) -> float:
    """An average kicker's make chance from ``distance`` yards, fitted to
    the play engine's kicks: a slow slide with distance, then a cliff near
    60 where an average leg runs out."""
    if distance > 66:
        return 0.0
    accuracy = min(0.99, 1.17 - 0.0075 * distance)
    leg = 1 / (1 + math.exp((distance - 59.5) / 1.2))
    return accuracy * leg


class StubResolver:
    def __init__(self, seed: int = 0, penalty_rate: float = PENALTY_RATE):
        self.rng = np.random.default_rng(seed)
        self.penalty_rate = penalty_rate

    def resolve(self, game, offense: OffenseCall, defense: DefenseCall) -> PlayResult:
        s = game.state
        t = offense.play_type
        if s.phase in (Phase.KICKOFF, Phase.SAFETY_KICK):
            return self._kick(game, t)
        if s.phase == Phase.TRY:
            p = 0.48 if t == PlayType.TWO_POINT else 0.945
            good = self.rng.random() < p
            return PlayResult(Outcome.TRY_GOOD if good else Outcome.TRY_FAILED)
        if t == PlayType.KNEEL:
            return PlayResult(Outcome.KNEEL, yards=-1, play_time=2.0)
        if t == PlayType.SPIKE:
            return PlayResult(Outcome.SPIKE, play_time=1.0)
        if t == PlayType.PUNT:
            return self._punt(s.ball_on)
        if t == PlayType.FIELD_GOAL:
            good = self.rng.random() < field_goal_probability(
                game.effective_fg_distance(s.ball_on)
            )
            outcome = Outcome.FIELD_GOAL_GOOD if good else Outcome.FIELD_GOAL_MISSED
            return PlayResult(outcome, play_time=5.0)

        result = self._run(s) if t == PlayType.RUN else self._pass(s, offense)
        if self.rng.random() < self.penalty_rate:
            result = self._with_penalty(result, s)
        return result

    # ------------------------------------------------------------------

    def _gain(self, ball_on: int, yards: float) -> int:
        return int(min(round(yards), 100 - ball_on))

    def _run(self, s) -> PlayResult:
        r = self.rng
        yards = r.normal(3.6, 3.8)
        if r.random() < 0.05:
            yards += r.integers(10, 60)
        yards = self._gain(s.ball_on, max(yards, -8))
        if r.random() < 0.006:
            return PlayResult(
                Outcome.FUMBLE_LOST,
                yards=max(yards, 0),
                play_time=round(r.uniform(3, 6), 1),
                return_yards=int(r.integers(0, 6)),
            )
        return PlayResult(
            Outcome.RUN,
            yards=yards,
            play_time=round(r.uniform(3.5, 7) + max(yards, 0) * 0.08, 1),
            out_of_bounds=bool(r.random() < 0.09),
        )

    def _pass(self, s, call: OffenseCall) -> PlayResult:
        r = self.rng
        roll = r.random()
        if roll < 0.065:
            return PlayResult(
                Outcome.SACK,
                yards=max(-int(r.integers(3, 11)), -s.ball_on),
                play_time=round(r.uniform(3, 5), 1),
            )
        if roll < 0.088:
            air = self._gain(s.ball_on, r.integers(5, 35))
            return PlayResult(
                Outcome.INTERCEPTION,
                yards=air,
                play_time=round(r.uniform(4, 8), 1),
                return_yards=int(max(0, r.normal(9, 12))),
            )
        if roll < 0.088 + 0.33:
            return PlayResult(
                Outcome.PASS_INCOMPLETE, play_time=round(r.uniform(3, 6), 1)
            )
        yards = r.gamma(1.8, 5.2) - 1
        if r.random() < 0.07:
            yards += r.integers(12, 50)
        yards = self._gain(s.ball_on, yards)
        oob_rate = 0.38 if call.tempo == Tempo.HURRY else 0.17
        return PlayResult(
            Outcome.PASS_COMPLETE,
            yards=yards,
            play_time=round(r.uniform(4, 7) + max(yards, 0) * 0.08, 1),
            out_of_bounds=bool(r.random() < oob_rate),
        )

    def _punt(self, ball_on: int) -> PlayResult:
        r = self.rng
        gross = int(np.clip(round(r.normal(47, 6)), 25, 70))
        returned = 0 if r.random() < 0.4 else int(max(-2, r.normal(9, 8)))
        if r.random() < 0.004:
            returned = 100  # house call; the layer caps it at a touchdown
        return PlayResult(
            Outcome.PUNT,
            kick_yards=gross,
            return_yards=returned,
            play_time=round(r.uniform(6, 11), 1),
        )

    def _kick(self, game, t: PlayType) -> PlayResult:
        r = self.rng
        rules = game.rules
        if t == PlayType.ONSIDE_KICK:
            spot_for_kicker = rules.kickoff_from + int(r.integers(10, 15))
            if r.random() < 0.12:
                return PlayResult(
                    Outcome.ONSIDE_RECOVERED,
                    return_spot=spot_for_kicker,
                    play_time=3.0,
                )
            return PlayResult(
                Outcome.KICK_RETURN, return_spot=100 - spot_for_kicker, play_time=3.0
            )
        roll = r.random()
        if roll < 0.22:
            return PlayResult(Outcome.KICK_TOUCHBACK)
        if roll < 0.23:
            return PlayResult(Outcome.KICK_OUT_OF_BOUNDS)
        if r.random() < 0.004:
            spot = 100
        else:
            base = 30 if t == PlayType.KICKOFF else 38
            spot = int(np.clip(round(r.normal(base, 7)), 1, 99))
        return PlayResult(
            Outcome.KICK_RETURN, return_spot=spot, play_time=round(r.uniform(5, 9), 1)
        )

    def _with_penalty(self, result: PlayResult, s) -> PlayResult:
        r = self.rng
        weights = np.array([p[5] for p in PENALTIES], dtype=float)
        name, against, yards, pre_snap, auto, _ = PENALTIES[
            r.choice(len(PENALTIES), p=weights / weights.sum())
        ]
        spot = None
        if name == "Defensive pass interference":
            spot = int(r.integers(5, 35))
            yards = spot
        penalty = Penalty(
            name=name,
            against=against,
            yards=yards,
            pre_snap=pre_snap,
            automatic_first_down=auto,
            loss_of_down=name == "Intentional grounding",
            spot=spot,
        )
        return PlayResult(
            outcome=result.outcome,
            yards=result.yards,
            play_time=0.0 if pre_snap else result.play_time,
            out_of_bounds=result.out_of_bounds,
            return_yards=result.return_yards,
            penalty=penalty,
        )
