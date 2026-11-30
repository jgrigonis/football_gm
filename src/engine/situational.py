"""Clock plays: the kneel-down and the spike.

Both are short snaps with nothing to contest, but they go through the play
engine anyway so every snap from scrimmage has a replay.
"""

import numpy as np

from src.engine.defense import DefenseCall
from src.engine.engine import DT, OFFENSE, Ball, PassPlaySim
from src.engine.players import Lineup
from src.engine.plays import KNEEL_FORMATION, SPIKE_FORMATION, PassPlay
from src.engine.replay import Body
from src.game.calls import Outcome, PlayResult

KNEEL = PassPlay(
    "Kneel",
    KNEEL_FORMATION,
    routes={},
    reads=[],
    group="situational",
    protect=("FB", "H", "Y", "Y2"),
)
SPIKE = PassPlay(
    "Spike",
    SPIKE_FORMATION,
    routes={},
    reads=[],
    group="situational",
    protect=("Y", "Y2", "RB"),
)
DOWN_AT = 0.7  # the QB is on a knee, or the ball is in the turf, by now


class ClockPlaySim(PassPlaySim):
    """A kneel-down or a spike. Build it, call run(), read result and replay."""

    blunders = False  # nothing to blow

    def __init__(
        self,
        kind: str,
        call: DefenseCall,
        offense: Lineup,
        defense: Lineup,
        ball_on: int,
        rng: np.random.Generator,
        mirror: bool = False,
    ):
        if kind not in ("kneel", "spike"):
            raise ValueError(kind)
        self.kind = kind
        play = KNEEL if kind == "kneel" else SPIKE
        super().__init__(play, call, offense, defense, ball_on, rng, mirror)

    def decide(self, i: int) -> tuple[np.ndarray, float]:
        here = self.pos[i]
        if self.body[i] == Body.DOWN:
            return here, 0.0
        if i == self.qb:
            back = 0.6 if self.kind == "kneel" else 0.3
            return np.array([self.history[0][i][0] - back, 0.0]), 0.5
        if self.team[i] == OFFENSE:
            return here + np.array([0.2, 0.0]), 0.3  # a token push
        # Nobody contests a kneel or a spike: the line fires out, the rest
        # watch.
        return here + np.array([-0.3, 0.0]), 0.25

    def contests(self) -> None:
        if self.t < DOWN_AT:
            return
        qb = self.qb
        if self.kind == "kneel":
            self.body[qb] = Body.DOWN
            self.event("QB takes a knee")
        else:
            start = self.pos[qb].copy()
            self.ball = Ball(
                start=start,
                end=start + np.array([1.2, 0.0]),
                launch_t=self.t,
                arrive_t=self.t + 0.15,
                target=-1,
                throwaway=True,
                end_z=0.1,
            )
            self.carrier = -1
            self.event("Spiked")
            # Let the ball reach the turf on the replay.
            for _ in range(round(0.15 / DT)):
                self.t = round(self.t + DT, 3)
                self.history.append(self.pos.copy())
                self.phase = "air"
                self._record()
        self.phase = "dead"
        self.end_reason = self.kind

    def _result(self) -> PlayResult:
        self.replay.events = self.events
        if self.kind == "kneel":
            result = PlayResult(
                Outcome.KNEEL,
                yards=max(-1, -self.ball_on),
                play_time=round(self.t, 1),
                replay=self.replay,
            )
        else:
            result = PlayResult(
                Outcome.SPIKE, play_time=round(self.t, 1), replay=self.replay
            )
        self.replay.summary = f"{result.outcome.value}, {result.yards} yards"
        return result
