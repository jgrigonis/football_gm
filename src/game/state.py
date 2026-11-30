"""The game state the shared layer owns."""

from dataclasses import dataclass, field
from enum import StrEnum


class Phase(StrEnum):
    KICKOFF = "kickoff"
    SAFETY_KICK = "safety_kick"
    SCRIMMAGE = "scrimmage"
    TRY = "try"
    OVER = "over"


class ClockStatus(StrEnum):
    RUNNING = "running"
    # Stopped, but starts again on the referee's ready-for-play signal.
    RESTART_ON_READY = "restart_on_ready"
    # Stopped until the next snap.
    STOPPED = "stopped"


@dataclass
class GameState:
    """Everything the rules need. Teams are 0 (home) and 1 (away).

    ``possession`` is the team with the ball, or the kicking team on a kickoff.
    ``ball_on`` is yards from that team's own goal line, so 25 is its own 25
    and 75 is the opponent's 25.
    """

    quarter: int = 1
    clock: float = 900.0
    clock_status: ClockStatus = ClockStatus.STOPPED
    phase: Phase = Phase.KICKOFF
    possession: int = 0
    ball_on: int = 35
    down: int = 1
    distance: int = 10
    score: list[int] = field(default_factory=lambda: [0, 0])
    timeouts: list[int] = field(default_factory=lambda: [3, 3])
    two_minute_warning_done: bool = False
    opening_kicker: int = 0
    # Overtime: possessions each team has started.
    ot_possessions: list[int] = field(default_factory=lambda: [0, 0])
    # Set when a period's clock hit zero on a play with an accepted defensive
    # foul, which earns one more untimed down.
    untimed_down: bool = False
    winner: int | None = None
    play_number: int = 0

    @property
    def defense(self) -> int:
        return 1 - self.possession

    @property
    def half(self) -> int:
        return 1 if self.quarter <= 2 else 2

    @property
    def in_overtime(self) -> bool:
        return self.quarter >= 5

    @property
    def yards_to_goal(self) -> int:
        return 100 - self.ball_on

    def lead(self, team: int) -> int:
        """Points ``team`` is ahead by (negative when behind)."""
        return self.score[team] - self.score[1 - team]

    def copy(self) -> GameState:
        new = GameState(**self.__dict__)
        new.score = list(self.score)
        new.timeouts = list(self.timeouts)
        new.ot_possessions = list(self.ot_possessions)
        return new
