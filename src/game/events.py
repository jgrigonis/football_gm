"""The event log. Play-by-play text and every stat are derived from it."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class EventKind(StrEnum):
    COIN_TOSS = "coin_toss"
    PLAY = "play"
    TIMEOUT = "timeout"
    TWO_MINUTE_WARNING = "two_minute_warning"
    END_OF_QUARTER = "end_of_quarter"
    GAME_OVER = "game_over"


@dataclass
class Event:
    kind: EventKind
    quarter: int
    clock: float
    team: int | None = None  # the offense, the kicking team, or who called it
    text: str = ""
    # Situation at the snap (plays only).
    down: int = 0
    distance: int = 0
    ball_on: int = 0
    play_type: str = ""
    outcome: str = ""
    yards: int = 0
    # Kicks: from the line to where the punt was caught, downed or recovered,
    # and how far it came back. ``blocked`` is any blocked kick.
    kick_yards: int = 0
    return_yards: int = 0
    blocked: bool = False
    fair_catch: bool = False
    downed: bool = False
    play_time: float = 0.0
    # Time that ran off between the previous play and this snap.
    runoff: float = 0.0
    first_down: bool = False
    turnover: bool = False
    points: dict[int, int] = field(default_factory=dict)
    penalty: str = ""
    penalty_team: int | None = None
    penalty_yards: int = 0
    penalty_accepted: bool = False
    penalty_add_on: bool = False  # enforced after the play, which still counts
    # Snaps from scrimmage in the play engine: the offense's personnel
    # (RBs then TEs) and the defense's front.
    personnel: str = ""
    front: str = ""
    # The two calls by name (the offense's play, the defense's call), as
    # both staffs see them on film after the snap; empty when none was named.
    play: str = ""
    call: str = ""
    # Its pre-snap motion: the set motion and the man in motion at the snap.
    set_motion: str = ""
    snap_motion: str = ""
    injuries: list = field(default_factory=list)  # Injury.to_dict() of anyone hurt
    # Score after the event.
    score: tuple[int, int] = (0, 0)
    # The play engine's replay of this play, when it ran one.
    replay: Any = field(default=None, compare=False, repr=False)


def clock_text(seconds: float) -> str:
    if 0 < seconds < 10:
        return f"0:0{seconds:.1f}"
    whole = int(round(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def spot_text(ball_on: int, team: int, abbrevs: tuple[str, str]) -> str:
    """A yard line as a broadcast says it, e.g. 'KC 25' or 'BUF 40' or '50'."""
    if ball_on == 50:
        return "50"
    if ball_on < 50:
        return f"{abbrevs[team]} {ball_on}"
    return f"{abbrevs[1 - team]} {100 - ball_on}"


def quarter_text(quarter: int) -> str:
    return "OT" if quarter >= 5 else f"Q{quarter}"


def play_by_play(events: list[Event], abbrevs: tuple[str, str]) -> list[str]:
    lines = []
    for e in events:
        stamp = f"{quarter_text(e.quarter)} {clock_text(e.clock)}"
        if e.kind == EventKind.PLAY and e.down:
            situation = (
                f"{e.down}-{e.distance} "
                f"{spot_text(e.ball_on, e.team, abbrevs)} ({abbrevs[e.team]})"
            )
            lines.append(f"{stamp}  {situation}  {e.text}")
        else:
            lines.append(f"{stamp}  {e.text}")
    return lines
