"""What goes into a snap (two play calls) and what comes out (one result).

Both engines speak this contract: the play engine and the fast engine each take
the two calls and return a PlayResult, and the shared game layer applies it.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class PlayType(StrEnum):
    RUN = "run"
    PASS = "pass"
    PUNT = "punt"
    FIELD_GOAL = "field_goal"
    KNEEL = "kneel"
    SPIKE = "spike"
    KICKOFF = "kickoff"
    ONSIDE_KICK = "onside_kick"
    SAFETY_KICK = "safety_kick"
    PAT_KICK = "pat_kick"
    TWO_POINT = "two_point"


class Tempo(StrEnum):
    HURRY = "hurry"  # snap as fast as possible
    NORMAL = "normal"
    MILK = "milk"  # snap with 1 to 2 seconds left on the play clock


@dataclass(frozen=True)
class OffenseCall:
    play_type: PlayType
    tempo: Tempo = Tempo.NORMAL
    # Two-point tries are a run or a pass; the stub doesn't care which.
    play_name: str = ""
    # Who's on the field (RBs then TEs, "11"): the defense sees this before
    # it calls, never the play itself.
    personnel: str = ""
    # Pre-snap motion (see src.engine.motion): a shift or across motion that
    # sets before the check at the line, then a man in motion at the snap.
    # Empty for none.
    set_motion: str = ""
    snap_motion: str = ""


# Play names that turn a punt or field goal call into a fake: a direct snap
# to the up-back, or the holder keeping it.
FAKE_PUNT = "Fake Punt"
FAKE_FIELD_GOAL = "Fake Field Goal"
FAKES = (FAKE_PUNT, FAKE_FIELD_GOAL)


@dataclass(frozen=True)
class DefenseCall:
    """Front, coverage and pressure arrive with the playbook (milestone 4)."""

    play_name: str = ""
    # How the coverage answers pre-snap motion ("run", "slide", "bump" or
    # "disguise"; see src.engine.defense); empty for the call's own.
    motion_answer: str = ""


class Outcome(StrEnum):
    RUN = "run"
    PASS_COMPLETE = "pass_complete"
    PASS_INCOMPLETE = "pass_incomplete"
    SACK = "sack"
    INTERCEPTION = "interception"
    FUMBLE_LOST = "fumble_lost"
    KNEEL = "kneel"
    SPIKE = "spike"
    PUNT = "punt"
    FIELD_GOAL_GOOD = "field_goal_good"
    FIELD_GOAL_MISSED = "field_goal_missed"
    KICK_RETURN = "kick_return"
    KICK_TOUCHBACK = "kick_touchback"
    KICK_OUT_OF_BOUNDS = "kick_out_of_bounds"
    KICK_SHORT = "kick_short"  # landed short of the landing zone
    ONSIDE_RECOVERED = "onside_recovered"
    TRY_GOOD = "try_good"
    TRY_FAILED = "try_failed"


SCRIMMAGE_OUTCOMES = {
    Outcome.RUN,
    Outcome.PASS_COMPLETE,
    Outcome.PASS_INCOMPLETE,
    Outcome.SACK,
    Outcome.INTERCEPTION,
    Outcome.FUMBLE_LOST,
    Outcome.KNEEL,
    Outcome.SPIKE,
    Outcome.PUNT,
    Outcome.FIELD_GOAL_GOOD,
    Outcome.FIELD_GOAL_MISSED,
}
KICK_OUTCOMES = {
    Outcome.KICK_RETURN,
    Outcome.KICK_TOUCHBACK,
    Outcome.KICK_OUT_OF_BOUNDS,
    Outcome.KICK_SHORT,
    Outcome.ONSIDE_RECOVERED,
}
TRY_OUTCOMES = {Outcome.TRY_GOOD, Outcome.TRY_FAILED}


class Side(StrEnum):
    OFFENSE = "offense"
    DEFENSE = "defense"


@dataclass(frozen=True)
class Penalty:
    name: str
    against: Side
    yards: int
    # A dead-ball foul before the snap: there is no play to accept or decline.
    pre_snap: bool = False
    automatic_first_down: bool = False
    loss_of_down: bool = False
    # Spot fouls (pass interference) are enforced from the spot, given as yards
    # past the line of scrimmage; None enforces from the previous spot.
    spot: int | None = None
    # Who was flagged ("#76 Jones"), for the play-by-play.
    player: str = ""
    # Fouls after the play (a personal foul on the tackle): the play stands
    # and the yards are added on from where it ended.
    add_on: bool = False


@dataclass(frozen=True)
class PlayResult:
    """One snap's outcome, as either engine reports it.

    Yardage is from the offense's view. ``yards`` is the gain to the end of the
    play, or to the spot of the catch or fumble on a turnover. ``return_yards``
    is how far the other team carried it back after a turnover or a punt.
    ``return_spot`` is where a free kick ends, measured from the own goal of the
    team that has the ball afterwards.
    """

    outcome: Outcome
    yards: int = 0
    play_time: float = 0.0
    out_of_bounds: bool = False
    return_yards: int = 0
    kick_yards: int = 0
    return_spot: int | None = None
    penalty: Penalty | None = None
    # Kicks: a blocked kick, a fair catch, and a loose ball (a muff, a block,
    # a fumble on the return) that ends up with the kicking team. On a punt,
    # ``kick_yards`` is where the ball was caught, downed or recovered, from
    # the line of scrimmage; on a blocked field goal, where it was recovered.
    blocked: bool = False
    fair_catch: bool = False
    downed: bool = False  # a punt nobody returned: downed, dead or out of bounds
    kicking_team_ball: bool = False
    # The play engine's replay (positions per tick); None from other engines.
    replay: Any = field(default=None, compare=False, repr=False)
    # Engines without a replay report these directly: the offense's
    # personnel, the defense's front and anyone hurt (as Injury.to_dict()).
    personnel: str = ""
    front: str = ""
    injuries: tuple = field(default=(), compare=False)
    # The pre-snap motion the snap really ran (names; empty for none).
    set_motion: str = ""
    snap_motion: str = ""
