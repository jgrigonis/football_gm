"""Rule sets.

The shared game layer reads every number it enforces from a RuleSet, so a
historic era (no two-point try, old kickoff spots, 15-minute overtime) is a new
RuleSet rather than new code.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RuleSet:
    name: str
    quarter_seconds: int = 15 * 60
    timeouts_per_half: int = 3
    play_clock: int = 40
    two_minute_warning: bool = True
    # Out of bounds keeps the clock stopped until the snap only inside these
    # windows: the last 2 minutes of the 1st half, last 5 of the 2nd half.
    oob_stop_first_half: int = 120
    oob_stop_second_half: int = 300

    # Kicking game, measured from the kicking or receiving team's own goal.
    kickoff_from: int = 35
    kickoff_touchback: int = 35
    kickoff_out_of_bounds: int = 40
    # Dynamic kickoff: a kick landing short of the landing zone, like one out
    # of bounds, gives the receiving team the ball at its 40; a kick that
    # lands in the zone and is downed in the end zone comes out to the 20.
    kickoff_short: int = 40
    kickoff_downed_touchback: int = 20
    landing_zone: int = 20
    setup_line: int = 40
    safety_kick_from: int = 20
    safety_kick_touchback: int = 20
    punt_touchback: int = 20
    turnover_touchback: int = 20
    # A missed field goal goes to the defense at the spot of the kick, or at
    # least this far out.
    missed_fg_min_spot: int = 20
    fg_snap_depth: int = 7  # holder's spot behind the line of scrimmage
    end_zone_depth: int = 10

    # Tries after a touchdown, as the distance from the goal line.
    pat_kick_line: int = 15
    two_point_line: int = 2
    two_point_try: bool = True

    # Overtime (regular season).
    overtime: bool = True
    overtime_seconds: int = 10 * 60
    overtime_timeouts: int = 2
    # Both teams get a possession, then the next score wins.
    overtime_both_possess: bool = True
    overtime_can_tie: bool = True


NFL_2025 = RuleSet(name="NFL 2025")
