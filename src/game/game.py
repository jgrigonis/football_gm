"""The shared game layer.

It owns the game state and every rule that isn't about player movement:
downs, scoring, the clock, penalty enforcement, halves and overtime. Each snap
takes two play calls in and applies one play result out, so the play engine,
the fast engine and the stub resolver are interchangeable underneath it.
"""

from dataclasses import dataclass, field
from typing import Protocol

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
from src.game.events import Event, EventKind, clock_text, spot_text
from src.engine.conditions import PlayConditions
from src.game.weather import INDOORS, Weather
from src.game.rules import NFL_2025, RuleSet
from src.game.ai.models import expected_points as position_value
from src.game.state import ClockStatus, GameState, Phase


class RuleError(Exception):
    """An engine or a coach produced something the rules don't allow."""


class Coach(Protocol):
    def offense_call(self, game: Game, team: int) -> OffenseCall: ...

    def defense_call(self, game: Game, team: int) -> DefenseCall: ...

    def wants_timeout(self, game: Game, team: int) -> bool: ...

    def accept_penalty(
        self, game: Game, team: int, accepted: GameState, declined: GameState
    ) -> bool: ...


class Resolver(Protocol):
    def resolve(
        self, game: Game, offense: OffenseCall, defense: DefenseCall
    ) -> PlayResult: ...


PHASE_CALLS = {
    Phase.KICKOFF: {PlayType.KICKOFF, PlayType.ONSIDE_KICK},
    Phase.SAFETY_KICK: {PlayType.SAFETY_KICK},
    Phase.TRY: {PlayType.PAT_KICK, PlayType.TWO_POINT},
    Phase.SCRIMMAGE: {
        PlayType.RUN,
        PlayType.PASS,
        PlayType.PUNT,
        PlayType.FIELD_GOAL,
        PlayType.KNEEL,
        PlayType.SPIKE,
    },
}

_KICK = {
    Outcome.KICK_RETURN,
    Outcome.KICK_TOUCHBACK,
    Outcome.KICK_OUT_OF_BOUNDS,
    Outcome.KICK_SHORT,
}
CALL_OUTCOMES = {
    PlayType.RUN: {Outcome.RUN, Outcome.FUMBLE_LOST},
    PlayType.PASS: {
        Outcome.PASS_COMPLETE,
        Outcome.PASS_INCOMPLETE,
        Outcome.SACK,
        Outcome.INTERCEPTION,
        Outcome.FUMBLE_LOST,
        Outcome.RUN,  # a scramble
    },
    # A fake punt or field goal is a run.
    PlayType.PUNT: {Outcome.PUNT, Outcome.RUN, Outcome.FUMBLE_LOST},
    PlayType.FIELD_GOAL: {
        Outcome.FIELD_GOAL_GOOD,
        Outcome.FIELD_GOAL_MISSED,
        Outcome.RUN,
        Outcome.FUMBLE_LOST,
    },
    PlayType.KNEEL: {Outcome.KNEEL},
    PlayType.SPIKE: {Outcome.SPIKE},
    PlayType.KICKOFF: _KICK,
    PlayType.ONSIDE_KICK: _KICK | {Outcome.ONSIDE_RECOVERED},
    PlayType.SAFETY_KICK: _KICK,
    PlayType.PAT_KICK: {Outcome.TRY_GOOD, Outcome.TRY_FAILED},
    PlayType.TWO_POINT: {Outcome.TRY_GOOD, Outcome.TRY_FAILED},
}


def expected_points(state: GameState, team: int) -> float:
    """The score margin for ``team`` plus the value of the position, in
    points (the fitted expected points model)."""
    if state.phase == Phase.OVER:
        return 100.0 * np.sign(state.lead(team))
    sign = 1 if state.possession == team else -1
    return state.lead(team) + sign * position_value(state)


@dataclass
class PlayInfo:
    text: str = ""
    points: dict[int, int] = field(default_factory=dict)
    first_down: bool = False
    turnover: bool = False

    @property
    def scored(self) -> bool:
        return bool(self.points)


class Game:
    def __init__(
        self,
        coaches: tuple[Coach, Coach],
        resolver: Resolver,
        rules: RuleSet = NFL_2025,
        seed: int = 0,
        abbrevs: tuple[str, str] = ("HOME", "AWAY"),
        weather: Weather = INDOORS,
    ):
        self.coaches = coaches
        self.weather = weather
        self.resolver = resolver
        self.rules = rules
        self.abbrevs = abbrevs
        self.rng = np.random.default_rng(seed)
        self.events: list[Event] = []
        self.offense_personnel = ""  # what the defense sees before it calls
        # The front the defense must stay in: set when the offense goes
        # no-huddle without changing personnel, so the defense can't sub.
        self.locked_front = ""
        # The defense's call for the snap being applied, for the log.
        self.snap_defense = None
        # This snap's set motion as the coaches saw it (see the resolver's
        # show_motion), and the offense's QB's read of the coverage from it.
        self.motion_view: dict | None = None
        self.qb_read: str | None = None
        self.time_of_possession = [0.0, 0.0]
        self.state = GameState(
            clock=float(rules.quarter_seconds),
            timeouts=[rules.timeouts_per_half] * 2,
        )
        self._coin_toss()

    # ------------------------------------------------------------------ loop

    def play(self) -> Game:
        while self.state.phase != Phase.OVER:
            self.step()
        return self

    def step(self) -> None:
        """Advance to the next snap, or to the next stoppage before it."""
        s = self.state
        if s.phase == Phase.OVER:
            return
        if s.clock <= 0 and s.phase != Phase.TRY and not s.untimed_down:
            self._end_of_period()
            self.check_invariants()
            return

        if s.phase == Phase.SCRIMMAGE and s.clock > 0:
            for team in (s.possession, s.defense):
                if s.timeouts[team] > 0 and self.coaches[team].wants_timeout(
                    self, team
                ):
                    self.call_timeout(team)
                    break

        offense = self.coaches[s.possession].offense_call(self, s.possession)
        if offense.play_type not in PHASE_CALLS[s.phase]:
            raise RuleError(f"{offense.play_type} can't be called on a {s.phase}")
        if offense.play_type == PlayType.TWO_POINT and not self.rules.two_point_try:
            raise RuleError("this rule set has no two-point try")

        self.offense_personnel = offense.personnel
        self.locked_front = self._locked_front(offense)
        before_runoff = getattr(self.coaches[s.defense], "before_runoff", None)
        if before_runoff is not None:
            # A coach that decides while the play clock runs (a person) may
            # still call a timeout before the time comes off.
            before_runoff(self, s.defense, offense)

        runoff = 0.0
        if s.phase == Phase.SCRIMMAGE and not s.untimed_down:
            runoff = self._between_play_seconds(offense.tempo)
            if runoff and offense.tempo == Tempo.HURRY:
                # A shift takes its time, and the set after it, even hurrying.
                runoff = round(runoff + self._motion_seconds(offense), 1)
            if runoff and offense.tempo == Tempo.HURRY and self._subbed(offense):
                # The officials hold the snap while the defense matches.
                runoff = max(runoff, round(float(self.rng.uniform(15, 19)), 1))
            if runoff and self._run_clock_between_plays(runoff):
                # The two-minute warning or the end of the period came first.
                self.check_invariants()
                return

        self.offense_personnel = offense.personnel
        self.locked_front = self._locked_front(offense)
        defense = self.coaches[s.defense].defense_call(self, s.defense)
        # A set motion runs once both sides are lined up: the defense answers
        # it, and the offense's QB reads what that showed.
        self.motion_view = None
        self.qb_read = None
        show = getattr(self.resolver, "show_motion", None)
        if offense.set_motion and show is not None:
            self.motion_view = show(self, offense, defense)
            if self.motion_view:
                self.qb_read = self.motion_view["read"]
        # At the line: the offense sees the front, the defense the formation.
        audible = getattr(self.coaches[s.possession], "audible", None)
        if audible is not None:
            offense = audible(self, s.possession, offense, defense)
        shift = getattr(self.coaches[s.defense], "shift", None)
        if shift is not None:
            defense = shift(self, s.defense, defense, offense)
        result = self.resolver.resolve(self, offense, defense)
        self.snap_defense = defense
        self.apply(offense, result, runoff)
        self.snap_defense = None
        self.check_invariants()

    # ----------------------------------------------------------- personnel

    def last_snap(self, team: int) -> Event | None:
        """The previous event, when it was a snap from scrimmage by ``team``
        in the same series of plays: no stoppage, score or change of
        possession since. Substitution rules only bite then."""
        if not self.events or self.state.phase != Phase.SCRIMMAGE:
            return None
        e = self.events[-1]
        live = e.kind == EventKind.PLAY and e.team == team and e.down > 0
        if not live or e.turnover or e.points or not e.front:
            return None
        if e.injuries:
            return None  # the injury stoppage lets both sides sub
        return e

    def _subbed(self, offense: OffenseCall) -> bool:
        last = self.last_snap(self.state.possession)
        return bool(last and offense.personnel and offense.personnel != last.personnel)

    def _locked_front(self, offense: OffenseCall) -> str:
        """No huddle and no substitution: the defense has no chance to
        change its package, so it stays in the front it last played."""
        last = self.last_snap(self.state.possession)
        if offense.tempo != Tempo.HURRY or last is None or not offense.personnel:
            return ""
        return last.front if offense.personnel == last.personnel else ""

    def call_timeout(self, team: int) -> None:
        s = self.state
        if s.timeouts[team] <= 0:
            raise RuleError("no timeouts left")
        s.timeouts[team] -= 1
        s.clock_status = ClockStatus.STOPPED
        self._log(
            EventKind.TIMEOUT,
            team=team,
            text=f"Timeout {self.abbrevs[team]} ({s.timeouts[team]} left).",
        )

    # ----------------------------------------------------------------- clock

    def _warning_pending(self) -> bool:
        s = self.state
        return (
            self.rules.two_minute_warning
            and (s.quarter in (2, 4) or s.in_overtime)
            and not s.two_minute_warning_done
        )

    def _late_window(self, quarter: int, clock: float) -> bool:
        """Inside the window where out of bounds stops the clock until the snap."""
        if quarter == 2:
            return clock <= self.rules.oob_stop_first_half
        if quarter >= 4:
            return clock <= self.rules.oob_stop_second_half
        return False

    def _motion_seconds(self, offense: OffenseCall) -> float:
        """Seconds a set motion takes before the snap (with the set)."""
        seconds = getattr(self.resolver, "motion_seconds", None)
        return seconds(offense) if seconds and offense.set_motion else 0.0

    def _between_play_seconds(self, tempo: Tempo) -> float:
        status = self.state.clock_status
        if status == ClockStatus.STOPPED:
            return 0.0
        if tempo == Tempo.HURRY:
            seconds = self.rng.uniform(8, 13)
        elif tempo == Tempo.MILK:
            seconds = self.rules.play_clock - self.rng.uniform(0.2, 1.0)
        else:
            seconds = self.rng.uniform(35, 38.5)
        if status == ClockStatus.RESTART_ON_READY:
            # The game clock waits for the ready-for-play signal.
            seconds = max(1.0, seconds - 7)
        return round(float(seconds), 1)

    def _run_clock_between_plays(self, seconds: float) -> bool:
        """Run the clock before a snap; True if a stoppage beat the snap."""
        s = self.state
        team = s.possession
        if self._warning_pending() and s.clock > 120 and s.clock - seconds <= 120:
            self.time_of_possession[team] += s.clock - 120
            s.clock = 120.0
            self._two_minute_warning()
            return True
        if seconds >= s.clock:
            self.time_of_possession[team] += s.clock
            s.clock = 0.0
            s.clock_status = ClockStatus.STOPPED
            return True
        s.clock = round(s.clock - seconds, 1)
        self.time_of_possession[team] += seconds
        return False

    def _two_minute_warning(self) -> None:
        self.state.two_minute_warning_done = True
        self.state.clock_status = ClockStatus.STOPPED
        self._log(EventKind.TWO_MINUTE_WARNING, text="Two-minute warning.")

    def _clock_after_play(
        self, before: GameState, after: GameState, result: PlayResult, info: PlayInfo
    ) -> ClockStatus:
        if (
            info.scored
            or info.turnover
            or after.possession != before.possession
            or after.phase != Phase.SCRIMMAGE
        ):
            return ClockStatus.STOPPED
        if result.outcome in (
            Outcome.PASS_INCOMPLETE,
            Outcome.SPIKE,
            Outcome.ONSIDE_RECOVERED,
            Outcome.FIELD_GOAL_MISSED,
        ):
            return ClockStatus.STOPPED
        if before.phase != Phase.SCRIMMAGE:
            return ClockStatus.STOPPED
        if result.out_of_bounds:
            if self._late_window(after.quarter, after.clock):
                return ClockStatus.STOPPED
            return ClockStatus.RESTART_ON_READY
        return ClockStatus.RUNNING

    # ----------------------------------------------------------------- plays

    def apply(self, offense: OffenseCall, result: PlayResult, runoff: float = 0.0):
        """Apply one play result to the game state and log it."""
        before = self.state.copy()
        if result.outcome not in CALL_OUTCOMES[offense.play_type]:
            raise RuleError(f"{result.outcome} can't follow a {offense.play_type}")
        penalty = result.penalty
        if penalty and before.phase != Phase.SCRIMMAGE:
            raise RuleError("penalties are only enforced on scrimmage plays for now")

        timed = before.phase != Phase.TRY and not before.untimed_down
        play_time = result.play_time if timed else 0.0
        if result.outcome == Outcome.KICK_TOUCHBACK or (penalty and penalty.pre_snap):
            play_time = 0.0
        clock_after = max(0.0, round(before.clock - play_time, 1))

        accepted = False
        if penalty and penalty.pre_snap:
            state = before.copy()
            info = PlayInfo(text="No play.")
            self._enforce(state, penalty)
            accepted = True
        elif penalty and penalty.add_on:
            # A foul after the play: the play stands and the yards are added
            # on from where it ended.
            state = before.copy()
            info = self._resolve(state, offense, result)
            end = before.ball_on + result.yards
            if 0 < end < 100:
                if (
                    state.possession != before.possession
                    or state.phase != Phase.SCRIMMAGE
                ):
                    state = before.copy()  # short on 4th down: the foul saves it
                    state.ball_on = end
                    state.distance = before.ball_on + before.distance - end
                self._enforce(state, penalty)
                accepted = True
        else:
            state = before.copy()
            info = self._resolve(state, offense, result)
            if penalty:
                with_foul = before.copy()
                self._enforce(with_foul, penalty)
                chooser = (
                    before.defense
                    if penalty.against == Side.OFFENSE
                    else (before.possession)
                )
                accepted = self.coaches[chooser].accept_penalty(
                    self, chooser, with_foul, state
                )
                if accepted:
                    state = with_foul
                    info = PlayInfo(text=f"{info.text} Play nullified.")

        if timed:
            state.clock = clock_after
            self.time_of_possession[before.possession] += before.clock - clock_after
        state.untimed_down = False
        if accepted:
            if before.clock_status == ClockStatus.STOPPED and penalty.pre_snap:
                status = ClockStatus.STOPPED
            elif self._late_window(state.quarter, state.clock):
                status = ClockStatus.STOPPED
            else:
                status = ClockStatus.RESTART_ON_READY
            if (
                timed
                and state.clock <= 0
                and penalty.against == Side.DEFENSE
                and not penalty.pre_snap
                and state.phase == Phase.SCRIMMAGE
            ):
                state.untimed_down = True
                info.text += " Untimed down."
        else:
            status = self._clock_after_play(before, state, result, info)
        state.clock_status = status
        state.play_number = before.play_number + 1
        self.state = state

        self._log_play(before, offense, result, info, penalty, accepted, runoff)

        if timed and self._warning_pending() and before.clock > 120 >= state.clock > 0:
            self._two_minute_warning()
        self._check_overtime_end()

    def _resolve(self, st: GameState, call: OffenseCall, r: PlayResult) -> PlayInfo:
        """Apply a play's result to ``st`` (rules only, no clock)."""
        info = PlayInfo()
        o = r.outcome
        if st.phase == Phase.TRY:
            team = st.possession
            if o == Outcome.TRY_GOOD:
                points = 2 if call.play_type == PlayType.TWO_POINT else 1
                st.score[team] += points
                info.points[team] = points
                info.text = (
                    "Two-point try is good." if points == 2 else "Extra point is good."
                )
            else:
                info.text = (
                    "Two-point try fails."
                    if call.play_type == PlayType.TWO_POINT
                    else "Extra point is no good."
                )
            self._set_kickoff(st, team)
            return info

        if st.phase in (Phase.KICKOFF, Phase.SAFETY_KICK):
            kicker = st.possession
            receiver = 1 - kicker
            safety = st.phase == Phase.SAFETY_KICK
            touchback = (
                self.rules.safety_kick_touchback
                if safety
                else self.rules.kickoff_touchback
            )
            if o == Outcome.KICK_TOUCHBACK:
                if r.downed and not safety:
                    # Landed in the zone and downed in the end zone.
                    info.text = "Downed in the end zone for a touchback."
                    spot = self.rules.kickoff_downed_touchback
                else:
                    info.text = "Kick for a touchback."
                    spot = touchback
                self._give_ball(st, receiver, spot, touchback, info)
            elif o == Outcome.KICK_SHORT:
                info.text = "Kick short of the landing zone."
                self._give_ball(st, receiver, self.rules.kickoff_short, touchback, info)
            elif o == Outcome.KICK_RETURN and r.kicking_team_ball:
                info.text = "Loose ball recovered by the kicking team!"
                info.turnover = True
                self._give_ball(st, kicker, self._spot(r), touchback, info)
            elif o == Outcome.KICK_OUT_OF_BOUNDS:
                info.text = "Kick out of bounds."
                self._give_ball(
                    st, receiver, self.rules.kickoff_out_of_bounds, touchback, info
                )
            elif o == Outcome.ONSIDE_RECOVERED:
                info.text = "Onside kick recovered by the kicking team!"
                self._give_ball(st, kicker, self._spot(r), touchback, info)
            else:
                spot = self._spot(r)
                info.text = (
                    "Onside kick recovered by the receiving team at"
                    if call.play_type == PlayType.ONSIDE_KICK
                    else "Kick returned to"
                )
                if spot < 100:
                    info.text += f" the {spot_text(spot, receiver, self.abbrevs)}."
                else:
                    info.text = "Kick returned."
                self._give_ball(st, receiver, spot, touchback, info)
            return info

        # Scrimmage.
        team = st.possession
        if o in (Outcome.RUN, Outcome.PASS_COMPLETE, Outcome.SACK, Outcome.KNEEL):
            info.text = {
                Outcome.RUN: "Run",
                Outcome.PASS_COMPLETE: "Pass complete",
                Outcome.SACK: "Sacked",
                Outcome.KNEEL: "Kneel-down",
            }[o] + f" for {_yards(r.yards)}"
            if r.out_of_bounds:
                info.text += ", out of bounds"
            info.text += "."
            if call.play_type == PlayType.PUNT:
                info.text = "Fake punt! " + info.text
            elif call.play_type == PlayType.FIELD_GOAL:
                info.text = "Fake field goal! " + info.text
            self._advance(st, r.yards, info)
        elif o in (Outcome.PASS_INCOMPLETE, Outcome.SPIKE):
            batted = r.replay is not None and any(
                text.startswith("Batted down") for _, text in r.replay.events
            )
            info.text = (
                "Spiked to stop the clock."
                if o == Outcome.SPIKE
                else "Pass batted down at the line."
                if batted
                else "Pass incomplete."
            )
            self._advance(st, 0, info)
        elif o in (Outcome.INTERCEPTION, Outcome.FUMBLE_LOST):
            spot = min(st.ball_on + r.yards, 100 + self.rules.end_zone_depth)
            what = "Intercepted" if o == Outcome.INTERCEPTION else "Fumble, lost"
            info.text = f"{what}, returned {_yards(r.return_yards)}."
            info.turnover = True
            self._give_ball(
                st,
                1 - team,
                100 - spot + r.return_yards,
                self.rules.turnover_touchback,
                info,
            )
        elif o == Outcome.PUNT:
            self._punt(st, r, info)
        elif o == Outcome.FIELD_GOAL_GOOD:
            distance = self.field_goal_distance(st.ball_on)
            info.text = f"{distance}-yard field goal is good."
            st.score[team] += 3
            info.points[team] = 3
            self._set_kickoff(st, team)
        elif o == Outcome.FIELD_GOAL_MISSED and r.blocked:
            distance = self.field_goal_distance(st.ball_on)
            info.text = f"{distance}-yard field goal is blocked!"
            if r.kicking_team_ball:
                info.text += " Recovered by the kicking team."
                self._advance(st, r.kick_yards, info)
            else:
                info.turnover = True
                spot = st.ball_on + r.kick_yards
                if r.return_yards:
                    info.text += f" Returned {_yards(r.return_yards)}."
                self._give_ball(
                    st,
                    1 - team,
                    100 - spot + r.return_yards,
                    self.rules.turnover_touchback,
                    info,
                )
        elif o == Outcome.FIELD_GOAL_MISSED:
            distance = self.field_goal_distance(st.ball_on)
            info.text = f"{distance}-yard field goal is no good."
            info.turnover = True
            kick_spot = st.ball_on - self.rules.fg_snap_depth
            spot = max(100 - kick_spot, self.rules.missed_fg_min_spot)
            self._give_ball(st, 1 - team, spot, self.rules.turnover_touchback, info)
        return info

    def _punt(self, st: GameState, r: PlayResult, info: PlayInfo) -> None:
        team = st.possession
        landing = st.ball_on + r.kick_yards
        if r.blocked:
            info.text = "Punt blocked!"
            if r.kicking_team_ball:
                info.text += " Recovered by the kicking team."
                self._advance(st, r.kick_yards, info)
                return
        elif r.kicking_team_ball:
            # A muff or a fumble on the return: the kicking team's ball where
            # it recovered, with a new set of downs.
            info.text = (
                f"Punt {r.kick_yards} yards. Fumbled, recovered by the kicking team!"
            )
            if landing >= 100:
                self._touchdown(st, team, info)
            else:
                self._first_down(st, landing)
            return
        elif landing >= 100:
            info.text = f"Punt {r.kick_yards} yards for a touchback."
        elif r.fair_catch:
            info.text = f"Punt {r.kick_yards} yards, fair catch."
        elif r.downed:
            how = "out of bounds" if r.out_of_bounds else "downed"
            info.text = f"Punt {r.kick_yards} yards, {how}."
        else:
            info.text = f"Punt {r.kick_yards} yards, returned {_yards(r.return_yards)}."
        info.turnover = True
        if landing >= 100 and not r.blocked:
            spot = self.rules.punt_touchback
        else:
            spot = 100 - landing + r.return_yards
        self._give_ball(st, 1 - team, spot, self.rules.punt_touchback, info)

    def field_goal_distance(self, ball_on: int) -> int:
        return 100 - ball_on + self.rules.fg_snap_depth + self.rules.end_zone_depth

    def attack_sign(self) -> int:
        """1 if the team with the ball is going toward the end zone the
        home team attacks in the 1st quarter, -1 the other way. Ends swap
        each quarter; overtime starts like the 1st."""
        s = self.state
        sign = 1 if s.quarter % 2 == 1 else -1
        return sign if s.possession == 0 else -sign

    def conditions(self, rng=None) -> PlayConditions:
        """The weather on the next snap, as the engine feels it."""
        return self.weather.conditions(self.attack_sign(), rng)

    def effective_fg_distance(self, ball_on: int) -> int:
        """The field goal as long as it plays today: a wind in the kicker's
        face or a cold day adds yards, a wind at his back takes some off.
        What coaches use to judge range."""
        c = self.conditions()
        extra = -1.2 * c.wind[0] + (1.0 - c.kick_factor) * 120 + 2.0 * c.wet
        return round(self.field_goal_distance(ball_on) + extra)

    @staticmethod
    def _spot(r: PlayResult) -> int:
        if r.return_spot is None:
            raise RuleError(f"{r.outcome} needs a return_spot")
        return r.return_spot

    def _advance(self, st: GameState, yards: int, info: PlayInfo) -> None:
        """Move the ball for the offense and settle the down."""
        new = st.ball_on + yards
        team = st.possession
        if new >= 100:
            self._touchdown(st, team, info)
        elif new <= 0:
            self._safety(st, info)
        elif new >= st.ball_on + st.distance:
            info.first_down = True
            self._first_down(st, new)
        elif st.down == 4:
            info.text += " Turnover on downs."
            info.turnover = True
            self._give_ball(st, 1 - team, 100 - new, 0, info)
        else:
            st.distance -= new - st.ball_on
            st.ball_on = new
            st.down += 1

    def _give_ball(
        self, st: GameState, team: int, ball_on: int, touchback: int, info: PlayInfo
    ) -> None:
        """``team`` takes over with the ball ``ball_on`` from its own goal."""
        if ball_on >= 100:
            self._touchdown(st, team, info)
            return
        st.possession = team
        st.phase = Phase.SCRIMMAGE
        if st.in_overtime:
            st.ot_possessions[team] += 1
        if ball_on <= 0:
            if touchback <= 0:
                raise RuleError("ball given up inside the receiving team's end zone")
            info.text += " Touchback."
            ball_on = touchback
        self._first_down(st, ball_on)

    @staticmethod
    def _first_down(st: GameState, ball_on: int) -> None:
        st.ball_on = ball_on
        st.down = 1
        st.distance = min(10, 100 - ball_on)

    def _touchdown(self, st: GameState, team: int, info: PlayInfo) -> None:
        st.score[team] += 6
        info.points[team] = info.points.get(team, 0) + 6
        info.text += f" Touchdown {self.abbrevs[team]}!"
        st.possession = team
        st.phase = Phase.TRY
        st.ball_on = 100 - self.rules.pat_kick_line
        st.down, st.distance = 0, 0

    def _safety(self, st: GameState, info: PlayInfo) -> None:
        defense = st.defense
        st.score[defense] += 2
        info.points[defense] = 2
        info.text += f" Safety, {self.abbrevs[defense]}!"
        st.phase = Phase.SAFETY_KICK
        st.ball_on = self.rules.safety_kick_from
        st.down, st.distance = 0, 0

    def _set_kickoff(self, st: GameState, kicker: int) -> None:
        st.possession = kicker
        st.phase = Phase.KICKOFF
        st.ball_on = self.rules.kickoff_from
        st.down, st.distance = 0, 0

    def try_spot(self, play_type: PlayType) -> int:
        """Where the ball sits for a try, from the scoring team's own goal."""
        if play_type == PlayType.TWO_POINT:
            return 100 - self.rules.two_point_line
        return 100 - self.rules.pat_kick_line

    # -------------------------------------------------------------- penalties

    def _enforce(self, st: GameState, p: Penalty) -> None:
        """Enforce an accepted foul on ``st`` from the previous spot."""
        line_to_gain = st.ball_on + st.distance
        if p.against == Side.OFFENSE:
            yards = p.yards
            if yards > st.ball_on / 2:
                yards = st.ball_on // 2
            st.ball_on -= yards
            st.distance = line_to_gain - st.ball_on
            if p.loss_of_down:
                if st.down == 4:
                    st.possession = st.defense
                    self._first_down(st, 100 - st.ball_on)
                    if st.in_overtime:
                        st.ot_possessions[st.possession] += 1
                    return
                st.down += 1
            return

        to_goal = 100 - st.ball_on
        if p.spot is not None:
            new = min(st.ball_on + max(p.spot, 1), 99)
            new = max(new, st.ball_on)
        else:
            yards = p.yards if p.yards <= to_goal / 2 else to_goal // 2
            new = st.ball_on + yards
        if p.automatic_first_down or new >= line_to_gain:
            self._first_down(st, new)
        else:
            st.ball_on = new
            st.distance = line_to_gain - new

    # --------------------------------------------------- quarters and overtime

    def _coin_toss(self) -> None:
        s = self.state
        winner = int(self.rng.integers(2))
        # The winner defers, so the winner kicks off.
        s.opening_kicker = winner
        self._set_kickoff(s, winner)
        self._log(
            EventKind.COIN_TOSS,
            team=winner,
            text=(
                f"{self.abbrevs[winner]} wins the toss and defers; "
                f"{self.abbrevs[1 - winner]} will receive."
            ),
        )

    def _end_of_period(self) -> None:
        s = self.state
        r = self.rules
        q = s.quarter
        label = "overtime" if q >= 5 else f"quarter {q}"
        self._log(EventKind.END_OF_QUARTER, text=f"End of {label}.")
        s.clock_status = ClockStatus.STOPPED
        if q in (1, 3):
            s.quarter += 1
            s.clock = float(r.quarter_seconds)
            s.two_minute_warning_done = False
        elif q == 2:
            s.quarter = 3
            s.clock = float(r.quarter_seconds)
            s.timeouts = [r.timeouts_per_half] * 2
            s.two_minute_warning_done = False
            self._set_kickoff(s, 1 - s.opening_kicker)
        elif q == 4 and s.score[0] == s.score[1] and r.overtime:
            s.quarter = 5
            s.clock = float(r.overtime_seconds)
            s.timeouts = [r.overtime_timeouts] * 2
            s.two_minute_warning_done = False
            s.ot_possessions = [0, 0]
            winner = int(self.rng.integers(2))
            # The toss winner receives.
            self._set_kickoff(s, 1 - winner)
            self._log(
                EventKind.COIN_TOSS,
                team=winner,
                text=f"{self.abbrevs[winner]} wins the overtime toss and will receive.",
            )
        else:
            self._game_over()

    def _check_overtime_end(self) -> None:
        s = self.state
        if not s.in_overtime or s.phase in (Phase.OVER, Phase.TRY):
            return
        if s.score[0] == s.score[1]:
            return
        if not self.rules.overtime_both_possess:
            self._game_over()
            return
        trailing = 0 if s.score[0] < s.score[1] else 1
        has_ball = s.phase == Phase.SCRIMMAGE and s.possession == trailing
        if not has_ball and s.ot_possessions[trailing] >= 1:
            self._game_over()

    def _game_over(self) -> None:
        s = self.state
        s.phase = Phase.OVER
        if s.score[0] != s.score[1]:
            s.winner = 0 if s.score[0] > s.score[1] else 1
        a, b = self.abbrevs
        self._log(
            EventKind.GAME_OVER,
            text=f"Final: {a} {s.score[0]}, {b} {s.score[1]}.",
        )

    # ------------------------------------------------------------ invariants

    def check_invariants(self) -> None:
        s = self.state
        r = self.rules

        def bad(why: str):
            raise RuleError(f"play {s.play_number}: {why} ({s})")

        if not 1 <= s.quarter <= 5:
            bad("quarter out of range")
        period = r.overtime_seconds if s.in_overtime else r.quarter_seconds
        if not 0 <= s.clock <= period:
            bad("clock out of range")
        limit = r.overtime_timeouts if s.in_overtime else r.timeouts_per_half
        if any(not 0 <= t <= limit for t in s.timeouts):
            bad("timeouts out of range")
        if min(s.score) < 0:
            bad("negative score")
        if s.untimed_down and s.clock > 0:
            bad("untimed down with time left")
        if s.phase == Phase.SCRIMMAGE:
            if not 1 <= s.ball_on <= 99:
                bad("ball off the field of play")
            if not 1 <= s.down <= 4:
                bad("bad down")
            if not 1 <= s.distance <= 100 - s.ball_on:
                bad("bad distance")
        elif s.phase == Phase.KICKOFF and s.ball_on != r.kickoff_from:
            bad("kickoff from the wrong spot")
        elif s.phase == Phase.SAFETY_KICK and s.ball_on != r.safety_kick_from:
            bad("safety kick from the wrong spot")
        elif s.phase == Phase.OVER and s.clock > 0 and not s.in_overtime:
            bad("game ended with time left in regulation")
        if s.phase != Phase.SCRIMMAGE and s.clock_status != ClockStatus.STOPPED:
            if s.phase != Phase.OVER:
                bad("clock running outside scrimmage")

    # --------------------------------------------------------------- logging

    def _log(self, kind: EventKind, team: int | None = None, text: str = "", **kw):
        s = self.state
        self.events.append(
            Event(
                kind=kind,
                quarter=s.quarter,
                clock=s.clock,
                team=team,
                text=text,
                score=(s.score[0], s.score[1]),
                **kw,
            )
        )

    def _log_play(
        self,
        before: GameState,
        call: OffenseCall,
        result: PlayResult,
        info: PlayInfo,
        penalty: Penalty | None,
        accepted: bool,
        runoff: float,
    ) -> None:
        s = self.state
        text = info.text.strip()
        team = before.possession
        pen_team = None
        if penalty:
            pen_team = team if penalty.against == Side.OFFENSE else 1 - team
            verdict = "accepted" if accepted else "declined"
            who = f" ({penalty.player})" if penalty.player else ""
            text += (
                f" Penalty on {self.abbrevs[pen_team]}: {penalty.name}{who}, "
                f"{penalty.yards} yards, {verdict}."
            )
        injuries = list(result.injuries) or list(
            getattr(result.replay, "injuries", None) or ()
        )
        for inj in injuries:
            who = f"{self.abbrevs[inj['team']]} #{inj['number']} {inj['name']}"
            text += f" Injury: {who} ({inj['part']}), {inj['status']}."
        if before.phase == Phase.TRY:
            label = "Two-point try:" if call.play_type == PlayType.TWO_POINT else ""
            text = f"{label} {text}".strip()
        self.events.append(
            Event(
                kind=EventKind.PLAY,
                quarter=before.quarter,
                clock=before.clock,
                team=team,
                text=text,
                down=before.down if before.phase == Phase.SCRIMMAGE else 0,
                distance=before.distance,
                ball_on=before.ball_on,
                play_type=call.play_type.value,
                outcome=result.outcome.value,
                yards=result.yards,
                kick_yards=result.kick_yards,
                return_yards=result.return_yards,
                blocked=result.blocked,
                fair_catch=result.fair_catch,
                downed=result.downed,
                play_time=result.play_time,
                runoff=runoff,
                first_down=info.first_down,
                turnover=info.turnover,
                points=dict(info.points),
                penalty=penalty.name if penalty else "",
                penalty_team=pen_team,
                penalty_yards=penalty.yards if penalty else 0,
                penalty_accepted=accepted,
                penalty_add_on=bool(penalty and penalty.add_on),
                personnel=result.personnel or getattr(result.replay, "personnel", ""),
                front=result.front or getattr(result.replay, "front", ""),
                set_motion=result.set_motion,
                snap_motion=result.snap_motion,
                play=call.play_name,
                call=getattr(getattr(self, "snap_defense", None), "play_name", ""),
                injuries=injuries,
                score=(s.score[0], s.score[1]),
                replay=result.replay,
            )
        )

    def describe(self) -> str:
        s = self.state
        a, b = self.abbrevs
        where = (
            spot_text(s.ball_on, s.possession, self.abbrevs)
            if s.phase == Phase.SCRIMMAGE
            else s.phase.value
        )
        return (
            f"{a} {s.score[0]} - {b} {s.score[1]}, Q{s.quarter} "
            f"{clock_text(s.clock)}, {self.abbrevs[s.possession]} ball, "
            f"{s.down}-{s.distance} at {where}"
        )


def _yards(n: int) -> str:
    if n == 0:
        return "no gain"
    if abs(n) == 1:
        return f"{n} yard"
    return f"{n} yards"
