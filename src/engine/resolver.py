"""Plugs the play engine into the shared game layer.

Every snap from scrimmage (runs, passes, kneels, spikes, punts and field
goals), every try and every free kick (kickoffs, onside and safety kicks)
runs in the play engine.
"""

import numpy as np

from src.engine.conditions import CALM, PlayConditions
from src.engine.engine import PassPlaySim
from src.engine.rungame import RunPlaySim
from src.engine.kicking import FieldGoalSim, PuntSim
from src.engine.kickoff import KickoffSim, free_kick_lineup
from src.engine.situational import ClockPlaySim
from src.engine.players import (
    DEFENSE_SLOTS,
    OFFENSE_SLOTS,
    Lineup,
    identical_lineup,
)
from src.engine.defense import DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME
from src.engine.plays import (
    BASE_PASS_PLAYS,
    PASS_PLAYS_BY_NAME,
    RUN_PLAYS,
    RUN_PLAYS_BY_NAME,
    RunPlay,
)
from src.game.calls import (
    FAKE_FIELD_GOAL,
    FAKE_PUNT,
    DefenseCall,
    OffenseCall,
    Outcome,
    PlayResult,
    PlayType,
)
from src.game.state import Phase
from src.game.stub import StubResolver


class PlayEngineResolver:
    def __init__(
        self,
        seed: int = 0,
        offense: tuple[Lineup, Lineup] | None = None,
        defense: tuple[Lineup, Lineup] | None = None,
    ):
        seeds = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(seeds[0])
        self.stub = StubResolver(int(seeds[1].generate_state(1)[0]), penalty_rate=0.0)
        self.offense = offense or (
            identical_lineup(OFFENSE_SLOTS),
            identical_lineup(OFFENSE_SLOTS),
        )
        self.defense = defense or (
            identical_lineup(DEFENSE_SLOTS),
            identical_lineup(DEFENSE_SLOTS),
        )
        self.plays_run = 0

    def resolve(self, game, offense: OffenseCall, defense: DefenseCall) -> PlayResult:
        s = game.state
        kind = offense.play_type
        # The day's weather; a bare game state (as in some tests) is calm.
        weather = getattr(game, "conditions", None)
        conditions = weather(self.rng) if weather else CALM
        kick = self._kick(game, kind, offense.play_name)
        if kick is not None:
            kick.conditions = conditions
            result, _ = kick.run()
            self.plays_run += 1
            return _stamp(result, conditions)
        scrimmage = s.phase == Phase.SCRIMMAGE and kind in _SCRIMMAGE
        two_point = s.phase == Phase.TRY and kind == PlayType.TWO_POINT
        if not (scrimmage or two_point):
            return self.stub.resolve(game, offense, defense)
        call = (
            DEFENSE_CALLS_BY_NAME.get(defense.play_name)
            or DEFENSE_CALLS[self.rng.integers(len(DEFENSE_CALLS))]
        )
        ball_on = game.try_spot(kind) if two_point else s.ball_on
        args = (
            call,
            self.offense[s.possession],
            self.defense[s.defense],
            ball_on,
            self.rng,
        )
        mirror = bool(self.rng.integers(2))
        if kind in (PlayType.KNEEL, PlayType.SPIKE):
            sim = ClockPlaySim(kind.value, *args, mirror=mirror)
        else:
            play = self._play(offense.play_name, kind, s, two_point)
            sim_class = RunPlaySim if isinstance(play, RunPlay) else PassPlaySim
            sim = sim_class(play, *args, mirror=mirror)
        sim.conditions = conditions
        result, _ = sim.run()
        result = _stamp(result, conditions)
        self.plays_run += 1
        if two_point:
            return _try_result(result, 100 - ball_on)
        return result

    def _kick(self, game, kind: PlayType, name: str = ""):
        s = game.state
        mirror = bool(self.rng.integers(2))
        kicking = self.offense[s.possession]
        receiving = self.defense[s.defense]
        if s.phase == Phase.SCRIMMAGE and kind == PlayType.PUNT:
            return PuntSim(
                kicking, receiving, s.ball_on, self.rng, mirror, fake=name == FAKE_PUNT
            )
        if s.phase == Phase.SCRIMMAGE and kind == PlayType.FIELD_GOAL:
            return FieldGoalSim(
                kicking,
                receiving,
                s.ball_on,
                self.rng,
                mirror,
                hold_depth=game.rules.fg_snap_depth,
                fake=name == FAKE_FIELD_GOAL,
            )
        if s.phase == Phase.TRY and kind == PlayType.PAT_KICK:
            return FieldGoalSim(
                kicking,
                receiving,
                game.try_spot(kind),
                self.rng,
                mirror,
                hold_depth=game.rules.fg_snap_depth,
                extra_point=True,
            )
        free = {
            PlayType.KICKOFF: "kickoff",
            PlayType.ONSIDE_KICK: "onside",
            PlayType.SAFETY_KICK: "safety",
        }.get(kind)
        if s.phase in (Phase.KICKOFF, Phase.SAFETY_KICK) and free:
            t = s.possession
            return KickoffSim(
                free_kick_lineup(self.offense[t], self.defense[t]),
                free_kick_lineup(self.offense[1 - t], self.defense[1 - t]),
                s.ball_on,
                self.rng,
                mirror,
                kind=free,
                landing_zone=game.rules.landing_zone,
                setup_line=game.rules.setup_line,
            )
        return None

    def _play(self, name: str, kind: PlayType, s, two_point: bool):
        named = RUN_PLAYS_BY_NAME.get(name) or PASS_PLAYS_BY_NAME.get(name)
        if named:
            return named
        if two_point:
            # Run or pass is the coach's call when he names one; otherwise
            # a coin flip between the try special and a downhill run.
            if self.rng.random() < 0.5:
                return PASS_PLAYS_BY_NAME["Two-Point Rub"]
            return RUN_PLAYS_BY_NAME["Power" if self.rng.random() < 0.5 else "Duo"]
        if kind == PlayType.RUN:
            return self._pick_run(s)
        return self._pick_pass(s)

    def _pick_run(self, s):
        """No play named: a sneak on a yard to go, otherwise any other run."""
        if s.distance <= 1 and self.rng.random() < 0.5:
            return RUN_PLAYS_BY_NAME["QB Sneak"]
        runs = [p for p in RUN_PLAYS if "short" not in p.tags]
        return runs[self.rng.integers(len(runs))]

    def _pick_pass(self, s):
        """No play named: a Hail Mary on the last snap of a half from too
        far out to throw for the end zone, otherwise any base pass."""
        last_snap = s.quarter in (2, 4) and s.clock <= 6
        if last_snap and 45 <= s.ball_on <= 75:
            return PASS_PLAYS_BY_NAME["Hail Mary"]
        return BASE_PASS_PLAYS[self.rng.integers(len(BASE_PASS_PLAYS))]


_SCRIMMAGE = (PlayType.RUN, PlayType.PASS, PlayType.KNEEL, PlayType.SPIKE)


def _try_result(result: PlayResult, to_goal: int) -> PlayResult:
    """A two-point try is good if the ball crosses the goal line."""
    gained = result.outcome in (Outcome.RUN, Outcome.PASS_COMPLETE)
    good = gained and result.yards >= to_goal
    return PlayResult(
        Outcome.TRY_GOOD if good else Outcome.TRY_FAILED,
        play_time=result.play_time,
        replay=result.replay,
    )


class PassOnlyCoach:
    """Wraps a coach so every run call becomes a pass (milestone 2 games)."""

    def __init__(self, coach):
        self.coach = coach

    def offense_call(self, game, team):
        call = self.coach.offense_call(game, team)
        if call.play_type == PlayType.RUN:
            return OffenseCall(PlayType.PASS, call.tempo, call.play_name)
        return call

    def __getattr__(self, name):
        return getattr(self.coach, name)


def _stamp(result: PlayResult, c: PlayConditions) -> PlayResult:
    """Note the play's weather on its replay, for the viewer."""
    if result.replay is not None:
        result.replay.conditions = {
            "wind": [round(c.wind[0], 2), round(c.wind[1], 2)],
            "temperature": c.temperature,
            "wet": c.wet,
            "snow": c.snow,
        }
    return result
