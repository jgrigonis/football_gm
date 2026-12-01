"""Plugs the play engine into the shared game layer.

Every snap from scrimmage (runs, passes, kneels, spikes, punts and field
goals), every try and every free kick (kickoffs, onside and safety kicks)
runs in the play engine.
"""

import numpy as np

from src.engine.conditions import CALM, PlayConditions
from src.engine.engine import PassPlaySim
from src.engine.fouls import dead_ball, live_foul, pre_snap_foul, with_penalty
from src.engine.rungame import RunPlaySim
from src.engine.kicking import FieldGoalSim, PuntSim
from src.engine.kickoff import KickoffSim
from src.engine.situational import KNEEL, SPIKE, ClockPlaySim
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
from src.game.fitness import Fitness
from src.game.roster import Roster, generated_roster
from src.game.state import Phase
from src.game.stub import StubResolver


class PlayEngineResolver:
    def __init__(
        self,
        seed: int = 0,
        rosters: tuple[Roster, Roster] | None = None,
    ):
        seeds = np.random.SeedSequence(seed).spawn(3)
        self.rng = np.random.default_rng(seeds[0])
        self.stub = StubResolver(int(seeds[1].generate_state(1)[0]), penalty_rate=0.0)
        # Each club's depth chart fills every unit it sends out.
        self.rosters = rosters or (
            generated_roster(0, seed=seed),
            generated_roster(1, seed=seed),
        )
        # Legs and health: who's tired, resting or hurt.
        self.fitness = Fitness(self.rosters, np.random.default_rng(seeds[2]))
        self.plays_run = 0
        # The last snap's setup (play, call, lineups, weather), for the
        # harvest that fits the fast engine.
        self.last: dict = {}

    def resolve(self, game, offense: OffenseCall, defense: DefenseCall) -> PlayResult:
        conditions, locked = self._before(game, offense)
        return self._run(game, offense, defense, conditions, locked)

    def _before(self, game, offense: OffenseCall):
        """The snap's weather and the rest everyone got since the last one."""
        # The day's weather; a bare game state (as in some tests) is calm.
        weather = getattr(game, "conditions", None)
        conditions = weather(self.rng) if weather else CALM
        locked = getattr(game, "locked_front", "")
        self.fitness.before_snap(game, offense.tempo.value, locked=bool(locked))
        return conditions, locked

    def _run(self, game, offense, defense, conditions, locked) -> PlayResult:
        """Play the snap out in the play engine."""
        s = game.state
        kind = offense.play_type
        kick = self._kick(game, kind, offense.play_name)
        self.last = {"conditions": conditions, "kick": kick}
        if kick is not None:
            kick.conditions = conditions
            result, _ = kick.run()
            self.plays_run += 1
            returned = kind != PlayType.FIELD_GOAL and result.return_yards != 0
            return self._after(game, _stamp(result, conditions), conditions, returned)
        scrimmage = s.phase == Phase.SCRIMMAGE and kind in _SCRIMMAGE
        two_point = s.phase == Phase.TRY and kind == PlayType.TWO_POINT
        if not (scrimmage or two_point):
            return self.stub.resolve(game, offense, defense)
        call = self._defense_call(defense, locked)
        ball_on = game.try_spot(kind) if two_point else s.ball_on
        clock_play = {PlayType.KNEEL: KNEEL, PlayType.SPIKE: SPIKE}.get(kind)
        play = clock_play or self._play(offense.play_name, kind, s, two_point)
        # The depth charts put the formation's personnel and the front's
        # package on the field.
        args = (
            call,
            self.rosters[s.possession].chart.offense(
                play.form.spots, *self.fitness.bench(s.possession)
            ),
            self.rosters[s.defense].chart.defense(
                call.front, *self.fitness.bench(s.defense)
            ),
            ball_on,
            self.rng,
        )
        self.last |= {
            "play": play,
            "call": call,
            "offense": args[1],
            "defense": args[2],
        }
        mirror = bool(self.rng.integers(2))
        if clock_play:
            sim = ClockPlaySim(kind.value, *args, mirror=mirror)
        else:
            sim_class = RunPlaySim if isinstance(play, RunPlay) else PassPlaySim
            sim = sim_class(play, *args, mirror=mirror)
        sim.conditions = conditions
        self.last["sim"] = sim
        flags = scrimmage and not clock_play  # tries and clock plays: no flags yet
        pre = pre_snap_foul(sim, offense.tempo.value, self.rng) if flags else None
        if pre is not None:
            self.plays_run += 1
            return _stamp(dead_ball(sim, pre, kind.value), conditions)
        result, _ = sim.run()
        if flags:
            result = with_penalty(result, live_foul(sim, result, self.rng))
        result = self._after(game, _stamp(result, conditions), conditions)
        self.plays_run += 1
        if two_point:
            return _try_result(result, 100 - ball_on)
        return result

    def _after(self, game, result: PlayResult, c: PlayConditions, returned=False):
        """Charge the snap to everyone's legs and note who got hurt."""
        s = game.state
        hurt = self.fitness.after_play(
            result.replay, s.possession, c.temperature, (s.quarter, s.clock), returned
        )
        if result.replay is not None:
            result.replay.injuries = [inj.to_dict() for inj in hurt]
        return result

    def _unit(self, team: int, name: str):
        return self.rosters[team].chart.unit(name, self.fitness.bench(team)[0])

    def _defense_call(self, defense: DefenseCall, locked: str):
        """The defense's call, or a random one when it names none. A defense
        locked in its package (the offense went no-huddle without subbing)
        plays the same coverage from the front it has on the field."""
        named = DEFENSE_CALLS_BY_NAME.get(defense.play_name)
        if named and (not locked or named.front == locked):
            return named
        pool = [c for c in DEFENSE_CALLS if not locked or c.front == locked]
        if named:
            pool = [c for c in pool if c.coverage == named.coverage] or pool
        return pool[self.rng.integers(len(pool))]

    def _kick(self, game, kind: PlayType, name: str = ""):
        s = game.state
        mirror = bool(self.rng.integers(2))
        k, r = s.possession, s.defense
        if s.phase == Phase.SCRIMMAGE and kind == PlayType.PUNT:
            return PuntSim(
                self._unit(k, "punt"),
                self._unit(r, "punt_return"),
                s.ball_on,
                self.rng,
                mirror,
                fake=name == FAKE_PUNT,
            )
        if s.phase == Phase.SCRIMMAGE and kind == PlayType.FIELD_GOAL:
            return FieldGoalSim(
                self._unit(k, "field_goal"),
                self._unit(r, "field_goal_block"),
                s.ball_on,
                self.rng,
                mirror,
                hold_depth=game.rules.fg_snap_depth,
                fake=name == FAKE_FIELD_GOAL,
            )
        if s.phase == Phase.TRY and kind == PlayType.PAT_KICK:
            return FieldGoalSim(
                self._unit(k, "field_goal"),
                self._unit(r, "field_goal_block"),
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
            return KickoffSim(
                self._unit(k, "kickoff"),
                self._unit(r, "kick_return"),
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
