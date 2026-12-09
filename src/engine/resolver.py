"""Plugs the play engine into the shared game layer.

Every snap from scrimmage (runs, passes, kneels, spikes, punts and field
goals), every try and every free kick (kickoffs, onside and safety kicks)
runs in the play engine.
"""

import dataclasses
import math

import numpy as np

from src.engine.conditions import CALM, PlayConditions
from src.engine.engine import PassPlaySim
from src.engine.fouls import dead_ball, live_foul, pre_snap_foul, with_penalty
from src.engine.rungame import RunPlaySim
from src.engine.kicking import FieldGoalSim, PuntSim
from src.engine.kickoff import KickoffSim
from src.engine.situational import KNEEL, SPIKE, ClockPlaySim
from src.engine.defense import DEFENSE_CALLS, DEFENSE_CALLS_BY_NAME, set_defense
from src.engine.engine import DT
from src.engine.formations import mirrored
from src.engine.motion import SET_TIME, IllegalMotion, plan
from src.engine.motionsim import qb_read
from src.engine.players import Skill
from src.engine.replay import Frame, Replay, player_rows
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


# A defense reads a play RECOGNITION_PER_SNAP seconds sooner for each time
# it has seen it in the offense's last RECOGNITION_WINDOW snaps (a play of
# the same kind, RECOGNITION_ALIKE as much), up to RECOGNITION_MAX. A QB
# gets to his reads sooner against a call the same way.
RECOGNITION_WINDOW = 10
RECOGNITION_PER_SNAP = 0.06
RECOGNITION_ALIKE = 0.4
RECOGNITION_MAX = 0.35


def _family(play) -> str:
    """Run scheme or pass group: plays a defense reads alike."""
    return getattr(play, "scheme", None) or getattr(play, "group", "")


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
        # Each offense's recent plays from scrimmage, (name, family), for
        # the defense's recognition of a play it keeps seeing.
        self.recent: tuple[list, list] = ([], [])
        # Each defense's recent calls, (name, coverage), for the offense's
        # recognition of a look it keeps seeing.
        self.recent_calls: tuple[list, list] = ([], [])
        # The last snap's setup (play, call, lineups, weather), for the
        # harvest that fits the fast engine.
        self.last: dict = {}
        # A snap shown before it's run (see ``lineup``) keeps the side of the
        # field it was shown on: (events in the game when shown, mirrored).
        self._shown: tuple[int, bool] | None = None
        self._show_rng = np.random.default_rng([seed, 99])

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
        call = _with_answer(self._defense_call(defense, locked), defense)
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
        if self._shown is not None and self._shown[0] == len(game.events):
            mirror = self._shown[1]
        self._shown = None
        if clock_play:
            sim = ClockPlaySim(kind.value, *args, mirror=mirror)
        else:
            sim_class = RunPlaySim if isinstance(play, RunPlay) else PassPlaySim
            motion = (
                offense.set_motion,
                getattr(play, "snap_motion", "") or offense.snap_motion,
            )
            sim = sim_class(
                play,
                *args,
                mirror=mirror,
                motion=motion,
                qb_read=getattr(game, "qb_read", None),
                recognition=self._recognition(s.possession, play) if scrimmage else 0.0,
            )
            if scrimmage:
                if isinstance(sim, PassPlaySim):
                    sim.read_ahead = self._read_ahead(s.defense, call)
                self._seen(s.possession, play)
                self._seen_call(s.defense, call)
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
        mp = getattr(sim, "motion", None)
        if mp is not None and mp.any:
            result = dataclasses.replace(
                result,
                set_motion=mp.set_motion.name if mp.set_motion else "",
                snap_motion=mp.snap_motion.name if mp.snap_motion else "",
            )
        result = self._after(game, _stamp(result, conditions), conditions)
        self.plays_run += 1
        if two_point:
            return _try_result(result, 100 - ball_on)
        return result

    def _recognition(self, team: int, play) -> float:
        """Seconds sooner the defense reads ``play``: it has seen the same
        play, or one of the same kind, from this offense lately."""
        recent = self.recent[team][-RECOGNITION_WINDOW:]
        family = _family(play)
        same = sum(name == play.name for name, _ in recent)
        alike = sum(fam == family and name != play.name for name, fam in recent)
        seen = same + RECOGNITION_ALIKE * alike
        return min(RECOGNITION_MAX, RECOGNITION_PER_SNAP * seen)

    def _read_ahead(self, team: int, call) -> float:
        """Seconds sooner the QB works his reads against ``call``: this
        defense has shown it, or the same coverage, lately. The same rule
        as the defense's recognition, from the other side."""
        recent = self.recent_calls[team][-RECOGNITION_WINDOW:]
        same = sum(name == call.name for name, _ in recent)
        alike = sum(cov == call.coverage and name != call.name for name, cov in recent)
        seen = same + RECOGNITION_ALIKE * alike
        return min(RECOGNITION_MAX, RECOGNITION_PER_SNAP * seen)

    def _seen_call(self, team: int, call) -> None:
        self.recent_calls[team].append((call.name, call.coverage))
        del self.recent_calls[team][:-RECOGNITION_WINDOW]

    def _seen(self, team: int, play) -> None:
        self.recent[team].append((play.name, _family(play)))
        del self.recent[team][:-RECOGNITION_WINDOW]

    def motion_seconds(self, offense: OffenseCall) -> float:
        """How long the call's set motion takes, with the set after it."""
        play = RUN_PLAYS_BY_NAME.get(offense.play_name) or PASS_PLAYS_BY_NAME.get(
            offense.play_name
        )
        if play is None or not offense.set_motion:
            return 0.0
        try:
            return plan(play.form.spots, offense.set_motion).set_seconds
        except IllegalMotion:
            return 0.0

    def show_motion(
        self, game, offense: OffenseCall, defense: DefenseCall
    ) -> dict | None:
        """The set motion as both sides watch it at the line, before the
        check: the picture (lined up, then the motion and the defense's
        answer, as frames), the motion's name and length, and what the
        offense's QB reads from it ("man", "zone" or "unsure")."""
        s = game.state
        play = RUN_PLAYS_BY_NAME.get(offense.play_name) or PASS_PLAYS_BY_NAME.get(
            offense.play_name
        )
        named = DEFENSE_CALLS_BY_NAME.get(defense.play_name)
        if play is None or named is None or s.phase != Phase.SCRIMMAGE:
            return None
        if not offense.set_motion:
            return None
        call = _with_answer(named, defense)
        key = len(game.events)
        if self._shown is None or self._shown[0] != key:
            self._shown = (key, bool(self._show_rng.integers(2)))
        rng = np.random.default_rng(self._show_rng.integers(1 << 31))
        off = self.rosters[s.possession].chart.offense(
            play.form.spots, *self.fitness.bench(s.possession)
        )
        dfn = self.rosters[s.defense].chart.defense(
            call.front, *self.fitness.bench(s.defense)
        )
        sim_class = RunPlaySim if isinstance(play, RunPlay) else PassPlaySim
        sim = sim_class(
            play,
            call,
            off,
            dfn,
            s.ball_on,
            rng,
            mirror=self._shown[1],
            motion=(offense.set_motion, ""),
        )
        if sim.motion.set_motion is None:
            return None
        read = qb_read(
            sim.motion_man,
            sim.motion_answer,
            off.players["QB"].skill(Skill.AWARENESS),
            rng,
        )
        seconds = sim.motion.set_seconds
        replay = sim.replay.to_dict()
        keys = sim.replay.presnap
        a, b = keys[0]["p"], keys[1]["p"]
        steps = max(2, round(seconds / 0.1))
        frames = []
        n = len(a) // 2
        for k in range(steps + 1):
            f = min(1.0, k / max(1, steps - round(SET_TIME / 0.1)))
            p = [round(x + (y - x) * f, 3) for x, y in zip(a, b)]
            frames.append(
                {
                    "t": round(k * 0.1, 2),
                    "p": p,
                    "b": [0] * n,
                    "ball": [0.0, 0.0, 0.0],
                    "c": -1,
                }
            )
        replay["frames"] = frames
        replay["dt"] = 0.1
        replay["events"] = []
        replay["lineup"] = "lined_up"
        replay["motion"] = sim.motion.set_motion.name
        return {
            "set": sim.motion.set_motion.name,
            "read": read,
            "seconds": seconds,
            "lineup": replay,
        }

    def lineup(
        self, game, offense: OffenseCall, defense: DefenseCall | None = None
    ) -> dict | None:
        """What the other side sees before the snap, as a one-frame replay
        for the viewer: the offense's personnel in the huddle (no defensive
        call yet), or both sides lined up (with it). The snap is then run
        from the same side of the field it was shown on."""
        s = game.state
        play = RUN_PLAYS_BY_NAME.get(offense.play_name) or PASS_PLAYS_BY_NAME.get(
            offense.play_name
        )
        if play is None or s.phase != Phase.SCRIMMAGE:
            return None
        key = len(game.events)
        if self._shown is None or self._shown[0] != key:
            self._shown = (key, bool(self._show_rng.integers(2)))
        spots = mirrored(play.form.spots) if self._shown[1] else play.form.spots
        o = self.rosters[s.possession].chart.offense(
            play.form.spots, *self.fitness.bench(s.possession)
        )
        slots, teams, players, xy = [], [], [], []
        for slot, at in spots.items():
            slots.append(slot), teams.append(0), players.append(o.players[slot])
            xy.append(at)
        call = DEFENSE_CALLS_BY_NAME.get(defense.play_name) if defense else None
        if call is None:
            # The huddle, eight yards back: who's in, not how they'll line up.
            n = len(xy)
            xy = [
                (
                    -8 + 2.2 * math.cos(2 * math.pi * k / n),
                    2.2 * math.sin(2 * math.pi * k / n),
                )
                for k in range(n)
            ]
        else:
            d = self.rosters[s.defense].chart.defense(
                call.front, *self.fitness.bench(s.defense)
            )
            for slot, at in set_defense(call, spots).spots.items():
                slots.append(slot), teams.append(1), players.append(d.players[slot])
                xy.append(at)
        replay = Replay(
            dt=DT,
            ball_on=s.ball_on,
            play="",
            coverage="",
            players=player_rows(slots, teams, players),
            frames=[
                Frame(
                    0.0,
                    [float(v) for p in xy for v in p],
                    [0] * len(xy),
                    (0.0, 0.0, 0.0),
                    -1,
                )
            ],
            personnel=play.form.personnel,
            front=call.front if call else "",
        )
        out = replay.to_dict()
        out["lineup"] = "lined_up" if call else "huddle"
        return out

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
                None,  # lines up for the kicker's foot
                hold_depth=game.rules.fg_snap_depth,
                fake=name == FAKE_FIELD_GOAL,
            )
        if s.phase == Phase.TRY and kind == PlayType.PAT_KICK:
            return FieldGoalSim(
                self._unit(k, "field_goal"),
                self._unit(r, "field_goal_block"),
                game.try_spot(kind),
                self.rng,
                None,  # lines up for the kicker's foot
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


def _with_answer(call, defense: DefenseCall):
    """The defensive call with the coach's answer to motion, when he gave
    one its coverage can play."""
    answer = getattr(defense, "motion_answer", "")
    if answer and answer in call.answers and answer != call.motion_answer:
        return dataclasses.replace(call, motion_answer=answer)
    return call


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
