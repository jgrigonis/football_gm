"""The AI coordinator's play calling.

Every play in the playbook gets a weight, and one is drawn at random, so the
calls are sensible but never fully predictable (design doc, AI coordinator):

1. Start from the game plan: run/pass balance, then each play's base
   weight, with the plan's favorite concepts boosted.
2. Fit the situation: down and distance, field zone, the clock. A play that
   doesn't fit (a sneak on 2nd and 9, four verticals from the 8) gets little
   or no weight.
3. Adjust for this game: lean into concepts that are working, by success
   rate, as much as the coach's Adaptability allows.
4. Self-scout: cut the weight of calls it has leaned on lately.
5. Matchups: a hook for boosting plays that attack a ratings edge; every
   player is identical until the ratings milestone, so it is flat for now.

The coach's Play calling sharpens the draw toward the best-weighted plays.
Defense (``defense.py``) and game management from win probability
(``management.py``) come in as mixins ahead of the SimpleCoach base.
"""

import dataclasses
import functools
import math
from dataclasses import dataclass, field

from src.engine.motion import legal_call, legal_motions
from src.engine.motionfit import ai_motions
from src.engine.motionfit import load as load_motion_fit
from src.engine.plays import (
    BASE_PASS_PLAYS,
    BEATS,
    MOTION_RUNS,
    RUN_PLAYS,
    PassPlay,
    RunPlay,
)
from src.game.ai import film
from src.game.ai.defense import DefensiveCalls, down_bucket, success
from src.game.ai.management import GameManagement
from src.game.calls import OffenseCall, PlayType, Tempo
from src.game.events import EventKind
from src.game.game import Game
from src.game.simple_coach import SimpleCoach
from src.game.state import ClockStatus, GameState

Play = PassPlay | RunPlay

# Fronts too light for the personnel against them: a defense caught in one
# by a no-huddle offense that doesn't sub can't get out of it.
LIGHT_FRONTS = {"Dime": ("11", "12", "21", "22"), "Nickel": ("12", "21", "22")}
TRAP_RATE = 0.5  # chance to go no-huddle on a trapped defense, at 100 aggression
NO_SUB = 0.25  # weight on a personnel change while hurrying (it costs time)

# Plays that need room behind the defense.
DEEP = {"Four Verticals", "Deep Shot", "PA Power", "Fade", "Dagger"}
SELF_SCOUT_WINDOW = 8  # recent calls the coach remembers
# How far a defense's habits move the run/pass split: the pass share moves
# by this times (the edge of the best FILM_PASS_TOP of the passes, less
# that of the runs) on film, at 100
# adaptability, capped at FILM_PASS_CAP either way.
FILM_PASS_LEAN = 1.0
FILM_PASS_CAP = 0.3
FILM_PASS_TOP = 0.3
# How hard the offense leans toward plays that beat the calls this defense
# keeps making (the defense's own weight is FILM_WEIGHT).
OFFENSE_FILM_WEIGHT = 10.0
# ...but no single play more than e ** FILM_CAP times as likely: the film
# values a play against a defense that hasn't seen it, and one he keeps
# calling gets read (see the resolver's recognition), so he spreads his
# calls over the plays that beat it.
FILM_CAP = 1.5
# How hard a coach leans toward plays worth more on film: a play worth a
# point a snap more than his usual call here is e ** (weight * Play
# calling / 100) times as likely.
QUALITY_WEIGHT = 2.0
# Share of the AI's snaps whose play has a set motion, or a motion at the
# snap, drawn up for it (measured in league games): a play that has one uses
# it more often, so the league's motion shares come out at the plan's rates.
SET_REACH = 0.8
SNAP_REACH = 0.66


@functools.cache
def _motion_fit() -> dict:
    return load_motion_fit()


@dataclass
class GamePlan:
    """Set before kickoff by a human GM or the AI head coach."""

    pass_rate: float = 0.52  # base share of pass calls on early downs
    aggressiveness: float = 0.5  # 0 conservative .. 1 aggressive
    favorites: dict[str, float] = field(default_factory=dict)  # play -> boost
    tempo: Tempo = Tempo.NORMAL
    blitz_rate: float = 0.3
    # Share of four-man rushes that run a line game, at an even run/pass
    # guess; more on passing downs, fewer when a run is coming.
    stunt_rate: float = 0.25
    # Pre-snap motion: share of snaps with any motion (PFF 2025: 63.9% with
    # a shift or motion), and share with a man moving at the snap (22%).
    motion_rate: float = 0.64
    snap_motion_rate: float = 0.22
    # Answers to motion: the share of man calls that bump (pass him off so
    # it looks like zone), and of zone calls that disguise (a man follows a
    # few yards so it looks like man).
    bump_rate: float = 0.25
    disguise_rate: float = 0.2


@dataclass
class Personality:
    """A coach's own tendencies and ratings (1-100 like player skills)."""

    aggressiveness: float = 50.0
    pass_lean: float = 0.0  # added to the plan's pass rate (-0.15 .. 0.15)
    play_calling: float = 60.0
    clock_management: float = 60.0
    adaptability: float = 60.0


@dataclass
class Situation:
    down: int
    distance: int
    to_goal: int
    hurrying: bool
    killing_clock: bool

    @property
    def short(self) -> bool:
        return self.distance <= 3

    @property
    def long(self) -> bool:
        return self.distance >= 8


def situation_fit(play: Play, s: Situation) -> float:
    """How well ``play`` fits the situation, as a weight multiplier."""
    name = play.name
    if isinstance(play, RunPlay):
        if name == "QB Sneak":
            return 4.0 if s.distance <= 1 else 0.0
        w = 1.0
        downhill = play.scheme in ("inside_zone", "power", "duo")
        if s.short:
            w *= (
                1.5
                if downhill
                else 0.7
                if play.scheme in ("toss", "outside_zone")
                else 1.0
            )
        if s.to_goal <= 3:
            w *= 1.6 if downhill else 0.6
        if play.scheme == "draw":
            w *= 1.8 if s.long else 0.3 if s.short else 1.0
        if s.hurrying:
            w *= 1.5 if play.scheme == "draw" else 0.5
        if play.scheme == "jet":
            # A change-up: it works because it's rare.
            w *= 0.35 * (0.5 if s.short or s.to_goal <= 3 else 1.0)
        return w
    w = 1.0
    group = play.group
    if group == "quick":
        w *= 1.5 if s.short else 0.6 if s.distance >= 10 else 1.0
        w *= 1.4 if s.to_goal <= 20 else 1.0
        w *= 1.3 if s.hurrying else 1.0
    elif group == "dropback":
        w *= 1.5 if s.long else 0.6 if s.short else 1.0
        w *= 0.5 if s.to_goal <= 10 else 1.0
        w *= 1.2 if s.hurrying else 1.0
    elif group == "play_action":
        w *= 1.4 if s.down <= 2 else 0.3 if s.long else 0.8
        w *= 0.2 if s.hurrying else 1.0
    elif group == "screen":
        w *= 1.5 if s.long else 0.5 if s.short else 1.0
        w *= 0.3 if s.to_goal <= 10 else 1.0
        w *= 0.5 if s.hurrying else 1.0
    if name in DEEP:
        w *= 0.25 if s.to_goal < 25 else 1.0
        w *= 0.5 if s.killing_clock else 1.0
    return w


class Coordinator(GameManagement, DefensiveCalls, SimpleCoach):
    def __init__(
        self,
        seed: int = 0,
        plan: GamePlan | None = None,
        personality: Personality | None = None,
        playbook: list[Play] | None = None,
    ):
        super().__init__(seed)
        self.plan = plan or GamePlan()
        self.personality = personality or Personality()
        book = playbook or [*RUN_PLAYS, *MOTION_RUNS, *BASE_PASS_PLAYS]
        self.runs = [p for p in book if isinstance(p, RunPlay)]
        self.passes = [
            p for p in book if isinstance(p, PassPlay) and p.group != "situational"
        ]
        self.calls: list[str] = []  # our play calls, in order
        self.results: dict[str, list[bool]] = {}  # play -> successes
        self._pending: tuple[str, int] | None = None  # (play, team)
        self._seen = 0  # game events already read
        # The opponent's defensive calls against us, by down bucket.
        self.opp_calls: dict[str, dict[str, float]] = {}
        self.by_name = {p.name: p for p in (*self.runs, *self.passes)}
        self._keep = ""  # personnel to stay in this snap (no-huddle)
        self._trap = False  # going no-huddle to keep a light front on the field
        self._strict = False  # no personnel change at all this snap
        self._setup_defense()

    # ------------------------------------------------------------ learning

    def observe(self, game: Game, team: int) -> None:
        """Read the plays since our last call and score our own."""
        events = game.events
        for e in events[self._seen :]:
            if e.kind != EventKind.PLAY or e.play_type not in ("run", "pass"):
                continue
            if e.down == 0:
                continue  # a two-point try
            if e.team != team:
                self._observe_offense(e)
                continue
            if e.call:
                seen = self.opp_calls.setdefault(down_bucket(e.down, e.distance), {})
                seen[e.call] = seen.get(e.call, 0.0) + 1
            if self._pending is not None:
                ok = success(e.down, e.distance, e.yards) and not e.turnover
                self.results.setdefault(self._pending[0], []).append(ok)
                self._pending = None
        self._seen = len(events)

    def working(self, play: Play) -> float:
        """Lean into what's working, and away from what isn't."""
        mine = self.results.get(play.name, [])
        group = [
            ok
            for p in (*self.runs, *self.passes)
            if _family(p) == _family(play)
            for ok in self.results.get(p.name, [])
        ]
        adapt = self.personality.adaptability / 100.0
        w = 1.0
        for outcomes, scale in ((mine, 1.2), (group, 0.8)):
            n = len(outcomes)
            if n:
                rate = sum(outcomes) / n
                w *= math.exp(scale * adapt * (rate - 0.45) * n / (n + 3))
        return w

    def self_scout(self, play: Play) -> float:
        recent = self.calls[-SELF_SCOUT_WINDOW:].count(play.name)
        return 0.6**recent

    def film(self, s: GameState, names: list[str]) -> dict[str, float]:
        """Points each play gains against the calls this defense keeps
        making on this kind of down, beyond an even mix (the matchup
        table). Nothing until they show a habit."""
        bucket = down_bucket(s.down, s.distance)
        seen = self.opp_calls.get(bucket)
        return film.offense_edge(bucket, seen, names) if seen else {}

    def _film_pass_lean(self, s: GameState) -> float:
        """A defense that keeps making calls a run (or a pass) answers is
        attacked the other way, as far as the film says."""
        edge = self.film(s, [p.name for p in (*self.runs, *self.passes)])
        if not edge:
            return 0.0

        def best(pool: list) -> float:
            # The top share of each pool (its best plays are what he'd
            # call), the same share of both so the bigger pool's luckier
            # best few don't tilt it.
            vals = sorted((edge[p.name] for p in pool if p.name in edge), reverse=True)
            top = vals[: max(1, round(FILM_PASS_TOP * len(vals)))]
            return sum(top) / len(top) if top else 0.0

        adapt = self.personality.adaptability / 100.0
        lean = FILM_PASS_LEAN * adapt * (best(self.passes) - best(self.runs))
        return max(-FILM_PASS_CAP, min(FILM_PASS_CAP, lean))

    def _lean_on_strengths(self, s: GameState, weights: dict[str, float]) -> None:
        """A coordinator knows which of his plays work: lean toward the ones
        worth more than the others he could call here (the film table),
        as far as his Play calling allows."""
        values = film.play_values(down_bucket(s.down, s.distance))
        known = {n: values[n] for n in weights if n in values}
        if not known:
            return
        mean = sum(known.values()) / len(known)
        lean = QUALITY_WEIGHT * self.personality.play_calling / 100
        for n, v in known.items():
            weights[n] *= math.exp(lean * (v - mean))

    def matchup(self, play: Play) -> float:
        """Hook for attacking a ratings edge (our best receiver against
        their weakest corner). Flat until players have real ratings."""
        return 1.0

    # --------------------------------------------------------------- calls

    def situation(self, s: GameState, team: int) -> Situation:
        return Situation(
            down=s.down,
            distance=s.distance,
            to_goal=s.yards_to_goal,
            hurrying=self.hurrying(s, team),
            killing_clock=self.late(s, 300) and s.lead(team) > 0,
        )

    def pass_rate(self, game: Game, team: int) -> float:
        if self.hail_mary_snap(game.state, team):
            return 1.0
        base = super().pass_rate(game, team)
        shift = (self.plan.pass_rate - 0.52) + self.personality.pass_lean
        shift += self._film_pass_lean(game.state)
        if self._trap:
            shift -= 0.2  # run at the light box
        return min(0.95, max(0.05, base + shift))

    def weights(self, game: Game, team: int, kind: PlayType) -> dict[str, float]:
        sit = self.situation(game.state, team)
        pool = self.runs if kind == PlayType.RUN else self.passes
        out = {}
        for p in pool:
            w = situation_fit(p, sit)
            if w <= 0:
                continue
            w *= self.plan.favorites.get(p.name, 1.0)
            w *= self.working(p) * self.self_scout(p) * self.matchup(p)
            out[p.name] = w
        adapt = self.personality.adaptability / 100.0
        for name, edge in self.film(game.state, list(out)).items():
            out[name] *= math.exp(min(FILM_CAP, OFFENSE_FILM_WEIGHT * adapt * edge))
        self._lean_on_strengths(game.state, out)
        if self._keep:
            # A substitution gives the defense time to match.
            kept = {
                n: w * (1.0 if self.by_name[n].form.personnel == self._keep else NO_SUB)
                for n, w in out.items()
                if not self._strict or self.by_name[n].form.personnel == self._keep
            }
            out = kept or out
        return out

    # ------------------------------------------------------ tempo/personnel

    def _plan_tempo(self, game: Game, team: int) -> None:
        """Tempo, clock and personnel are one decision. A hurrying offense
        keeps its personnel when it can, because a substitution lets the
        defense sub too. And when the defense is in a front too light for
        our personnel, an aggressive coach goes no-huddle without subbing,
        keeping it there, and runs at it."""
        self._keep, self._trap, self._strict = "", False, False
        last = game.last_snap(team) if hasattr(game, "last_snap") else None
        if last is None or not last.personnel:
            return
        s = game.state
        hurrying = self.hurrying(s, team)
        light = last.personnel in LIGHT_FRONTS.get(last.front, ())
        if (
            light
            and not hurrying
            and s.down < 4
            and self._tempo(s, team) == Tempo.NORMAL
        ):
            rate = TRAP_RATE * self.personality.aggressiveness / 100
            self._trap = bool(self.rng.random() < rate)
        if hurrying or self._trap:
            self._keep = last.personnel
        # Late with the clock running, a sub's wait can run the clock out.
        running = s.clock_status != ClockStatus.STOPPED
        self._strict = self._trap or (hurrying and running and s.clock <= 30)

    def offense_call(self, game: Game, team: int) -> OffenseCall:
        self._plan_tempo(game, team)
        call = super().offense_call(game, team)
        trapped = self._trap and call.play_type in (PlayType.RUN, PlayType.PASS)
        self._keep, self._trap, self._strict = "", False, False
        if trapped:
            call = dataclasses.replace(call, tempo=Tempo.HURRY)
        play = self.by_name.get(call.play_name)
        if play is None and call.play_name == "Hail Mary":
            return dataclasses.replace(call, personnel="10")
        if play is not None:
            set_m, snap = self._motions(game, team, play, call)
            return dataclasses.replace(
                call,
                personnel=play.form.personnel,
                set_motion=set_m,
                snap_motion=snap,
            )
        return call

    def _motions(self, game: Game, team: int, play: Play, call) -> tuple[str, str]:
        """Motion for the call, drawn at the game plan's rates. A play built
        on motion (Jet Sweep) brings its own. A set motion costs clock time,
        so a hurrying offense with the clock running mostly skips it."""
        sets, snaps = legal_motions(play)
        drawn_up = ai_motions(_motion_fit(), play.name)
        if drawn_up is not None:
            # Only the motions drawn up for this play.
            sets = [m for m in sets if m in drawn_up[0]]
            snaps = [m for m in snaps if m in drawn_up[1]]
        if getattr(play, "snap_motion", ""):
            snaps = []  # the play's own motion goes at the snap
        rate = self.plan.motion_rate
        snap_rate = self.plan.snap_motion_rate
        # Set motion share so that sets and snap motions together make up
        # the motion rate.
        set_rate = max(0.0, 1 - (1 - rate) / max(1e-6, 1 - snap_rate))
        set_rate = min(0.95, set_rate / SET_REACH)
        if getattr(play, "snap_motion", ""):
            set_rate = 0.0
        s = game.state
        if call.tempo == Tempo.HURRY or self.hurrying(s, team):
            # With the clock running, a shift's seconds are seconds lost.
            running = s.clock_status != ClockStatus.STOPPED
            set_rate *= 0.0 if running else 0.5
        set_m = snap = ""
        if sets and self.rng.random() < set_rate:
            set_m = sets[int(self.rng.integers(len(sets)))]
        # Only some plays have a motion at the snap drawn up: those that do
        # use one more often, so the league share comes out at the rate.
        if snaps and self.rng.random() < min(0.9, snap_rate / SNAP_REACH):
            snap = snaps[int(self.rng.integers(len(snaps)))]
        set_m, snap = legal_call(play, set_m, snap)
        return set_m, snap

    # -------------------------------------------------------- at the line

    def audible(
        self, game: Game, team: int, offense: OffenseCall, defense
    ) -> OffenseCall:
        """After a set motion, the QB's read of the coverage: check out of a
        pass built for the other coverage into one from the same formation
        built for this one. How often depends on the coach's Play calling."""
        read = getattr(game, "qb_read", None)
        play = self.by_name.get(offense.play_name)
        if read not in ("man", "zone") or not isinstance(play, PassPlay):
            return offense
        if BEATS.get(play.name, read) == read:
            return offense
        better = [
            p
            for p in self.passes
            if p.formation == play.formation
            and BEATS.get(p.name) == read
            and situation_fit(p, self.situation(game.state, team)) > 0.3
        ]
        if not better:
            return offense
        if self.rng.random() >= 0.3 + 0.5 * self.personality.play_calling / 100:
            return offense
        new = better[int(self.rng.integers(len(better)))]
        set_m, snap = legal_call(new, offense.set_motion, offense.snap_motion)
        if self.calls and self.calls[-1] == play.name:
            self.calls[-1] = new.name
        if self._pending is not None and self._pending[0] == play.name:
            self._pending = (new.name, self._pending[1])
        return dataclasses.replace(
            offense,
            play_name=new.name,
            set_motion=offense.set_motion,
            snap_motion=snap if set_m == offense.set_motion else "",
        )

    @staticmethod
    def hail_mary_snap(s: GameState, team: int) -> bool:
        """The last snap of the half, too far to kick, close enough to heave."""
        return (
            s.quarter in (2, 4)
            and s.clock <= 6
            and 45 <= s.yards_to_goal <= 75
            and (s.quarter == 2 or s.lead(team) < 0)
        )

    def play_name(self, game: Game, team: int, play: PlayType) -> str:
        self.observe(game, team)
        s = game.state
        if play == PlayType.PASS and self.hail_mary_snap(s, team):
            name = "Hail Mary"
        else:
            weights = self.weights(game, team, play)
            if not weights:
                return ""
            sharp = 0.6 + self.personality.play_calling / 100 * 0.8
            names = list(weights)
            w = [weights[n] ** sharp for n in names]
            total = sum(w)
            name = names[self.rng.choice(len(names), p=[x / total for x in w])]
        self.calls.append(name)
        self._pending = (name, team)
        return name


def _family(play: Play) -> str:
    """Concept family for 'what's working': run scheme or pass group."""
    return play.scheme if isinstance(play, RunPlay) else play.group
