"""The play engine: a tick-based sim of all 22 players (passing core).

Every tick (20 a second) runs the same steps for every player:

1. Perceive: each player sees the field as it was a moment ago, by Awareness.
2. Decide: the player's assignment picks a target point and an effort.
3. Move: steering within the player's top speed and acceleration, then
   bodies are pushed apart so nobody passes through anybody.
4. Contests: blocks (a leverage meter per rusher), sacks, the throw, the
   catch point and tackles. Ratings set the odds; the seeded RNG decides.
5. Record: positions, body states and the ball go into the replay.

Outcomes come out of the movement: separation, pressure and yards after the
catch are never rolled directly.
"""

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from src.engine.conditions import CALM, PlayConditions
from src.engine.players import Lineup, Player, Skill
from src.engine.defense import DefenseCall, Zone
from src.engine.formations import OL, mirrored
from src.engine.adjust import RouteReads
from src.engine.concepts import Concepts
from src.engine.mistakes import Mistakes
from src.engine.motionsim import PreSnapMotion
from src.engine.stunts import Stunts
from src.engine.plays import ROUTES, SCREEN_ROUTES, SIT_ROUTES, STALK, PassPlay
from src.engine.replay import Body, Frame, Replay, player_rows
from src.game.calls import Outcome, PlayResult

DT = 0.05
SIDELINE = 53.33 / 2
RADIUS = 0.42  # body radius in yards
MAX_PLAY_TIME = 14.0
GRAVITY = 10.7  # yards / s^2
TACKLE_REACH = 1.05
# A tackle try by a defender held up by a downfield block, relative to a
# free one: he sheds the block to make it.
BLOCKED_TACKLE = 0.5
# Seconds after a catch before the receiver's teammates turn into blockers.
BLOCK_TURN = 0.4

OFFENSE, DEFENSE = 0, 1
_HELP_ZONE = Zone((9.0, 0.0), 5.0)  # a man defender with nobody to cover


def _unit(v: np.ndarray) -> np.ndarray:
    n = math.hypot(v[0], v[1])
    return v / n if n > 1e-9 else np.zeros(2)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _intercept_time(rel: np.ndarray, v: np.ndarray, speed: float) -> float:
    """Seconds until a chaser at ``speed`` can meet a target at ``rel``
    (relative position) moving at ``v``; large if he never can."""
    a = float(v @ v) - speed * speed
    b = 2 * float(rel @ v)
    c = float(rel @ rel)
    if abs(a) < 1e-6:
        return -c / b if b < 0 else 9.0
    disc = b * b - 4 * a * c
    if disc < 0:
        return 9.0
    roots = [(-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)]
    good = [r for r in roots if r > 0]
    return min(good) if good else 9.0


# Long balls: a receiver tracking one runs at TRACKING of his top speed, and
# a defender in phase can play it from further away the longer it hangs
# (see phase_reach). In that extra reach he breaks it up PHASE_PBU of the
# time at most and picks it PHASE_INT; and of the contests within his
# reach, HANG_PICK_CUT of the picks become breakups at 2 s of hang.
TRACK_HANG = 1.0
TRACKING = 0.92
PHASE_HANG = 0.7
PHASE_PER_SECOND = 1.2
PHASE_MAX = 1.6
PHASE_PBU = 0.45
PHASE_INT = 0.08
HANG_PICK_CUT = 0.6
# A defender on the ball with the receiver also there comes down with it
# up to CONTEST_PICK of the time (and gets a hand on it up to 0.42).
CONTEST_PICK = 0.34
# A receiver who gets to the ball first shields it with his body: a
# defender SHIELD_MARGIN yards further from it than he is has SHIELD of his
# usual chance to break it up and SHIELD squared to pick it; the share keeps
# shrinking with more position, down to SHIELD_MAX margins' worth.
SHIELD = 0.5
SHIELD_MARGIN = 0.5
SHIELD_MAX = 1.5
# The QB's clock (seconds): this long after the concept's last downfield
# read opens he stops working the progression and takes the best he has,
# into a window as tight as CLOCK_BAR yards; CLOCK_GRACE later he throws it
# away.
CLOCK_AFTER_LAST = 0.7
CLOCK_MIN = 2.4
CLOCK_MAX = 3.4
CLOCK_GRACE = 1.4
CLOCK_BAR = -1.0
# Yards of window an average passer wants on the read he's on (a sharp one
# waits for a cleaner window, see _throw_bar).
THROW_BAR = -0.4
# Yards of window he needs to get it off with a rusher on him.
PRESSURE_BAR = -0.1
# Seconds out a free rusher has to be before the QB is about to be hit.
IMMINENT = 0.35
# Seconds out a free rusher the QB sees is when he starts throwing hot.
HOT_SEEN = 0.8
# How fast an even rusher wins against his blocker (meter units a second).
RUSH_DRIFT = 0.1
# Yards of window the QB gives up per yard of depth past 5 (and at most):
# a catch deep is worth a tighter window.
DEPTH_ALLOWANCE = 0.2
DEPTH_ALLOWANCE_MAX = 3.0
# Share of his top speed the QB expects a defender to average once he
# breaks on a throw: with real first steps, nearly all of it.
BREAK_SHARE = 0.95
# Share of a long ball's extra contest (phase_reach) the QB sees coming.
QB_PHASE_SHARE = 0.5
SHORT_SCATTER = 0.23  # yards: a throw's scatter before distance adds to it
# Extra scatter per yard of a throw past 15: the long ball sprays more.
DEEP_SCATTER = 0.035
# A deep zone defender whose deepest threat stops short comes down to
# keep SQUEEZE_CUSHION yards on him, but no shallower than SQUEEZE_DEPTH
# of his landmark's depth.
SHORT_STOP_SPEED = 1.5
SQUEEZE_CUSHION = 3.0
SQUEEZE_DEPTH = 0.55
# A man defender carries this share of his read of the receiver's velocity
# on top of running to his spot: he mirrors the man, not a point.
MIRROR = 0.25
# Seconds ahead a deep defender projects a vertical release, and of a
# receiver's vertical speed he keeps as cushion over him (past 3.5 yards).
DEEP_READ_AHEAD = 1.0
DEEP_CUSHION_LEAD = 0.8
# A pursuer expects a carrier who is barely moving to head upfield at this
# share of his top speed.
UPFIELD_GUESS = 0.4
# Blocking for a carrier: how much the blocker's own distance to a
# pursuer counts against him, next to the pursuer's distance to the ball.
BLOCK_REACH_WEIGHT = 0.5
MIN_REACTION = 0.1  # seconds: nobody reads a play faster than this


def phase_reach(hang: float) -> float:
    """Extra yards a defender can play a ball from, for its hang time."""
    return min(PHASE_MAX, PHASE_PER_SECOND * max(0.0, hang - PHASE_HANG))


@dataclass
class Ball:
    start: np.ndarray
    end: np.ndarray
    launch_t: float
    arrive_t: float
    target: int  # intended receiver
    throwaway: bool = False
    batted: bool = False  # knocked down at the line
    end_z: float = 1.2  # height it comes down to: hands, or the turf

    def position(self, t: float) -> tuple[float, float, float]:
        span = max(self.arrive_t - self.launch_t, 1e-6)
        s = min(max((t - self.launch_t) / span, 0.0), 1.0)
        xy = self.start + (self.end - self.start) * s
        peak = GRAVITY * span * span / 8
        z = 2.0 + 4 * peak * s * (1 - s) - (2.0 - self.end_z) * s
        return float(xy[0]), float(xy[1]), float(z)


class PassPlaySim(Concepts, RouteReads, Mistakes, Stunts, PreSnapMotion):
    """Runs one pass play. Build it, call run(), read result and replay."""

    # A tackled carrier keeps this share of his speed for this many seconds
    # while he goes down.
    FALL = (0.45, 0.35)
    # Log-odds of an even tackle attempt succeeding.
    TACKLE_BASE = 2.8
    # A lineman in the throwing lane right in front of the passer gets a
    # hand on about this share of balls, more when he stands taller and
    # jumps better than the passer is tall.
    BAT_CHANCE = 0.1
    # The weather on this play; the resolver sets it before run().
    conditions: PlayConditions = CALM
    recognition: float = 0.0  # kicks and other sims built without one
    # Seconds sooner the QB gets to his reads: the defense keeps showing
    # him this look (the resolver sets it).
    read_ahead: float = 0.0

    def __init__(
        self,
        play: PassPlay,
        call: DefenseCall,
        offense: Lineup,
        defense: Lineup,
        ball_on: int,
        rng: np.random.Generator,
        mirror: bool = False,
        motion: tuple[str, str] = ("", ""),
        qb_read: str | None = None,
        recognition: float = 0.0,
    ):
        self.play = play
        self.call = call
        # Seconds the defense reads this play sooner, from having seen it
        # (or its like) lately: an offense that keeps calling the same
        # thing gets read faster (see the resolver).
        self.recognition = recognition
        self.mirror = mirror
        spots = play.form.spots
        if mirror:
            spots = mirrored(spots)
        # Pre-snap motion: the set motion and the man in motion at the snap
        # (see motionsim), and what the QB read at the line, if anything.
        self.qb_read = qb_read
        spots, self.setup = self._plan_motion(call, spots, defense, motion, rng)
        self.ball_on = ball_on
        self.yards_to_goal = 100 - ball_on
        self.rng = rng

        self.slots: list[str] = []
        self.team: list[int] = []
        self.players: list[Player] = []
        start = []
        for slot, xy in spots.items():
            self.slots.append(slot)
            self.team.append(OFFENSE)
            self.players.append(offense.players[slot])
            start.append(xy)
        for slot, xy in self.setup.spots.items():
            self.slots.append(slot)
            self.team.append(DEFENSE)
            self.players.append(defense.players[slot])
            start.append(xy)
        self.n = len(self.slots)
        self.index = {slot: i for i, slot in enumerate(self.slots)}
        self.pos = np.array(start, dtype=float)
        self.vel = np.zeros((self.n, 2))
        self.history: list[np.ndarray] = [self.pos.copy()]

        p = self.players
        self.top_speed = np.array([pl.top_speed for pl in p])
        self.accel = np.array([pl.acceleration for pl in p])
        self.mass = np.array([pl.weight for pl in p])
        self.delay_ticks = [max(1, round(self.reaction(i) / DT)) for i in range(self.n)]
        self.body = [Body.RUNNING] * self.n
        self.body_until = [0.0] * self.n
        self.last_tackle_try = [-9.0] * self.n

        self.t = 0.0
        self.phase = "pocket"  # pocket -> air -> run -> dead
        self.qb = self.index["QB"]
        self.carrier = self.qb
        self.ball: Ball | None = None
        self.events: list[tuple[float, str]] = []
        self.outcome: Outcome | None = None
        self.out_of_bounds = False
        self.catch_x = 0.0
        self.tackled_at: float | None = None
        self.fumble = False
        self._start_motion()

        self._setup_routes()
        self._setup_protection()
        self._setup_concepts()
        self._setup_reads()
        self.read_idx = 0
        self.read_started = None
        self.throw_decided_at: float | None = None
        self.throw_target: int | None = None
        self.window_err: dict[int, float] = {}
        self.under_pressure = False

        self.replay = Replay(
            dt=DT,
            ball_on=ball_on,
            play=play.name,
            coverage=call.name,
            players=player_rows(self.slots, self.team, p),
            personnel=play.form.personnel,
            front=call.front,
            presnap=self._presnap_frames(),
        )
        self._record()

    # ------------------------------------------------------------- setup

    def _setup_routes(self) -> None:
        self.route_points: dict[int, list[np.ndarray]] = {}
        self.route_step: dict[int, int] = {}
        self.route_sits: dict[int, bool] = {}
        self.break_time: dict[int, float] = {}
        for slot, route in self.play.routes.items():
            if route == STALK:
                continue
            i = self.index[slot]
            x0, y0 = self.pos[i]
            out = 1.0 if y0 > 0.5 else -1.0
            if slot == self.motion.snap_mover:
                out = 1.0 if self.vel[i][1] >= 0 else -1.0  # where he's headed
            pts = []
            for dx, dout in ROUTES[route]:
                y = float(np.clip(y0 + dout * out, -SIDELINE + 1.2, SIDELINE - 1.2))
                pts.append(np.array([x0 + dx, y]))
            self.route_points[i] = pts
            self.route_step[i] = 0
            self.route_sits[i] = route in SIT_ROUTES
        self.receivers = list(self.route_points)

    def _setup_protection(self) -> None:
        setup = self.setup
        self.rushers = [self.index[r] for r in setup.rushers]
        self.engaged: dict[int, int] = {}  # rusher -> blocker
        self.meter: dict[int, float] = {}
        self.free_rushers: set[int] = set()
        self._assign_protection()
        self._setup_stunt(protect=True)
        self.reads = [
            (slot, t)
            for slot, t in self.play.reads
            if self.index.get(slot) in self.route_points
        ]
        self.man = {
            self.index[d]: self.index[r]
            for d, r in setup.man.items()
            if self.index[r] in self.route_points
        }
        # A man defender whose man stays in to block helps over the middle.
        for d, r in setup.man.items():
            if self.index[r] not in self.route_points:
                setup.zones[d] = setup.zones.get(d) or _HELP_ZONE
        self.man_cushion = {
            d: max(1.0, float(self.pos[d][0] - self.pos[r][0]))
            for d, r in self.man.items()
        }
        self.zones = {self.index[d]: z for d, z in self.setup.zones.items()}
        # Small play-to-play variation: landmarks and how hard each man runs.
        self.zone_jitter = {d: self.rng.normal(0, 0.8, 2) for d in self.zones}
        self.pace = self.rng.normal(1.0, 0.03, self.n).clip(0.92, 1.05)
        # Downfield blocks after the catch: player -> (opponent, until).
        self.run_blocks: dict[int, tuple[int, float]] = {}
        self._blow_coverage()

    def _assign_protection(self) -> None:
        """Match blockers to rushers by where they line up.

        Each lineman takes the nearest rusher to his gap; a spare lineman
        helps on the nearest rusher; a rusher left over is picked up by the
        back if he's in the backfield, and otherwise comes free.
        """
        blockers = [self.index[s] for s in OL]
        blockers += [self.index[s] for s in self.play.protect if s in self.index]
        for b in blockers:
            self.route_points.pop(b, None)
        rushers = list(self.rushers)
        # A man set deep (a back) only takes a rusher the line can't: he'd
        # meet him in the QB's lap.
        pairs = sorted(
            (
                abs(self.pos[b][1] - self.pos[r][1])
                + 0.3 * abs(self.pos[r][0])
                + 0.4 * max(0.0, -2.5 - self.pos[b][0]),
                b,
                r,
            )
            for b in blockers
            for r in rushers
        )
        self.blocker_of: dict[int, int] = {}  # rusher -> blocker
        self.rusher_of: dict[int, int] = {}  # blocker -> rusher
        for cost, b, r in pairs:
            if cost > 3.5 or b in self.rusher_of or r in self.blocker_of:
                continue
            self.blocker_of[r] = b
            self.rusher_of[b] = r
        unblocked = [r for r in rushers if r not in self.blocker_of]
        back = self.index.get("RB")
        if (
            unblocked
            and back is not None
            and back in self.route_points
            and self.play.screen != "RB"
        ):
            if self.pos[back][0] < -2:  # a back in the backfield checks first
                r = min(unblocked, key=lambda r: abs(self.pos[r][1]))
                self.blocker_of[r] = back
                self.rusher_of[back] = r
                self.route_points.pop(back)
                blockers.append(back)
                unblocked.remove(r)
        self.free_rushers.update(unblocked)
        # Someone is coming free off the snap: the QB knows, and throws hot.
        self.hot = bool(unblocked)
        # A missed pickup: he comes free, and nobody saw it coming.
        self.free_rushers.update(self._blow_protection())
        self.helpers: dict[int, int] = {}  # spare blocker -> rusher he helps on
        for b in blockers:
            if b in self.rusher_of or not self.blocker_of:
                continue
            r = min(self.blocker_of, key=lambda r: _dist(self.pos[r], self.pos[b]))
            self.helpers[b] = r
        self.blockers = blockers
        self.receivers = list(self.route_points)

    # ---------------------------------------------------------- helpers

    def skill(self, i: int, s: Skill) -> float:
        return self.players[i].skill(s)

    def reaction(self, i: int) -> float:
        """Seconds behind the play: his own reaction, less what the defense
        has learned of this play."""
        delay = self.players[i].reaction_delay
        if self.team[i] != OFFENSE:
            delay = max(MIN_REACTION, delay - self.recognition)
        return delay

    def perceived(self, i: int, j: int, extra_ticks: int = 0) -> np.ndarray:
        k = max(0, len(self.history) - 1 - self.delay_ticks[i] - extra_ticks)
        return self.history[k][j]

    def perceived_vel(self, i: int, j: int, extra_ticks: int = 0) -> np.ndarray:
        k = max(0, len(self.history) - 1 - self.delay_ticks[i] - extra_ticks)
        k0 = max(0, k - 2)
        if k == k0:
            return np.zeros(2)
        return (self.history[k][j] - self.history[k0][j]) / ((k - k0) * DT)

    def opponents(self, i: int) -> range:
        return range(11, 22) if self.team[i] == OFFENSE else range(0, 11)

    def teammates(self, i: int) -> range:
        return range(0, 11) if self.team[i] == OFFENSE else range(11, 22)

    def event(self, text: str) -> None:
        self.events.append((round(self.t, 2), text))

    def active(self, i: int) -> bool:
        return self.body[i] not in (Body.DOWN,)

    # -------------------------------------------------------------- loop

    def run(self) -> tuple[PlayResult, Replay]:
        self.event("Snap")
        while self.phase != "dead" and self.t < MAX_PLAY_TIME:
            self.tick()
        if self.phase != "dead":
            self._end_play("time")
        return self._result(), self.replay

    def tick(self) -> None:
        self.t = round(self.t + DT, 3)
        for i in range(self.n):
            if self.body[i] == Body.STUMBLING and self.t >= self.body_until[i]:
                self.body[i] = Body.RUNNING
        targets = np.zeros((self.n, 2))
        effort = np.ones(self.n)
        self.carry = {}
        for i in range(self.n):
            targets[i], effort[i] = self.decide(i)
        self.move(targets, effort)
        self.contests()
        self.history.append(self.pos.copy())
        self._record()

    # ------------------------------------------------------------ decide

    def decide(self, i: int) -> tuple[np.ndarray, float]:
        here = self.pos[i]
        if self.body[i] == Body.DOWN:
            return here, 0.0
        if self.phase == "run":
            return self._decide_run_phase(i)
        if i in self.run_blocks and self.t < self.run_blocks[i][1]:
            return here, 0.0
        if self.team[i] == OFFENSE:
            fake = self._fake_spot(i) if self.fake_until else None
            if fake is not None:
                return fake, 0.8
            if i == self.qb:
                return self._decide_qb()
            if i in self.escorts:
                return self._decide_escort(i)
            if i in self.rusher_of or i in self.helpers:
                return self._decide_blocker(i)
            if i in self.route_points:
                return self._decide_receiver(i)
            if i in self.stalkers:
                return self._decide_stalker(i)
            return here, 0.0
        if i in self.rushers:
            return self._decide_rusher(i)
        if self._bitten(i):
            return self._decide_bite(i)
        if self.phase == "air" and self._breaks_on_ball(i):
            return self.ball.end, 1.0
        if self.phase == "air" and self._rallies(i):
            # Too far to play the ball: rally to where it's going, a step
            # downfield of it so he meets the catch rather than chases it.
            end = self.ball.end
            return end + np.array([2.0 * np.sign(self.pos[i][0] - end[0]), 0.0]), 1.0
        if i in self.man:
            return self._decide_man(i)
        if i in self.zones:
            return self._decide_zone(i)
        return here, 0.0

    def _decide_qb(self) -> tuple[np.ndarray, float]:
        qb = self.qb
        here = self.pos[qb]
        spot = self._qb_spot()
        if self.phase != "pocket" or self.t < 0.9 + self.fake_until:
            return spot, 1.0
        # Slide away from a free rusher bearing down.
        threat = None
        for r in self.free_rushers:
            if self.body[r] == Body.RUNNING:
                d = _dist(self.perceived(qb, r), here)
                if d < 4.0 and (threat is None or d < threat[0]):
                    threat = (d, r)
        if threat:
            # A step or two away from him, staying in the pocket.
            away = _unit(here - self.perceived(qb, threat[1]))
            target = here + away * 1.5
            target[0] = min(max(target[0], spot[0] - 2), -3.0)
            target[1] = float(np.clip(target[1], spot[1] - 4, spot[1] + 4))
            return target, 0.35
        return spot, 0.4

    def _decide_blocker(self, i: int) -> tuple[np.ndarray, float]:
        qb_pos = self.pos[self.qb]
        if i in self.helpers:
            r = self.helpers[i]
            if r in self.engaged:
                side = np.array(
                    [-0.2, 0.9 if self.pos[r][1] > self.pos[i][1] else -0.9]
                )
                return self.pos[self.engaged[r]] + side, 1.0
            return np.array([-1.6, self.pos[i][1]]), 0.6
        r = self.rusher_of[i]
        if r in self.engaged:
            return self.pos[i], 0.0  # moved with the rusher in the block step
        if r in self.free_rushers:
            return self.pos[i], 0.3
        stunt = self._stunt_blocker(i)
        if stunt is not None:
            return stunt
        # Aim where he's going, not where he was: lead him by the time it
        # takes to see him move, so an inside move doesn't leave the
        # blocker sliding to an empty spot outside.
        rp = self.perceived(i, r)
        rp = rp + self.perceived_vel(i, r) * self.players[i].reaction_delay
        # Stay on his line to the QB, a yard in front of him, at least as
        # deep as the kick-slide has got to by now. Clamping only the depth
        # would push the spot off that line and open the inside.
        line = qb_pos - rp
        reach = math.hypot(line[0], line[1])
        along = 1.0
        depth = -1.2 - 1.6 * min(self.t, 1.0)
        if rp[0] - along * line[0] / max(reach, 1e-6) > depth and rp[0] > qb_pos[0]:
            along = (rp[0] - depth) / (rp[0] - qb_pos[0]) * reach
        target = rp + line / max(reach, 1e-6) * min(along, max(reach - 0.5, 0.0))
        return target, 0.8

    def _decide_rusher(self, i: int) -> tuple[np.ndarray, float]:
        if i in self.engaged:
            return self.pos[i], 0.0
        qb_seen = self.perceived(i, self.qb)
        if self.phase == "air":
            return self.pos[self.qb], 0.4
        stunt = self._stunt_spot(i)
        if stunt is not None:
            return stunt
        lead = self.perceived_vel(i, self.qb) * 0.3
        return qb_seen + lead, 1.0

    def _decide_receiver(self, i: int) -> tuple[np.ndarray, float]:
        if self.slots[i] == "RB" and self.t < self.play.rb_release_time:
            y = self.pos[i][1]
            return np.array([-4.3, y]), 0.3
        if self.phase == "air" and self.ball and i == self.ball.target:
            look = self.players[i].reaction_delay * 0.6
            if i in self.other_route:
                look += 0.45  # he wasn't expecting it there
            if self.t >= self.ball.launch_t + look:
                # Attack the ball: run through the catch point, don't pull up
                # short of it.
                end = self.ball.end
                to = end - self.pos[i]
                # Tracking a long ball over his shoulder costs him a step: a
                # man running with him, playing through his hands, closes.
                hang = self.ball.arrive_t - self.ball.launch_t
                effort = TRACKING if hang > TRACK_HANG else 1.0
                if math.hypot(to[0], to[1]) > 1.0:
                    return end + _unit(to) * 2.0, effort
                return end, effort
        self._check_adjust(i)
        pts = self.route_points[i]
        step = self.route_step[i]
        if (
            self.route_sits[i]
            and step == len(pts) - 2
            and _dist(pts[-2], pts[-1]) < 2.0
            and _dist(self.pos[i], pts[-2]) < 3.0
        ):
            # Settling into a sit: throttle down into the spot rather than
            # running through the stem at full speed.
            self.route_step[i] = step = len(pts) - 1
            self.break_time[i] = self.t
        target = pts[step]
        if _dist(self.pos[i], target) < 0.9 and step < len(pts) - 1:
            self.route_step[i] = step + 1
            self.break_time[i] = self.t
            target = pts[step + 1]
        step = self.route_step[i]
        if step == len(pts) - 1:
            if self.route_sits[i]:
                if _dist(self.pos[i], target) < 0.6:
                    return target, 0.0
            elif len(pts) > 1:
                # The last leg keeps going: run through its end point.
                target = target + _unit(pts[-1] - pts[-2]) * 10.0
                target[1] = float(np.clip(target[1], -SIDELINE + 1.0, SIDELINE - 1.0))
        target = target.copy()
        target[0] = min(target[0], self.yards_to_goal + 8)
        return target, 1.0

    def _man_extra_delay(self, receiver: int, defender: int) -> int:
        """Route running buys separation: a late read at the break."""
        motion = self._motion_delay(defender)  # trailing a man in motion
        bt = self.break_time.get(receiver)
        if bt is None or self.t - bt > 0.6:
            return motion
        edge = self.skill(receiver, Skill.ROUTE_RUNNING) - self.skill(
            defender, Skill.MAN_COVERAGE
        )
        return motion + max(0, round((0.22 + edge * 0.006) / DT))

    def _decide_man(self, i: int) -> tuple[np.ndarray, float]:
        r = self.man[i]
        extra = self._man_extra_delay(r, i)
        rp = self.perceived(i, r, extra)
        rv = self.perceived_vel(i, r, extra)
        lead = rp + rv * 0.4
        # Inside leverage, and stay on top: keep a cushion that shrinks as
        # the play goes on, and don't come downhill before he gets close.
        inside = -1.0 if rp[1] > 0 else 1.0
        if abs(rp[1]) < 3:
            inside = 0.0
        # Start with the alignment's cushion and give it up gradually; never
        # come downhill at a receiver who is still coming at him.
        cushion = max(1.0, self.man_cushion[i] - 2.0 * self.t)
        x = max(lead[0] + cushion, self.pos[i][0] - 0.3)
        if rv[0] < 2.0 and self.t > 1.0:
            x = lead[0] + cushion
        # He mirrors the man's feet rather than running to a spot: his read
        # of the receiver's velocity carries him, and the spot corrects it.
        self.carry[i] = rv * MIRROR
        return np.array([x, lead[1] + inside * 0.9]), 1.0

    def _decide_zone(self, i: int) -> tuple[np.ndarray, float]:
        z = self.zones[i]
        lm = np.array(z.landmark, dtype=float) + self.zone_jitter[i]
        if self.t < 0.5:
            return lm, 1.0
        best = None
        for r in self.receivers:
            if self.slots[r] == "RB" and self.t < self.play.rb_release_time:
                continue
            rp = self.perceived(i, r)
            # A deep zone on one side runs all the way to the sideline.
            to_sideline = z.deep and abs(lm[1]) > 3 and rp[1] * lm[1] > 0
            outside = to_sideline and abs(rp[1]) > abs(lm[1])
            if abs(rp[1] - lm[1]) > z.width and not outside:
                continue
            if z.deep:
                # A man releasing vertically is a deep threat a second early.
                ahead = rp[0] + max(self.perceived_vel(i, r)[0], 0.0) * DEEP_READ_AHEAD
                if ahead < lm[0] - 9:
                    continue
                score = rp[0]  # the deepest threat
            else:
                # Under zones carry a vertical route a few yards past them.
                if not -7 <= rp[0] - lm[0] <= 11:
                    continue
                score = -_dist(rp, lm)
            if best is None or score > best[0]:
                best = (score, r, rp)
        if best is None:
            return lm, 0.8
        rp = best[2]
        rv = self.perceived_vel(i, best[1])
        if z.deep:
            over = rp[0] + 3.5 + max(rv[0], 0.0) * DEEP_CUSHION_LEAD
            if rv[0] < SHORT_STOP_SPEED and self.t > 1.0 and rp[0] < lm[0] - 6:
                # The deepest man in his area has stopped short (a hitch, a
                # curl): with nobody else going deep there, he stops bailing
                # and squeezes down on him, keeping a cushion.
                depth = max(over + SQUEEZE_CUSHION, lm[0] * SQUEEZE_DEPTH)
            else:
                depth = max(lm[0], over)
            target = np.array([depth, lm[1] + 0.6 * (rp[1] + rv[1] * 0.4 - lm[1])])
        else:
            target = lm + 0.7 * (rp + rv * 0.3 - lm)
        return target, 1.0

    def _breaks_on_ball(self, i: int) -> bool:
        b = self.ball
        if b is None or b.throwaway:
            return False
        delay = self.reaction(i)
        if i in self.zones:
            delay -= (self.skill(i, Skill.ZONE_COVERAGE) - 50) * 0.002
        if self.t < b.launch_t + delay:
            return False
        remaining = b.arrive_t - self.t
        need = max(0.0, _dist(self.pos[i], b.end) - 1.0) / self.top_speed[i]
        return need <= remaining + 0.6

    def _rallies(self, i: int) -> bool:
        b = self.ball
        if b is None or b.throwaway or b.target < 0:
            return False
        if self.t < b.launch_t + self.reaction(i):
            return False
        return _dist(self.pos[i], b.end) < 25.0

    def _decide_run_phase(self, i: int) -> tuple[np.ndarray, float]:
        c = self.carrier
        if i == c:
            return self._decide_carrier(i)
        if i in self.run_blocks:
            opp, until = self.run_blocks[i]
            if self.t < until:
                return self.pos[i], 0.0
            del self.run_blocks[i]
        if self.team[i] != self.team[c]:
            cp = self.perceived(i, c)
            cv = self._expected_run(c, self.perceived_vel(i, c))
            here = self.pos[i]
            if _dist(here, self.pos[c]) < 3.0:
                # Up close a defender plays the body in front of him.
                aim = self.pos[c] + self._expected_run(c, self.vel[c]) * 0.15
            else:
                # Take a pursuit angle: run to where he'll be, allowing for
                # seeing him a moment late.
                cp = cp + cv * self.reaction(i)
                t_hit = _intercept_time(cp - here, cv, self.top_speed[i])
                aim = cp + cv * min(t_hit, 2.5)
            # Run through the spot, not to it: a chaser who eases up as he
            # nears a moving target never closes the last few yards.
            return here + _unit(aim - here) * max(_dist(aim, here), 9.0), 1.0
        # Teammates of the carrier block a pursuer in front of him: one they
        # can get to, nearest his path. A man chasing from behind is left
        # alone; a block there is a block in the back.
        if i in self._convoy():
            j = self._convoy_targets().get(i)
            if j is not None:
                return self.pos[j] + _unit(self.pos[c] - self.pos[j]) * 0.8, 1.0
        d_c = 1.0 if self.team[c] == OFFENSE else -1.0
        best = None
        for j in self.opponents(i):
            if self.body[j] != Body.RUNNING:
                continue
            d = _dist(self.pos[j], self.pos[c])
            if d >= 12 or (self.pos[j][0] - self.pos[c][0]) * d_c < -0.5:
                continue
            score = d + BLOCK_REACH_WEIGHT * _dist(self.pos[j], self.pos[i])
            if best is None or score < best[0]:
                best = (score, j)
        if best is None:
            return self.pos[c], 0.5
        j = best[1]
        return self.pos[j] + _unit(self.pos[c] - self.pos[j]) * 0.8, 1.0

    def _expected_run(self, c: int, vel: np.ndarray) -> np.ndarray:
        """Where a pursuer expects the carrier to go: his current velocity,
        but a man who has just caught it or is barely moving is going to
        turn upfield, so the pursuer keeps leverage on that instead of
        running at where he stands."""
        d = 1.0 if self.team[c] == OFFENSE else -1.0
        speed = math.hypot(vel[0], vel[1])
        settled = min(1.0, speed / max(self.top_speed[c] * 0.7, 1e-6))
        upfield = np.array([d * self.top_speed[c] * UPFIELD_GUESS, 0.0])
        return vel * settled + upfield * (1 - settled)

    def _decide_carrier(self, i: int) -> tuple[np.ndarray, float]:
        if self.body[i] == Body.TACKLING:
            return self.pos[i] + self.vel[i] * 0.3, 0.5
        d = 1.0 if self.team[i] == OFFENSE else -1.0
        here = self.pos[i]
        steer = np.array([d * 1.0, 0.0])
        # Bend away from defenders ahead of him; Elusiveness and Vision set
        # how sharply he reads and avoids them.
        skill = (self.skill(i, Skill.ELUSIVENESS) + self.skill(i, Skill.VISION)) / 120
        for j in self.opponents(i):
            if self.body[j] in (Body.DOWN, Body.ENGAGED):
                continue
            seen = self.perceived(i, j)
            off = here - seen
            dist = math.hypot(*off)
            ahead = (seen[0] - here[0]) * d
            if dist > 6 or ahead < -0.5:
                continue
            w = ((6 - dist) / 6) ** 2
            lateral = np.array([0.0, np.sign(off[1]) or 1.0])
            steer += lateral * w * 0.6 * skill
        if abs(here[1]) > SIDELINE - 4:
            steer[1] -= np.sign(here[1]) * 0.6
        if steer[0] * d < 0.25:
            steer[0] = 0.25 * d
        return here + _unit(steer) * 9.0, 1.0

    # -------------------------------------------------------------- move

    def move(self, targets: np.ndarray, effort: np.ndarray) -> None:
        for i in range(self.n):
            if self.body[i] == Body.DOWN:
                self.vel[i] = 0
                continue
            if i in self.engaged or i in self.engaged.values():
                continue  # pass-pro pairs move in the block step
            vmax = self.top_speed[i] * effort[i] * self.pace[i]
            if self.body[i] == Body.STUMBLING:
                vmax *= 0.35
            elif self.body[i] == Body.ENGAGED:
                vmax *= 0.25
            if i == self.carrier and self.phase == "run":
                vmax *= 0.95  # running with the ball costs a step
            to = targets[i] - self.pos[i]
            d = math.hypot(to[0], to[1])
            if d < 0.05 or vmax <= 0:
                want = np.zeros(2)
            else:
                # Brake a little under full deceleration so a player
                # pulling up stops on his spot instead of a stride past it.
                speed = min(vmax, math.sqrt(1.4 * self.accel[i] * d))
                want = to / d * speed
            m = self.__dict__.get("carry", {}).get(i)
            if m is not None:
                want = want + m
                w = math.hypot(want[0], want[1])
                if w > vmax:
                    want *= vmax / w
            dv = want - self.vel[i]
            agility = 0.7 + 0.006 * self.skill(i, Skill.AGILITY)
            limit = self.accel[i] * agility * DT * self.conditions.footing
            n = math.hypot(dv[0], dv[1])
            if n > limit:
                dv *= limit / n
            self.vel[i] += dv
            self.pos[i] += self.vel[i] * DT
        self._separate_bodies()

    def _separate_bodies(self) -> None:
        pos = self.pos
        diff = pos[:, None, :] - pos[None, :, :]
        d = np.hypot(diff[..., 0], diff[..., 1])
        close = np.argwhere(np.triu(d < 2 * RADIUS, 1))
        paired = set()
        for r, b in self.engaged.items():
            paired.add((min(r, b), max(r, b)))
        for i, j in close:
            if (i, j) in paired:
                continue
            if self.body[i] == Body.DOWN or self.body[j] == Body.DOWN:
                continue
            if self.phase == "run" and self.carrier in (i, j):
                other = j if i == self.carrier else i
                if self.team[other] != self.team[self.carrier] and self.body[other] in (
                    Body.RUNNING,
                    Body.STUMBLING,
                ):
                    continue  # contact with the carrier is a tackle contest
            overlap = 2 * RADIUS - d[i, j]
            u = diff[i, j] / d[i, j] if d[i, j] > 1e-6 else np.array([0.0, 1.0])
            mi, mj = self.mass[i], self.mass[j]
            pos[i] += u * overlap * mj / (mi + mj)
            pos[j] -= u * overlap * mi / (mi + mj)

    # ---------------------------------------------------------- contests

    def contests(self) -> None:
        if self.phase in ("pocket", "air"):
            self._blocks()
            self._concept_contests()
        if self.phase == "pocket":
            self._sack_check()
            if self.phase == "pocket":
                self._qb_decision()
        if self.phase == "air" and self.t >= self.ball.arrive_t:
            self._catch_point()
        if self.phase == "run":
            self._run_contests()

    def _blocks(self) -> None:
        qb_pos = self.pos[self.qb]
        release = self.ball is not None and self.t > self.ball.launch_t + 0.4
        for r in self.rushers:
            if r in self.free_rushers:
                continue
            b = self.blocker_of[r]
            if r not in self.engaged:
                if release:
                    continue
                if _dist(self.pos[r], self.pos[b]) < 1.15:
                    self.engaged[r] = b
                    self.meter[r] = self.meter_start.pop(r, 0.0)
                    self.body[r] = self.body[b] = Body.ENGAGED
                elif self._got_past(r, b, qb_pos):
                    # He beat the set before contact: nobody is blocking him.
                    self.free_rushers.add(r)
                    self.event(f"{self.slots[r]} beats {self.slots[b]} off the snap")
                continue
            if release:
                del self.engaged[r]
                self.body[r] = self.body[b] = Body.RUNNING
                self.free_rushers.add(r)
                continue
            rush = (
                0.6 * self.skill(r, Skill.PASS_RUSH)
                + 0.2 * self.skill(r, Skill.STRENGTH)
                + 0.2 * self.skill(r, Skill.SPEED)
            )
            block = (
                0.6 * self.skill(b, Skill.PASS_BLOCKING)
                + 0.25 * self.skill(b, Skill.STRENGTH)
                + 0.15 * self.skill(b, Skill.AGILITY)
            )
            if any(
                h_r == r and _dist(self.pos[h], self.pos[r]) < 2.2
                for h, h_r in self.helpers.items()
            ):
                block *= 1.3
            # A bull rush: weight tells, as it does at the point of attack.
            rush += 0.04 * (self.mass[r] - self.mass[b])
            drift = RUSH_DRIFT + (rush - block) * 0.012
            m = self.meter[r] + drift * DT + 0.45 * math.sqrt(DT) * self.rng.normal()
            m = max(m, -1.0)
            self.meter[r] = m
            if m >= 1.0:
                del self.engaged[r]
                self.free_rushers.add(r)
                self.body[r] = Body.RUNNING
                # He wins with a move, so he comes out of it at full speed.
                self.vel[r] = _unit(qb_pos - self.pos[r]) * self.top_speed[r]
                self.body[b] = Body.STUMBLING
                self.body_until[b] = self.t + 0.5
                self.event(f"{self.slots[r]} beats {self.slots[b]}")
                continue
            # The pair drifts toward the QB as the rusher pushes the pocket.
            toward = _unit(qb_pos - self.pos[r])
            push = 0.4 + 1.3 * max(m, 0.0)
            self.vel[r] = toward * push
            self.pos[r] += self.vel[r] * DT
            # The blocker stays square in front of him, sliding there no
            # faster than he can move.
            spot = self.pos[r] + toward * 0.95
            step = spot - self.pos[b]
            n = math.hypot(step[0], step[1])
            limit = self.top_speed[b] * DT
            if n > limit:
                step *= limit / n
            self.vel[b] = step / DT
            self.pos[b] += step

    def _got_past(self, r: int, b: int, qb_pos: np.ndarray) -> bool:
        """The rusher is nearer the QB than his blocker, and close to him."""
        to_qb_r = _dist(self.pos[r], qb_pos)
        return to_qb_r < 3.5 and to_qb_r < _dist(self.pos[b], qb_pos) - 0.3

    def _sack_check(self) -> None:
        qb = self.qb
        for r in self.free_rushers:
            if self.body[r] != Body.RUNNING:
                continue
            if _dist(self.pos[r], self.pos[qb]) > 1.4:  # arm's length, or a dive
                continue
            p = self._tackle_probability(r, qb)
            if self.rng.random() < p:
                self.event(f"{self.slots[r]} sacks the QB")
                self.outcome = Outcome.SACK
                self.body[r] = self.body[qb] = Body.DOWN
                self._end_play("sack")
                return
            self.body[r] = Body.STUMBLING
            self.body_until[r] = self.t + 0.7
            self.event(f"QB escapes {self.slots[r]}")

    def _pressure_time(self) -> float:
        """Seconds until the nearest free rusher he can see gets to him.

        He sees rushers in front of where he's looking; one coming from
        his blind side he only feels when he's nearly there.
        """
        qb = self.qb
        best = 9.0
        reads = self.reads
        if reads:
            look = reads[min(self.read_idx, len(reads) - 1)][0]
            facing = _unit(self.pos[self.index[look]] - self.pos[qb])
        else:
            facing = np.array([1.0, 0.0])
        for r in self.free_rushers:
            if self.body[r] != Body.RUNNING:
                continue
            seen = self.perceived(qb, r)
            d = _dist(seen, self.pos[qb])
            if float(_unit(seen - self.pos[qb]) @ facing) < 0.2 and d > 1.8:
                continue
            best = min(best, max(0.0, d - 0.95) / self.top_speed[r])
        return best

    def _qb_decision(self) -> None:
        qb = self.qb
        if self.throw_decided_at is not None:
            if self.t >= self.throw_decided_at + self._release_time():
                self._throw(self.throw_target)
            return
        if self._screen_decision():
            return
        pressure = self._pressure_time()
        if not self.hot and pressure < HOT_SEEN and self.t > 0.3:
            # A man he sees coming free: he goes to his hot read.
            self.hot = True
        hurry = 0.55 if self.hot else 1.0
        # A look he has seen lately: he knows where he's going sooner.
        seen = self.t + self.read_ahead
        first = min((rt for _, rt in self.reads), default=0.7)
        if seen < min(0.7, first) * hurry:
            return
        self.under_pressure = pressure < 0.6 or self.hot
        reads = self.reads
        available = [(slot, rt) for slot, rt in reads if seen >= rt * hurry]
        if not available:
            return
        if self.read_idx < len(reads):
            slot, rt = reads[self.read_idx]
            if seen >= rt * hurry:
                if self.read_started is None:
                    self.read_started = self.t
                r = self.index[slot]
                if self._judged(r) >= self._throw_bar() - self._depth_allowance(r):
                    self._decide_throw(r)
                    return
                if self.t - self.read_started > 0.45:
                    self.read_idx += 1
                    self.read_started = None
        clock = self._clock()
        if self.under_pressure or self.read_idx >= len(reads) or self.t > clock:
            # Under pressure he only has time for the read he's on and the
            # next one; once through the progression he takes the best.
            if self.under_pressure and self.read_idx < len(reads) and self.t <= clock:
                # The read he's on and the next one.
                near = {s for s, _ in reads[self.read_idx : self.read_idx + 2]}
                options = [(s, t) for s, t in available if s in near]
            else:
                options = available
            best = max(
                (
                    (
                        self._judged(self.index[s])
                        + self._depth_allowance(self.index[s]),
                        self.index[s],
                    )
                    for s, _ in options
                ),
                key=lambda c: c[0],
                default=(-99.0, -1),
            )
            bar = PRESSURE_BAR if self.under_pressure else -0.6
            if self.t > clock:
                bar = CLOCK_BAR  # time's up: he'll fit it into a tighter window
            # About to be hit: he gets rid of it, to the best he has if it's
            # anywhere near open, or out of bounds. Composure decides how
            # often he sees it coming in time.
            imminent = pressure < IMMINENT and self.rng.random() < (
                0.25 + 0.006 * self.skill(qb, Skill.COMPOSURE)
            )
            if imminent:
                bar = min(bar, CLOCK_BAR)
            if best[0] >= bar:
                self._decide_throw(best[1])
            elif (
                imminent
                or self.t > clock + CLOCK_GRACE
                or (
                    self.under_pressure
                    and self.rng.random()
                    < (0.008 + 0.0002 * self.skill(qb, Skill.COMPOSURE))
                )
            ):
                self._throw_away()

    def _clock(self) -> float:
        """The clock in the QB's head: once it runs out he stops working
        the progression, takes the best he has (often the checkdown) and,
        a beat later, throws it away. It runs a beat past the concept's
        last downfield read; a sharp QB keeps it tighter."""
        last = max((rt for s, rt in self.reads if s != "RB"), default=1.0)
        clock = min(CLOCK_MAX, max(CLOCK_MIN, last + CLOCK_AFTER_LAST))
        return clock - (self.skill(self.qb, Skill.AWARENESS) - 60) * 0.004

    def _judged(self, r: int) -> float:
        """The window as the QB judges it: the real cushion plus his error
        on this read, which shrinks with Awareness. One error per receiver
        per play, so a long look doesn't give him many chances to misjudge."""
        err = self.window_err.get(r)
        if err is None:
            sd = 0.3 + (100 - self.skill(self.qb, Skill.AWARENESS)) * 0.012
            err = self.window_err[r] = float(self.rng.normal(0, sd))
        return self._cushion(r) + err

    def _depth_allowance(self, r: int) -> float:
        """A tighter window is worth throwing into the further downfield
        the receiver is: an incompletion costs a down, a catch there is a
        big gain."""
        depth = float(self.pos[r][0])
        return min(DEPTH_ALLOWANCE_MAX, max(0.0, depth - 5.0) * DEPTH_ALLOWANCE)

    def _throw_bar(self) -> float:
        # Higher Awareness waits for a cleaner window.
        return THROW_BAR + (self.skill(self.qb, Skill.AWARENESS) - 50) * 0.01

    def _release_time(self) -> float:
        return 0.12 + (100 - self.skill(self.qb, Skill.RELEASE)) * 0.003

    def _ball_speed(self, dist: float) -> float:
        v = 17.0 + 0.13 * self.skill(self.qb, Skill.ARM_STRENGTH)
        loft = 1 - 0.3 * min(1.0, max(0.0, dist - 18) / 30)
        return v * loft

    def _aim(
        self, r: int, seen_by: int, releasing: bool = False
    ) -> tuple[np.ndarray, float]:
        """Where to put the ball for receiver ``r``, and the flight time.

        Deciding, the QB allows for his release still to come; ``releasing``
        means the ball is leaving his hand now."""
        qb_pos = self.pos[self.qb]
        # The QB sees him a moment late, so he leads by that much more.
        seen_late = self.players[seen_by].reaction_delay
        rp = self.perceived(seen_by, r)
        rv = self.perceived_vel(seen_by, r)
        rp = rp + rv * seen_late
        if releasing:
            # Throwing with anticipation: a QB who knows the route puts it
            # where the receiver is going, not only where he was seen.
            w = 0.1 + 0.006 * self.skill(self.qb, Skill.AWARENESS)
            if self.play.routes.get(self.slots[r]) in SCREEN_ROUTES:
                w = 1.0  # a designed throw behind the line: he knows the spot
            rp = w * self.pos[r] + (1 - w) * rp
            rv = w * self.vel[r] + (1 - w) * rv
        settling = (
            self.route_sits.get(r)
            and self.route_step.get(r, 0) == len(self.route_points[r]) - 1
        )
        spot = self.route_points[r][-1] if settling else None
        if settling and float((spot - rp) @ rv) <= 0:
            # Past his spot: throw to where he'll pull up.
            speed = math.hypot(rv[0], rv[1])
            rp = rp + rv * speed / (2 * self.accel[r])
            rv = np.zeros(2)
            spot = None
        expected = self._expected_spot(r)
        if expected is not None:
            # He and the QB read the coverage differently: the ball goes
            # where the QB thinks he's going.
            rp, rv, spot = expected
        flight = 0.3
        aim = rp
        release = 0.0 if releasing else self._release_time()
        for _ in range(3):
            aim = rp + rv * (flight + release)
            if spot is not None and _dist(rp, aim) >= _dist(rp, spot):
                aim = spot.copy()  # he'll be sitting in his spot by then
            aim[1] = float(np.clip(aim[1], -SIDELINE + 0.8, SIDELINE - 0.8))
            aim[0] = min(aim[0], self.yards_to_goal + 9)
            dist = _dist(aim, qb_pos)
            flight = dist / self._ball_speed(dist)
        return aim, flight

    def _cushion(self, r: int) -> float:
        """Yards of room the receiver should have when the ball arrives.

        Each defender is projected along his current path to the arrival
        time, then given the ground he can make up after he reacts to the
        throw. Defenders under the throwing lane narrow the window.
        """
        qb = self.qb
        aim, flight = self._aim(r, qb)
        arrive = flight + self._release_time()
        # A long ball gives the defense time; the QB allows for part of it.
        extra = QB_PHASE_SHARE * phase_reach(flight)
        qb_pos = self.pos[qb]
        seg = aim - qb_pos
        seg_len2 = float(seg @ seg) or 1e-6
        best = 99.0
        lane_penalty = 0.0
        for j in range(11, 22):
            if self.body[j] == Body.DOWN:
                continue
            dp = self.perceived(qb, j)
            dv = self.perceived_vel(qb, j)
            react = self.reaction(j) + 0.1
            window = max(0.0, arrive - react)
            # Either he keeps running his path and adjusts late, or he
            # breaks straight for the spot once he reads the throw.
            ahead = dp + dv * arrive
            follow = _dist(ahead, aim) - self.top_speed[j] * window * 0.5
            breaks = _dist(dp, aim) - self.top_speed[j] * window * BREAK_SHARE
            best = min(best, min(follow, breaks) - self.players[j].reach - extra)
            if j in self.rushers:
                continue
            rel = dp - qb_pos
            s = float(rel @ seg) / seg_len2
            if 0.2 < s < 0.85:
                perp = abs(seg[0] * rel[1] - seg[1] * rel[0]) / math.sqrt(seg_len2)
                if perp < 1.2:
                    lane_penalty = max(lane_penalty, 1.5 * (1.2 - perp))
        return best - lane_penalty

    def _decide_throw(self, r: int) -> None:
        self.throw_decided_at = self.t
        self.throw_target = r

    def _throw(self, r: int) -> None:
        qb = self.qb
        aim, flight = self._aim(r, qb, releasing=True)
        dist = _dist(aim, self.pos[qb])
        acc_skill = (
            self.skill(qb, Skill.SHORT_ACCURACY)
            if dist < 15
            else self.skill(qb, Skill.DEEP_ACCURACY)
        )
        sd = SHORT_SCATTER + dist * (0.03 + (70 - acc_skill) * 0.0006)
        sd += max(0.0, dist - 15) * DEEP_SCATTER  # the long ball sprays more
        if self.under_pressure:
            sd *= 1.0 + (100 - self.skill(qb, Skill.COMPOSURE)) * 0.01
        sd = math.hypot(sd, self.conditions.throw_scatter(dist))
        aim = aim + self.rng.normal(0, sd, 2)
        aim = aim + np.array(self.conditions.pass_drift(flight))
        dist = _dist(aim, self.pos[qb])
        flight = dist / self._ball_speed(dist)
        self.ball = Ball(
            start=self.pos[qb].copy(),
            end=aim,
            launch_t=self.t,
            arrive_t=self.t + flight,
            target=r,
        )
        self.phase = "air"
        self.carrier = -1
        self.event(f"Pass to {self.slots[r]}, {dist:.0f} yards in the air")
        self._batted(qb, aim)

    def _batted(self, qb: int, aim: np.ndarray) -> None:
        """A rusher in the lane just in front of the passer may knock the
        ball down: height and a good jump against the passer's height."""
        start = self.pos[qb]
        line = aim - start
        n = math.hypot(line[0], line[1])
        if n < 1e-6:
            return
        line = line / n
        for j in range(11, 22):
            if self.body[j] not in (Body.ENGAGED, Body.RUNNING):
                continue
            rel = self.pos[j] - start
            along = float(rel @ line)
            perp = abs(line[0] * rel[1] - line[1] * rel[0])
            if not (0.6 < along < 3.0 and perp < 0.8):
                continue
            p = self.players[j]
            edge = (p.height - self.players[qb].height) + (
                p.skill(Skill.JUMPING) - 60
            ) * 0.1
            if self.rng.random() < self.BAT_CHANCE * math.exp(0.15 * edge):
                end = self.pos[j] + line * 0.5
                self.ball = dataclasses.replace(
                    self.ball,
                    end=end,
                    arrive_t=self.t + 0.15,
                    batted=True,
                    end_z=2.6,
                )
                self.event(f"Batted down by {self.slots[j]}")
                return

    def _throw_away(self) -> None:
        qb = self.qb
        side = 1.0 if self.pos[qb][1] >= 0 else -1.0
        end = np.array([self.pos[qb][0] + 12, side * (SIDELINE + 3)])
        dist = _dist(end, self.pos[qb])
        self.ball = Ball(
            start=self.pos[qb].copy(),
            end=end,
            launch_t=self.t,
            arrive_t=self.t + dist / self._ball_speed(dist),
            target=-1,
            throwaway=True,
        )
        self.phase = "air"
        self.carrier = -1
        self.event("Thrown away")

    def _catch_point(self) -> None:
        b = self.ball
        if b.throwaway or b.batted:
            self.outcome = Outcome.PASS_INCOMPLETE
            self._end_play("incomplete")
            return
        land = b.end
        r = b.target
        if abs(land[1]) > SIDELINE or land[0] > self.yards_to_goal + 10:
            self.outcome = Outcome.PASS_INCOMPLETE
            self.event("Out of reach")
            self._end_play("incomplete")
            return
        d_r = _dist(self.pos[r], land)
        reach_r = self.players[r].reach
        in_reach = d_r <= reach_r
        defenders = sorted(
            (
                (_dist(self.pos[j], land), j)
                for j in range(11, 22)
                if self.body[j] in (Body.RUNNING, Body.STUMBLING)
            ),
        )
        # The longer the ball hangs, the more time a defender in phase has
        # to find it and get a hand in.
        hang = b.arrive_t - b.launch_t
        extra = phase_reach(hang)
        for dj, j in defenders:
            reach_j = self.players[j].reach
            if dj > reach_j + extra:
                break
            bs = self.skill(j, Skill.BALL_SKILLS) / 60
            if dj > reach_j:
                # In phase but not on top of it: he gets a hand in now and
                # then, and rarely comes down with it.
                q = 1 - (dj - reach_j) / extra
                p_int, p_def = PHASE_INT * q * bs, PHASE_PBU * q * bs
            else:
                # A ball that hangs is easier to get a hand on than to
                # catch: more of the contests end as breakups.
                q = 1 - dj / reach_j
                pick = 1 - HANG_PICK_CUT * min(1.0, max(0.0, hang - 1.0))
                if in_reach:
                    p_int, p_def = CONTEST_PICK * q * bs * pick, 0.42 * q * bs
                else:
                    p_int, p_def = 0.8 * q * bs * pick, 0.2 * q
                    p_def += 0.8 * q * bs * (1 - pick)
            lead = dj - d_r
            if in_reach and lead > 0:
                # The receiver got there first, his body between the
                # defender and the ball: the defender plays through him,
                # the more so the more position the receiver has. He can
                # still get a hand in; coming down with it is harder.
                k = min(lead / SHIELD_MARGIN, SHIELD_MAX)
                p_int, p_def = p_int * SHIELD ** (2 * k), p_def * SHIELD**k
            roll = self.rng.random()
            if roll < p_int:
                self.event(f"Intercepted by {self.slots[j]}")
                self._start_run(j, intercepted=True)
                return
            if roll < p_int + p_def:
                self.event(f"Broken up by {self.slots[j]}")
                self.outcome = Outcome.PASS_INCOMPLETE
                self._end_play("incomplete")
                return
        if not in_reach:
            self.outcome = Outcome.PASS_INCOMPLETE
            self.event(f"Incomplete, {d_r:.1f} yards from {self.slots[r]}")
            self._end_play("incomplete")
            return
        p = 0.98 - 0.15 * (d_r / reach_r) ** 2
        p *= (self.skill(r, Skill.HANDS) / 60) ** 0.3
        p *= self.conditions.hands
        contested = any(_dist(self.pos[j], self.pos[r]) < 1.3 for j in range(11, 22))
        if contested:
            p *= 0.93 * (self.skill(r, Skill.CONTESTED_CATCH) / 60) ** 0.3
        if self.rng.random() < p:
            self.event(
                f"Caught by {self.slots[r]}" + (" in traffic" if contested else "")
            )
            self._start_run(r, intercepted=False)
        else:
            self.outcome = Outcome.PASS_INCOMPLETE
            self.event(f"Dropped by {self.slots[r]}")
            self._end_play("incomplete")

    def _start_run(self, c: int, intercepted: bool) -> None:
        self.carrier = c
        self.phase = "run"
        self.run_started = self.t
        self.catch_x = float(self.pos[c][0])
        self.outcome = Outcome.INTERCEPTION if intercepted else Outcome.PASS_COMPLETE
        self.vel[c] *= 0.6
        for r in list(self.engaged):
            b = self.engaged.pop(r)
            self.body[r] = self.body[b] = Body.RUNNING
        self._check_carrier_end()

    def _tackle_probability(self, tackler: int, carrier: int) -> float:
        elusive = 0.5 * (
            self.skill(carrier, Skill.ELUSIVENESS)
            + self.skill(carrier, Skill.POWER_RUNNING)
        )
        x = self.TACKLE_BASE + (self.skill(tackler, Skill.TACKLING) - elusive) / 20
        mom_t = self.mass[tackler] * math.hypot(*self.vel[tackler])
        mom_c = self.mass[carrier] * math.hypot(*self.vel[carrier])
        x += 0.6 * (mom_t - mom_c) / (mom_c + mom_t + 800)
        helpers = sum(
            1
            for j in self.teammates(tackler)
            if j != tackler
            and self.body[j] == Body.RUNNING
            and _dist(self.pos[j], self.pos[carrier]) < 1.6
        )
        x += 0.6 * helpers
        return 1 / (1 + math.exp(-x))

    def _run_contests(self) -> None:
        c = self.carrier
        if self.tackled_at is not None:
            if self.t >= self.tackled_at + self.FALL[1]:
                self.body[c] = Body.DOWN
                self._end_play("tackle")
            return
        if self._check_carrier_end():
            return
        self._downfield_blocks()
        for i in list(self.run_blocks):
            if self.t >= self.run_blocks[i][1]:
                del self.run_blocks[i]
                if self.body[i] == Body.ENGAGED:
                    self.body[i] = Body.RUNNING
        self._tackles()

    def _downfield_blocks(self) -> None:
        """A teammate of the carrier who runs into a defender blocks him for
        a moment. It takes him a beat after the catch to turn into a
        blocker; until then the men around him are still covering."""
        c = self.carrier
        turned = self.t >= getattr(self, "run_started", -9.0) + BLOCK_TURN
        convoy = self._convoy()
        for i in self.teammates(c):
            if i == c or i in self.run_blocks or not self._may_block(i):
                continue
            # The screen's convoy and the stalk blockers were blocking all
            # along: no beat to turn, and they sustain like it.
            if not turned and i not in convoy:
                continue
            for j in self.opponents(c):
                if not self._may_block(j):
                    continue
                if _dist(self.pos[i], self.pos[j]) < 0.95:
                    span = (1.0, 2.2) if i in convoy else (0.4, 1.3)
                    until = self.t + self.rng.uniform(*span)
                    self.run_blocks[i] = (j, until)
                    self.run_blocks[j] = (i, until)
                    self.body[i] = self.body[j] = Body.ENGAGED
                    break

    def _may_block(self, i: int) -> bool:
        return self.body[i] == Body.RUNNING

    def _convoy(self) -> set[int]:
        """Blockers the play sent out in front of the catch: a screen's
        linemen and the stalk blockers."""
        if self.carrier < 0 or self.team[self.carrier] != OFFENSE:
            return set()
        return set(getattr(self, "escorts", ())) | set(getattr(self, "stalkers", ()))

    def _convoy_targets(self) -> dict[int, int]:
        """Who each convoy blocker takes after the catch: the pursuers in
        front of the carrier, nearest first, one blocker each, so two of
        them don't wall off the same man while another runs free."""
        if getattr(self, "_convoy_at", None) == self.t:
            return self._convoy_cache
        c = self.carrier
        free = [
            j
            for j in self.opponents(c)
            if self.body[j] == Body.RUNNING
            and j not in self.run_blocks
            and _dist(self.pos[j], self.pos[c]) < 12
            and self.pos[j][0] - self.pos[c][0] > -0.5
        ]
        pairs = sorted(
            (
                _dist(self.pos[j], self.pos[c])
                + BLOCK_REACH_WEIGHT * _dist(self.pos[j], self.pos[i]),
                i,
                j,
            )
            for i in self._convoy()
            if i != c and i not in self.run_blocks and self.body[i] == Body.RUNNING
            for j in free
        )
        claim: dict[int, int] = {}
        for _, i, j in pairs:
            if i not in claim and j not in claim.values():
                claim[i] = j
        self._convoy_at, self._convoy_cache = self.t, claim
        return claim

    def _tackles(self) -> None:
        c = self.carrier
        for j in self.opponents(c):
            # A defender tied up by a downfield block can still get an arm
            # on a carrier who runs right by him.
            blocked = self.body[j] == Body.ENGAGED and j in self.run_blocks
            if self.body[j] != Body.RUNNING and not blocked:
                continue
            if self.t - self.last_tackle_try[j] < 0.7:
                continue
            if self._closest_approach(j, c) > TACKLE_REACH:
                continue
            self.last_tackle_try[j] = self.t
            p = self._tackle_probability(j, c) * (BLOCKED_TACKLE if blocked else 1.0)
            if blocked:
                other = self.run_blocks.pop(j)[0]
                self.run_blocks.pop(other, None)
                if self.body[other] == Body.ENGAGED:
                    self.body[other] = Body.RUNNING
            if self.rng.random() < p:
                self.tackled_at = self.t
                self.body[c] = Body.TACKLING
                self.body[j] = Body.TACKLING
                self.vel[c] *= self.FALL[0]
                self.event(f"Tackled by {self.slots[j]}")
                self._fumble_check(j, c)
                return
            self.body[j] = Body.STUMBLING
            self.body_until[j] = self.t + 0.8
            self.vel[c] *= 0.75
            self.event(f"{self.slots[c]} breaks a tackle by {self.slots[j]}")

    def _closest_approach(self, a: int, b: int) -> float:
        """How close two players came during the last tick, not just at its
        end: head on they close almost a yard a tick and could pass through
        each other between checks."""
        prev = self.history[-1]
        r0 = prev[a] - prev[b]
        r1 = self.pos[a] - self.pos[b]
        dr = r1 - r0
        span = float(dr @ dr)
        s = 0.0 if span < 1e-9 else min(1.0, max(0.0, -float(r0 @ dr) / span))
        closest = r0 + dr * s
        return math.hypot(closest[0], closest[1])

    def _fumble_check(self, tackler: int, carrier: int) -> None:
        force = self.mass[tackler] * math.hypot(*self.vel[tackler]) / 1500
        p = (
            0.014
            * (0.5 + force)
            * (60 / max(self.skill(carrier, Skill.BALL_SECURITY), 1))
            * self.conditions.ball_security
        )
        if self.rng.random() < p:
            lost = self.rng.random() < 0.5
            self.event(
                "Fumble! " + ("Recovered by the defense" if lost else "Recovered")
            )
            if lost and self.outcome in (Outcome.PASS_COMPLETE, Outcome.RUN):
                self.fumble = True

    def _check_carrier_end(self) -> bool:
        c = self.carrier
        x, y = self.pos[c]
        if self.team[c] == OFFENSE and x >= self.yards_to_goal:
            self.event("Touchdown")
            self._end_play("touchdown")
            return True
        if self.team[c] == DEFENSE and x <= -self.ball_on:
            self.event("Returned for a touchdown")
            self._end_play("touchdown")
            return True
        if abs(y) >= SIDELINE:
            self.out_of_bounds = True
            self.event("Out of bounds")
            self._end_play("out of bounds")
            return True
        return False

    def _end_play(self, why: str) -> None:
        self.phase = "dead"
        self.end_reason = why
        if self.outcome is None:
            self.outcome = (
                Outcome.PASS_INCOMPLETE if self.carrier == -1 else (Outcome.SACK)
            )

    # ------------------------------------------------------------ record

    def _record(self) -> None:
        if self.phase in ("air", "pitch") and self.ball:
            ball = self.ball.position(self.t)
            carrier = -1
        elif self.phase == "dead" and self.carrier == -1 and self.ball:
            ball = self.ball.position(self.ball.arrive_t)
            carrier = -1
        else:
            c = self.carrier if self.carrier >= 0 else self.qb
            ball = (float(self.pos[c][0]), float(self.pos[c][1]), 1.1)
            carrier = c
        self.replay.frames.append(
            Frame(
                t=round(self.t, 2),
                positions=[round(float(v), 2) for v in self.pos.ravel()],
                bodies=[int(b) for b in self.body],
                ball=(round(ball[0], 2), round(ball[1], 2), round(ball[2], 2)),
                carrier=carrier,
            )
        )

    def _result(self) -> PlayResult:
        self.replay.events = self.events
        t = round(self.t, 1)
        o = self.outcome
        if o == Outcome.SACK:
            yards = math.floor(self.pos[self.qb][0])
            yards = max(yards, -self.ball_on)
            result = PlayResult(Outcome.SACK, yards=min(yards, 0), play_time=t)
        elif o == Outcome.PASS_COMPLETE:
            end_x = float(self.pos[self.carrier][0])
            yards = min(round(end_x), self.yards_to_goal)
            if self.end_reason == "touchdown":
                yards = self.yards_to_goal
            yards = max(yards, -self.ball_on)
            if self.fumble:
                result = PlayResult(Outcome.FUMBLE_LOST, yards=yards, play_time=t)
            else:
                result = PlayResult(
                    Outcome.PASS_COMPLETE,
                    yards=yards,
                    play_time=t,
                    out_of_bounds=self.out_of_bounds,
                )
        elif o == Outcome.INTERCEPTION:
            catch = round(self.catch_x)
            end_x = float(self.pos[self.carrier][0])
            returned = round(self.catch_x - end_x)
            if self.end_reason == "touchdown":
                returned = catch + self.ball_on
            result = PlayResult(
                Outcome.INTERCEPTION,
                yards=max(catch, -self.ball_on + 1),
                return_yards=max(returned, 0),
                play_time=t,
            )
        else:
            result = PlayResult(Outcome.PASS_INCOMPLETE, play_time=t)
        self.replay.summary = f"{result.outcome.value}, {result.yards} yards"
        return PlayResult(
            outcome=result.outcome,
            yards=result.yards,
            play_time=result.play_time,
            out_of_bounds=result.out_of_bounds,
            return_yards=result.return_yards,
            replay=self.replay,
        )
