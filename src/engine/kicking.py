"""The kicking game in the play engine: field goals, extra points and punts.

Kicks run through the same tick loop as every other snap: 22 players, the
same movement, blocks and tackles. What's new is the ball as a physical
object (design doc, special teams):

- **Flight.** A kicked ball is launched with a speed and an angle from the
  kicker's ratings and flies in 3D with gravity and drag. Field goals are
  judged at the real goalposts (18 ft 6 in apart, a 10 ft crossbar, on the
  end line), so a miss comes out wide, short or off an upright.
- **Bounces.** A punt that isn't fielded bounces unpredictably: some skip
  forward, some kick back, and then it rolls. The coverage downs it, it
  rolls into the end zone, or it goes out of bounds.
- **Blocks.** The rush is real: a rusher who gets free and gets a hand up
  where the ball is still low blocks the kick, and the ball is loose.
- **Returns.** The returner reads the coverage and fair catches, lets it
  bounce, or catches it and runs. Muffs come from Hands. Once he has the
  ball, the return is an ordinary carry: pursuit, blocks and tackles.
"""

import math

import numpy as np

from src.engine.engine import DEFENSE, DT, OFFENSE, SIDELINE, Ball, PassPlaySim, _dist
from src.engine.players import Lineup, Player, Skill
from src.engine.replay import Body, Frame, Replay, player_rows
from src.game.calls import Outcome, PlayResult

FLIGHT_DT = 0.01
GRAVITY = 10.7  # yards / s^2
POST_HALF_WIDTH = 18.5 / 3 / 2  # yards from the middle to an upright
CROSSBAR = 10 / 3  # yards
UPRIGHT = 0.06  # an upright's radius, near enough
END_ZONE = 10

# Drag per axis (1/yard): a field goal tumbles end over end; a punt spirals
# and keeps its hang time but loses ground.
FG_DRAG = (0.006, 0.006)
PUNT_DRAG = (0.007, 0.004)


def _f(xy):
    return np.array(xy, dtype=float)


class Flight:
    """A kicked ball's whole path, worked out at launch.

    The ball flies under gravity and drag until it comes down. A ball that
    is let go bounces (``bounce=True``) and then rolls to a stop. Wind
    (``wind``, yards a second along x and y) works through the drag term.
    """

    def __init__(
        self,
        start: tuple[float, float, float],
        velocity: tuple[float, float, float],
        launch_t: float,
        drag: tuple[float, float],
        rng: np.random.Generator | None = None,
        bounce: bool = False,
        catch_z: float = 0.0,
        wind: tuple[float, float] = (0.0, 0.0),
    ):
        self.launch_t = launch_t
        kx, kz = drag
        wx, wy = wind
        x, y, z = start
        vx, vy, vz = velocity
        t = launch_t
        pts = [(t, x, y, z)]
        while True:
            # Drag acts on the ball's speed through the air, not over the
            # ground: a ball going with the wind feels less of it.
            rx, ry = vx - wx, vy - wy
            speed = math.sqrt(rx * rx + ry * ry + vz * vz)
            vx -= kx * speed * rx * FLIGHT_DT
            vy -= kx * speed * ry * FLIGHT_DT
            vz -= (GRAVITY + kz * speed * vz) * FLIGHT_DT
            x += vx * FLIGHT_DT
            y += vy * FLIGHT_DT
            z += vz * FLIGHT_DT
            t += FLIGHT_DT
            if z <= catch_z and vz < 0:
                z = max(z, 0.0)
                pts.append((t, x, y, z))
                break
            pts.append((t, x, y, z))
        self.land_t = t
        self.land = _f((x, y))
        self.land_v = (vx, vy, vz)
        if bounce and rng is not None:
            pts += self._bounces(t, x, y, vx, vy, vz, rng)
        arr = np.array(pts)
        self.ts = arr[:, 0]
        self.xyz = arr[:, 1:]
        self.rest_t = float(self.ts[-1])
        self.rest = self.xyz[-1, :2].copy()

    @property
    def arrive_t(self) -> float:
        return self.land_t

    @staticmethod
    def _bounces(t, x, y, vx, vy, vz, rng) -> list[tuple[float, float, float, float]]:
        """An oblong ball off the turf: two or three hops, any of which may
        skip on, die or kick back, then a roll."""
        pts = []
        for _ in range(int(rng.integers(2, 4))):
            h = math.hypot(vx, vy)
            if h < 0.3:
                break
            heading = math.atan2(vy, vx) + rng.normal(0, 0.45)
            roll = rng.random()
            if roll < 0.25:
                keep = -rng.uniform(0.1, 0.35)  # kicks back
            elif roll < 0.45:
                keep = rng.uniform(0.05, 0.2)  # dies
            else:
                keep = rng.uniform(0.3, 0.65)
            h *= keep
            vx, vy = h * math.cos(heading), h * math.sin(heading)
            vz = abs(vz) * rng.uniform(0.25, 0.45)
            hop = 2 * vz / GRAVITY
            steps = max(1, int(hop / FLIGHT_DT))
            for k in range(1, steps + 1):
                s = k * FLIGHT_DT
                pts.append(
                    (
                        t + s,
                        x + vx * s,
                        y + vy * s,
                        max(0.0, vz * s - GRAVITY * s * s / 2),
                    )
                )
            t, x, y = (
                t + steps * FLIGHT_DT,
                x + vx * steps * FLIGHT_DT,
                y + vy * steps * FLIGHT_DT,
            )
        # Roll it out.
        h = math.hypot(vx, vy)
        if h > 0:
            ux, uy = vx / h, vy / h
            decel = 5.0
            while h > 0.05:
                h = max(0.0, h - decel * FLIGHT_DT)
                x += ux * h * FLIGHT_DT
                y += uy * h * FLIGHT_DT
                t += FLIGHT_DT
                pts.append((t, x, y, 0.0))
        return pts

    def position(self, t: float) -> tuple[float, float, float]:
        if t <= self.ts[0]:
            p = self.xyz[0]
        elif t >= self.ts[-1]:
            p = self.xyz[-1]
        else:
            k = int(np.searchsorted(self.ts, t))
            t0, t1 = self.ts[k - 1], self.ts[k]
            s = (t - t0) / (t1 - t0)
            p = self.xyz[k - 1] + (self.xyz[k] - self.xyz[k - 1]) * s
        return float(p[0]), float(p[1]), float(p[2])

    def velocity(self, t: float) -> np.ndarray:
        a = np.array(self.position(t - 0.05)[:2])
        b = np.array(self.position(t)[:2])
        return (b - a) / 0.05

    def crossing(self, plane_x: float) -> tuple[float, float, float] | None:
        """(t, y, z) where the ball first reaches ``plane_x`` in the air."""
        air = self.ts <= self.land_t
        xs = self.xyz[air, 0]
        hit = np.nonzero(xs >= plane_x)[0]
        if len(hit) == 0:
            return None
        k = int(hit[0])
        return float(self.ts[k]), float(self.xyz[k, 1]), float(self.xyz[k, 2])

    def leaves_field(self) -> tuple[float, float] | None:
        """(t, x) where the ball first crosses a sideline, if it does."""
        out = np.nonzero(np.abs(self.xyz[:, 1]) >= SIDELINE)[0]
        if len(out) == 0:
            return None
        k = int(out[0])
        return float(self.ts[k]), float(self.xyz[k, 0])


def kick_speed(power: float) -> float:
    """Yards per second off the foot for a place kick."""
    return 25.7 + 0.08 * power


def punt_speed(power: float) -> float:
    return 28.8 + 0.07 * power


def reach_height(p: Player) -> float:
    """How high a rusher gets a hand, in yards: standing reach plus a jump."""
    return p.height * 1.32 / 36 + 0.45 + p.skill(Skill.JUMPING) * 0.004


# ------------------------------------------------------------- formations

# Kicking team (the offense's lineup) and the rush or return (the defense's).
FIELD_GOAL_UNIT = {
    "C": (-0.7, 0.0),
    "LG": (-1.0, -1.3),
    "RG": (-1.0, 1.3),
    "LT": (-1.0, -2.6),
    "RT": (-1.0, 2.6),
    "Y": (-1.0, -3.9),
    "Y2": (-1.0, 3.9),
    "H": (-1.8, -5.0),
    "W": (-1.8, 5.0),
    "P": (-7.0, 0.3),  # the holder, on a knee
    "K": (-9.6, -1.8),
}
FIELD_GOAL_BLOCK = {
    "LB_R": (1.0, -6.1),
    "OLB_L": (1.0, -4.7),
    "DE_L": (1.0, -3.3),
    "DT_L": (1.0, -1.95),
    "NT": (1.0, -0.65),
    "DT_R": (1.0, 0.65),
    "DL_X": (1.0, 1.95),
    "DE_R": (1.0, 3.3),
    "OLB_R": (1.0, 4.7),
    "MLB": (1.0, 6.1),
    "FS": (14.0, 0.0),  # back for a fake
}
PUNT_UNIT = {
    "C": (-0.7, 0.0),
    "LG": (-1.0, -1.3),
    "RG": (-1.0, 1.3),
    "LT": (-1.0, -2.6),
    "RT": (-1.0, 2.6),
    "Y": (-1.4, -4.0),
    "Y2": (-1.4, 4.0),
    "FB": (-5.5, -0.8),  # personal protector
    "X": (-1.0, -21.0),  # gunners
    "Z": (-1.0, 21.0),
    "P": (-15.0, 0.0),
}
PUNT_RETURN = {
    "OLB_L": (1.5, -5.2),
    "DE_L": (1.0, -2.7),
    "DT_L": (1.0, -1.0),
    "DT_R": (1.0, 1.0),
    "DE_R": (1.0, 2.7),
    "OLB_R": (1.5, 5.2),
    "CB_L": (1.5, -20.0),  # vices on the gunners
    "NB": (1.5, -22.4),
    "CB_R": (1.5, 20.0),
    "DB": (1.5, 22.4),
    "FS": (45.0, 0.0),  # the returner; moved back or up by field position
}


class KickPlaySim(PassPlaySim):
    """What field goals and punts share: lining up, the snap, the line
    holding up the rush, the ball in flight, and a loose ball."""

    blunders = False
    HOLD = 0.9  # mean seconds a protector holds up an even rusher
    # Open-field tackles on a returner at full speed miss more than tackles
    # in traffic.
    TACKLE_BASE = 0.5
    PLAY_NAME = "Kick"
    FIRST_EVENT = "Snap"

    def __init__(
        self,
        kicking: Lineup,
        receiving: Lineup,
        ball_on: int,
        rng: np.random.Generator,
        mirror: bool = False,
        unit: dict | None = None,
        rush: dict | None = None,
    ):
        self.ball_on = ball_on
        self.yards_to_goal = 100 - ball_on
        self.rng = rng
        self.mirror = mirror
        unit = dict(unit)
        rush = dict(rush)
        if mirror:
            unit = {k: (x, -y) for k, (x, y) in unit.items()}
            rush = {k: (x, -y) for k, (x, y) in rush.items()}
        self.slots, self.team, self.players = [], [], []
        start = []
        for team, lineup, spots in (
            (OFFENSE, kicking, unit),
            (DEFENSE, receiving, rush),
        ):
            for slot, xy in spots.items():
                self.slots.append(slot)
                self.team.append(team)
                self.players.append(lineup.players[slot])
                start.append(xy)
        self.n = len(self.slots)
        self.index = {(self.team[i], self.slots[i]): i for i in range(self.n)}
        self.pos = np.array(start, dtype=float)
        self.start = self.pos.copy()
        self.vel = np.zeros((self.n, 2))
        self.history = [self.pos.copy()]
        p = self.players
        self.top_speed = np.array([pl.top_speed for pl in p])
        self.accel = np.array([pl.acceleration for pl in p])
        self.mass = np.array([pl.weight for pl in p])
        self.delay_ticks = [max(1, round(pl.reaction_delay / DT)) for pl in p]
        self.body = [Body.RUNNING] * self.n
        self.body_until = [0.0] * self.n
        self.last_tackle_try = [-9.0] * self.n
        self.pace = rng.normal(1.0, 0.03, self.n).clip(0.92, 1.05)
        self.engaged: dict[int, int] = {}
        self.run_blocks: dict[int, tuple[int, float]] = {}
        self.shed: dict[int, set[int]] = {}

        self.t = 0.0
        self.phase = "snap"
        self.carrier = -1
        self.ball: Ball | Flight | None = None
        self.events: list[tuple[float, str]] = []
        self.outcome: Outcome | None = None
        self.out_of_bounds = False
        self.catch_x = 0.0
        self.tackled_at: float | None = None
        self.fumble = False
        self.blocked = False
        self.kicking_team_ball = False
        self.recovered_at: float | None = None
        self.end_reason = ""

        self.snapper = self.index.get((OFFENSE, "C"), -1)  # no snap on a free kick
        self.replay = Replay(
            dt=DT,
            ball_on=ball_on,
            play=self.PLAY_NAME,
            coverage="",
            players=player_rows(self.slots, self.team, p),
        )
        self._record()

    def i(self, team: int, slot: str) -> int:
        return self.index[(team, slot)]

    @property
    def wind(self) -> tuple[float, float]:
        return self.conditions.wind

    def unit(self, team: int) -> range:
        return range(0, 11) if team == OFFENSE else range(11, 22)

    # ----------------------------------------------------------- the loop

    def run(self) -> tuple[PlayResult, Replay]:
        self.event(self.FIRST_EVENT)
        self._snap()
        while self.phase != "dead" and self.t < 20.0:
            self.tick()
        if self.phase != "dead":
            self._end_play("time")
        return self._result(), self.replay

    def _snap(self) -> None:
        raise NotImplementedError

    # -------------------------------------------------------------- fakes

    fake = False
    fake_t = 0.0
    fake_carrier = -1

    def _fake_contests(self) -> bool:
        """A fake: the up-back or the holder takes off once he has the ball,
        and it's an ordinary run from there. True when it has handled the
        tick."""
        if not self.fake:
            return False
        if self.phase == "snap" and self.t >= self.fake_t:
            c = self.fake_carrier
            self.event(f"Fake! {self.slots[c]} keeps it")
            self.carrier = c
            self.catch_x = float(self.pos[c][0])
            self.ball = None
            self.phase = "run"
            # The defense reads it and fights off its blocks.
            for i, (b, until) in list(self.run_blocks.items()):
                if self.team[i] == DEFENSE:
                    soon = self.t + self.rng.uniform(0.2, 0.9)
                    self.run_blocks[i] = (b, min(until, soon))
                    if b in self.run_blocks:
                        self.run_blocks[b] = (i, min(self.run_blocks[b][1], soon))
            return True
        if self.phase == "run":
            self._release_blocks()
            self._run_contests()
            return True
        return False

    def _decide_carrier(self, i: int) -> tuple[np.ndarray, float]:
        """On a fake from a field goal the holder bends it to the edge,
        away from the rush, before he turns upfield."""
        if (
            self.fake
            and i == self.fake_carrier
            and self.fake_carrier == self.index.get((OFFENSE, "P"))
            and isinstance(self, FieldGoalSim)
            and self.t < self.fake_t + 0.9
            and self.body[i] != Body.TACKLING
        ):
            side = 1.0 if self.mirror else -1.0
            return np.array([self.pos[i][0] + 2.0, side * 12.0]), 1.0
        return super()._decide_carrier(i)

    def _downfield_blocks(self) -> None:
        """On a fake, a block on the move is a one-time thing for each pair:
        nobody gets walled off by the same man again and again."""
        if not self.fake:
            return super()._downfield_blocks()
        c = self.carrier
        for i in self.teammates(c):
            if i == c or i in self.run_blocks or not self._may_block(i):
                continue
            for j in self.opponents(c):
                if not self._may_block(j) or i in self.shed.get(j, ()):
                    continue
                if _dist(self.pos[i], self.pos[j]) < 0.95:
                    until = self.t + self.rng.uniform(0.4, 1.3)
                    self.run_blocks[i] = (j, until)
                    self.run_blocks[j] = (i, until)
                    self.body[i] = self.body[j] = Body.ENGAGED
                    self.shed.setdefault(j, set()).add(i)
                    break

    def _fake_result(self) -> PlayResult:
        self.replay.events = self.events
        end = float(self.pos[self.carrier][0])
        yards = self.yards_to_goal if self.end_reason == "touchdown" else round(end)
        kw = dict(
            yards=yards, play_time=round(self.t, 1), out_of_bounds=self.out_of_bounds
        )
        if self.fumble:
            result = PlayResult(Outcome.FUMBLE_LOST, **kw)
        else:
            result = PlayResult(Outcome.RUN, **kw)
        self.replay.summary = f"fake, {result.outcome.value} {yards}"
        return PlayResult(**{**result.__dict__, "replay": self.replay})

    def decide(self, i: int) -> tuple[np.ndarray, float]:
        here = self.pos[i]
        if self.body[i] in (Body.DOWN, Body.TACKLING) and i != self.carrier:
            return here, 0.0
        if i in self.run_blocks and self.t >= self.run_blocks[i][1]:
            # Released: free to run again (before the run phase's own block
            # handling drops the block and leaves him engaged).
            del self.run_blocks[i]
            if self.body[i] == Body.ENGAGED:
                self.body[i] = Body.RUNNING
        if i in self.run_blocks:
            if self.t < self.run_blocks[i][1]:
                if self.phase != "run" and i in self.rushers:
                    # Locked up, but still driving his man back.
                    return self.rush_spot, 0.75
                return here, 0.0
        if self.phase == "run":
            return self._decide_run_phase(i)
        return self.decide_kick(i)

    def decide_kick(self, i: int) -> tuple[np.ndarray, float]:
        raise NotImplementedError

    def _release_blocks(self) -> None:
        for i in list(self.run_blocks):
            if self.t >= self.run_blocks[i][1]:
                del self.run_blocks[i]
                if self.body[i] == Body.ENGAGED:
                    self.body[i] = Body.RUNNING

    def _line_contacts(
        self,
        rushers,
        protectors,
        hold: float,
        reach: float = 0.95,
        floor: float = 0.0,
    ) -> None:
        """A rusher who runs into a protector is held up for a while: longer
        for a better blocker, shorter for a better shedder, and never less
        than ``floor`` (a man with his feet set takes time to work off). He
        doesn't get caught by the same man twice."""
        for r in rushers:
            if r in self.run_blocks or self.body[r] != Body.RUNNING:
                continue
            for b in protectors:
                # A protector already engaged still walls off the next man
                # into his gap.
                if self.body[b] not in (Body.RUNNING, Body.ENGAGED):
                    continue
                if b in self.shed.get(r, ()):
                    continue
                if _dist(self.pos[r], self.pos[b]) >= reach:
                    continue
                edge = (
                    self.skill(b, Skill.PASS_BLOCKING)
                    - self.skill(r, Skill.BLOCK_SHEDDING)
                ) / 25 + (self.mass[b] - self.mass[r]) / 250
                until = self.t + floor + self.rng.exponential(hold * math.exp(edge))
                self.run_blocks[r] = (b, until)
                if b not in self.run_blocks or self.run_blocks[b][1] < until:
                    self.run_blocks[b] = (r, until)
                self.body[r] = self.body[b] = Body.ENGAGED
                self.vel[r] *= 0.2  # stopped at the line
                self.shed.setdefault(r, set()).add(b)
                break

    def _hand_on_it(self, rushers) -> int | None:
        """A rusher under the ball while it's still low gets a hand on it."""
        x, y, z = self.ball.position(self.t)
        for r in rushers:
            if self.body[r] != Body.RUNNING:
                continue
            if _dist(self.pos[r], (x, y)) > 1.2:  # a dive with arms out
                continue
            if z < reach_height(self.players[r]) and self.rng.random() < 0.75:
                return r
        return None

    def _blocked(self, r: int) -> None:
        """The kick is blocked: the ball caroms off and is loose."""
        self.blocked = True
        self.event(f"Blocked by {self.slots[r]}!")
        x, y, z = self.ball.position(self.t)
        heading = math.pi + self.rng.normal(0, 0.8)  # mostly back the way it came
        speed = self.rng.uniform(3, 9)
        self.ball = Flight(
            (x, y, max(z, 0.5)),
            (
                speed * math.cos(heading),
                speed * math.sin(heading),
                self.rng.uniform(1, 4),
            ),
            self.t,
            (0.0, 0.0),
            self.rng,
            bounce=True,
        )
        self.phase = "loose"

    def _scramble(self) -> None:
        """A loose ball on the ground: everybody goes for it. The receiving
        side picks it up and runs; the kicking side falls on it."""
        if self.t < self.ball.land_t:
            return
        bx, by, _ = self.ball.position(self.t)
        if abs(by) >= SIDELINE:
            self.out_of_bounds = True
            self._loose_ball_dead(DEFENSE, bx)
            return
        best = None
        for i in range(self.n):
            if self.body[i] != Body.RUNNING:
                continue
            d = _dist(self.pos[i], (bx, by))
            if d < 0.8 and (best is None or d < best[0]):
                best = (d, i)
        if best is None:
            return
        i = best[1]
        if self.team[i] == DEFENSE:
            self.event(f"Recovered by {self.slots[i]}")
            self.recovered_at = bx
            self.pos[i] = (bx, by)
            self.carrier = i
            self.catch_x = bx
            self.phase = "run"
            self.ball = None
            self._check_carrier_end()
        else:
            self.event(f"Recovered by {self.slots[i]}")
            self._loose_ball_dead(OFFENSE, bx)

    def _loose_ball_dead(self, team: int, x: float) -> None:
        self.recovered_at = x
        self.kicking_team_ball = team == OFFENSE
        self._end_play("recovered")

    def _chase_ball(self, i: int) -> tuple[np.ndarray, float]:
        bx, by, _ = self.ball.position(self.t + 0.3)
        return np.array([bx, by]), 1.0

    def _end_play(self, why: str) -> None:
        self.phase = "dead"
        self.end_reason = why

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
                "Fumble! " + ("Recovered by the kicking team" if lost else "Recovered")
            )
            self.fumble = lost

    def skill(self, i: int, s: Skill) -> float:
        return self.players[i].skill(s)

    def _record(self) -> None:
        if self.carrier >= 0:
            c = self.carrier
            ball = (float(self.pos[c][0]), float(self.pos[c][1]), 1.1)
        elif self.ball is not None:
            ball = self.ball.position(self.t)
        else:
            ball = (0.0, 0.0, 0.3)
        self.replay.frames.append(
            Frame(
                t=round(self.t, 2),
                positions=[round(float(v), 2) for v in self.pos.ravel()],
                bodies=[int(b) for b in self.body],
                ball=(round(ball[0], 2), round(ball[1], 2), round(ball[2], 2)),
                carrier=self.carrier,
            )
        )

    def _rush_target(self, i: int, spot: np.ndarray) -> tuple[np.ndarray, float]:
        """Rushers go for the spot the ball will be kicked from."""
        return spot, 1.0

    def _protect(self, i: int, spot: np.ndarray) -> tuple[np.ndarray, float]:
        """Protectors step inside and hold their ground: nobody through the
        gap to the inside, give up the outside."""
        home = self.start[i]
        inside = -0.25 if home[1] > 0.3 else 0.25 if home[1] < -0.3 else 0.0
        back = float(np.clip((spot[0] - home[0]) * 0.05, -0.4, 0.0))
        return np.array([home[0] + back, home[1] + inside]), 0.5


class FieldGoalSim(KickPlaySim):
    """A field goal or an extra point. Build it, call run(), read the result."""

    PLAY_NAME = "Field Goal"
    HOLD = 0.5
    # Protectors set their inside foot and wall off a gap; an interior rusher
    # needs this long at least to get off one, or the quickest linemen would
    # be home before the kick clears.
    HOLD_FLOOR = 0.35

    def __init__(
        self,
        kicking: Lineup,
        receiving: Lineup,
        ball_on: int,
        rng: np.random.Generator,
        mirror: bool | None = None,
        hold_depth: int = 7,
        extra_point: bool = False,
        fake: bool = False,
    ):
        self.hold_depth = hold_depth
        self.extra_point = extra_point
        self.fake = fake
        if extra_point:
            self.PLAY_NAME = "Extra Point"
        if mirror is None:
            # The unit lines up for its kicker's foot: mirrored puts him to
            # the right of the spot, where a left-footer comes from.
            k = kicking.players.get("K")
            mirror = bool(k and k.left_footed)
        unit = dict(FIELD_GOAL_UNIT)
        unit["P"] = (-hold_depth, unit["P"][1])
        unit["K"] = (-hold_depth - 2.6, unit["K"][1])
        super().__init__(
            kicking, receiving, ball_on, rng, mirror, unit, FIELD_GOAL_BLOCK
        )
        self.holder = self.i(OFFENSE, "P")
        self.kicker = self.i(OFFENSE, "K")
        # The side the kicker lines up on: -1 to the left (right-footed, the
        # unmirrored unit), +1 to the right (left-footed). The holder kneels
        # on the other side of the spot.
        self.kick_side = 1.0 if mirror else -1.0
        self.spot = np.array([-hold_depth, 0.0])
        self.plane = self.yards_to_goal + END_ZONE
        self.rush_spot = self.spot + np.array([1.4, 0.0])
        self.good = False
        self.rushers = [i for i in self.unit(DEFENSE) if self.slots[i] != "FS"]
        self.protectors = [
            i for i in self.unit(OFFENSE) if i not in (self.holder, self.kicker)
        ]
        if fake:
            # The holder catches the snap, rises and runs.
            self.fake_carrier = self.holder
            self.fake_t = 0.42

    def _snap(self) -> None:
        snap = self.skill(self.snapper, Skill.SNAPPING)
        hands = self.skill(self.holder, Skill.HANDS)
        self.kick_t = 1.27 + self.rng.normal(0, 0.03)
        self.bad_hold = (
            self.rng.random()
            < (0.002 + (100 - snap) * 0.0001 + (100 - hands) * 0.00005)
            * self.conditions.bad_snap
        )
        if self.bad_hold:
            self.kick_t += self.rng.uniform(0.25, 0.6)
            self.event("Bad snap")
        self.ball = Ball(
            start=_f((-0.5, 0.0)),
            end=self.spot.copy(),
            launch_t=0.0,
            arrive_t=0.38,
            target=self.holder,
            end_z=0.6,
        )

    def decide_kick(self, i: int) -> tuple[np.ndarray, float]:
        here = self.pos[i]
        if i == self.holder:
            return self.spot + np.array([0.0, -0.3 * self.kick_side]), 0.3
        if i == self.kicker:
            if self.phase == "snap":
                # Three steps and plant, timed to the hold.
                left = max(self.kick_t - self.t, 0.0)
                plant = self.spot + np.array([-0.6, 0.5 * self.kick_side])
                if left > 0.75:
                    return here, 0.0
                return plant, 0.55
            return here + np.array([0.6, 0.0]), 0.3
        if self.phase == "loose":
            return self._chase_ball(i)
        if self.team[i] == DEFENSE:
            if self.slots[i] == "FS":
                return here, 0.0
            if self.phase == "air":
                return here, 0.2
            return self._rush_target(i, self.rush_spot)
        if self.phase == "air":
            return here, 0.2
        return self._protect(i, self.spot)

    def contests(self) -> None:
        if self._fake_contests():
            return
        self._release_blocks()
        if self.phase == "snap":
            self._line_contacts(
                self.rushers, self.protectors, self.HOLD, floor=self.HOLD_FLOOR
            )
            if self.t >= self.kick_t:
                self._kick()
        elif self.phase == "air":
            self._line_contacts(
                self.rushers, self.protectors, self.HOLD, floor=self.HOLD_FLOOR
            )
            x = self.ball.position(self.t)[0]
            if x < 1.5:
                r = self._hand_on_it(self.rushers)
                if r is not None:
                    self._blocked(r)
                    return
            if self.t >= self.judge_t:
                self._judge()
        elif self.phase == "loose":
            self._scramble()
        elif self.phase == "run":
            self._run_contests()

    def _kick(self) -> None:
        k = self.kicker
        power = self.skill(k, Skill.KICK_POWER)
        acc = self.skill(k, Skill.KICK_ACCURACY)
        speed = kick_speed(power) * self.conditions.kick_factor
        speed *= self.rng.normal(1.0, 0.022)
        angle = self.rng.normal(41.0, 1.6)
        spread = 1.75 + (100 - acc) * 0.02
        miss = self.rng.normal(self._aim_off(speed, angle), spread)
        mishit = 0.006 + (100 - acc) * 0.0002 + (0.08 if self.bad_hold else 0.0)
        if self.rng.random() < mishit:
            miss = self.rng.normal(0.0, 6.0)
            speed *= self.rng.uniform(0.85, 0.97)
            angle += self.rng.normal(-3.0, 3.0)
        a, h = math.radians(angle), math.radians(miss)
        v = (
            speed * math.cos(a) * math.cos(h),
            speed * math.cos(a) * math.sin(h),
            speed * math.sin(a),
        )
        self.ball = Flight(
            (self.spot[0], self.spot[1], 0.15), v, self.t, FG_DRAG, wind=self.wind
        )
        self.phase = "air"
        self.event("Kick is up")
        cross = self.ball.crossing(self.plane)
        self.judge_t = cross[0] if cross else self.ball.land_t
        self.cross = cross

    def _aim_off(self, speed: float, angle: float) -> float:
        """Degrees the kicker aims off center to play a crosswind: he reads
        most of it, not all."""
        if self.wind == (0.0, 0.0):
            return 0.0
        a = math.radians(angle)
        f = Flight(
            (self.spot[0], self.spot[1], 0.15),
            (speed * math.cos(a), 0.0, speed * math.sin(a)),
            0.0,
            FG_DRAG,
            wind=self.wind,
        )
        cross = f.crossing(self.plane)
        drift = cross[1] if cross else float(f.land[1])
        return -math.degrees(math.atan2(drift * 0.75, self.plane - self.spot[0]))

    def _judge(self) -> None:
        cross = self.cross
        if cross is None:
            self.event("Short")
            self.good = False
        else:
            _, y, z = cross
            off = abs(y) - POST_HALF_WIDTH
            if z < CROSSBAR:
                self.event("Short, under the crossbar")
                self.good = False
            elif abs(off) <= UPRIGHT:
                self.good = self.rng.random() < 0.5
                self.event(
                    "Off the upright, " + ("and in!" if self.good else "no good")
                )
            elif off < 0:
                self.good = True
                self.event("It's good")
            else:
                self.good = False
                self.event("Wide " + ("right" if y > 0 else "left"))
        # Let the ball carry on a moment in the replay.
        self._end_play("kick")

    def _result(self) -> PlayResult:
        if self.fake and self.carrier >= 0:
            return self._fake_result()
        self.replay.events = self.events
        t = round(self.t, 1)
        if self.extra_point:
            outcome = (
                Outcome.TRY_GOOD
                if self.good and not self.blocked
                else Outcome.TRY_FAILED
            )
            result = PlayResult(outcome, play_time=t, blocked=self.blocked)
        elif self.blocked:
            spot = self.recovered_at if self.recovered_at is not None else self.spot[0]
            ret = 0
            if self.carrier >= 0:
                end = float(self.pos[self.carrier][0])
                ret = round(spot - end)
                if self.end_reason == "touchdown":
                    ret = round(spot) + self.ball_on
            result = PlayResult(
                Outcome.FIELD_GOAL_MISSED,
                play_time=t,
                blocked=True,
                kick_yards=round(spot),
                return_yards=ret,
                kicking_team_ball=self.kicking_team_ball,
                out_of_bounds=self.out_of_bounds,
            )
        else:
            outcome = (
                Outcome.FIELD_GOAL_GOOD if self.good else Outcome.FIELD_GOAL_MISSED
            )
            result = PlayResult(outcome, play_time=t)
        self.replay.summary = result.outcome.value + (
            " (blocked)" if self.blocked else ""
        )
        return PlayResult(**{**result.__dict__, "replay": self.replay})


class PuntSim(KickPlaySim):
    """A punt and whatever follows: a block, a fair catch, a ball let go to
    bounce, a muff, or a return. Build it, call run(), read the result."""

    PLAY_NAME = "Punt"
    HOLD = 1.1
    TACKLE_BASE = 0.4  # a returner at full speed in space is hard to bring down
    PIN_LINE = 9  # yards from the goal line a pooch punt aims for

    def __init__(
        self,
        kicking: Lineup,
        receiving: Lineup,
        ball_on: int,
        rng: np.random.Generator,
        mirror: bool = False,
        fake: bool = False,
    ):
        ret = dict(PUNT_RETURN)
        to_goal = 100 - ball_on
        ret["FS"] = (min(44.0, to_goal - 9.0), 0.0)
        super().__init__(kicking, receiving, ball_on, rng, mirror, PUNT_UNIT, ret)
        self.punter = self.i(OFFENSE, "P")
        self.returner = self.i(DEFENSE, "FS")
        self.gunners = [self.i(OFFENSE, "X"), self.i(OFFENSE, "Z")]
        self.vices = {
            self.i(DEFENSE, "CB_L"): self.gunners[0 if not mirror else 1],
            self.i(DEFENSE, "NB"): self.gunners[0 if not mirror else 1],
            self.i(DEFENSE, "CB_R"): self.gunners[1 if not mirror else 0],
            self.i(DEFENSE, "DB"): self.gunners[1 if not mirror else 0],
        }
        self.rushers = [
            self.i(DEFENSE, s) for s in ("DT_L", "DT_R")
        ]  # a safe return: two come, the rest hold up
        self.holdup = [self.i(DEFENSE, s) for s in ("OLB_L", "DE_L", "DE_R", "OLB_R")]
        self.protectors = [
            i for i in self.unit(OFFENSE) if i != self.punter and i not in self.gunners
        ]
        self.rush_spot = _f((-12.0, 0.0))
        self.fielding = True
        self.fair_catch = False
        self.muffed = False
        self.downed_at: float | None = None
        self.touchback = False
        self.kick_t = 9.0
        self.wall_spots: dict[int, np.ndarray] = {}
        self.rejam: dict[int, float] = {}
        self.lane_y = 0.0
        self.catch_t_ret = 99.0
        if fake:
            # A direct snap to the personal protector.
            self.fake = True
            self.fake_carrier = self.i(OFFENSE, "FB")
            self.fake_t = 0.45

    def _snap(self) -> None:
        if self.fake:
            self.kick_t = 9.0
            self.catch_t = 9.0
            self.ball = Ball(
                start=_f((-0.5, 0.0)),
                end=self.pos[self.fake_carrier].copy(),
                launch_t=0.0,
                arrive_t=self.fake_t,
                target=self.fake_carrier,
                end_z=1.0,
            )
            return
        snap = self.skill(self.snapper, Skill.SNAPPING)
        self.kick_t = 2.05 + self.rng.normal(0, 0.06)
        if (
            self.rng.random()
            < (0.004 + (100 - snap) * 0.0002) * self.conditions.bad_snap
        ):
            self.kick_t += self.rng.uniform(0.4, 0.9)
            self.event("Bad snap")
        self.catch_t = 0.78
        self.ball = Ball(
            start=_f((-0.5, 0.0)),
            end=_f((-15.0, 0.0)),
            launch_t=0.0,
            arrive_t=self.catch_t,
            target=self.punter,
            end_z=1.2,
        )

    # ------------------------------------------------------------- decide

    def decide_kick(self, i: int) -> tuple[np.ndarray, float]:
        here = self.pos[i]
        before = self.phase == "snap"
        if i == self.punter:
            if before:
                if self.t < self.catch_t:
                    return here, 0.0
                return _f((-13.2, 0.0)), 0.35  # two steps into the kick
            return here + np.array([1.0, 0.0]), 0.4
        if i == self.returner:
            return self._decide_returner(here)
        if self.phase == "loose":
            if self.team[i] == DEFENSE and not self.blocked:
                return self._clear_of_ball(i, here)
            return self._chase_ball(i)
        if self.team[i] == OFFENSE:
            if i in self.gunners:
                return self._decide_gunner(i, here)
            if before or self.t < self.kick_t + 0.2:
                return self._protect(i, _f((-13.2, 0.0)))
            return self._cover(i, here)
        # The return team.
        if i in self.vices:
            # Run with the gunner, staying between him and the returner.
            g = self.vices[i]
            to_r = self.pos[self.returner] - self.pos[g]
            n = math.hypot(*to_r)
            ahead = to_r / n * 1.3 if n > 1e-6 else np.array([1.3, 0.0])
            return self.pos[g] + ahead, 1.0
        if i in self.rushers and before:
            return self._rush_target(i, self.rush_spot)
        if before and i in self.holdup:
            return here + np.array([-0.5, 0.0]), 0.4
        return self._set_wall(i, here)

    CLEAR = 4.0  # yards the return team keeps from a punt let go

    def _clear_of_ball(self, i: int, here: np.ndarray) -> tuple[np.ndarray, float]:
        """A punt the returner lets bounce is the kicking team's to down, and
        any touch by the return team makes it a live ball: they get away
        from it and stay away."""
        bx, by, _ = self.ball.position(self.t + 0.3)
        away = here - np.array([bx, by])
        d = math.hypot(*away)
        if d >= self.CLEAR:
            return here, 0.0
        if d < 1e-6:
            away, d = np.array([1.0, 0.0]), 1.0
        return np.array([bx, by]) + away / d * (self.CLEAR + 1.0), 0.8

    def _decide_gunner(self, i: int, here: np.ndarray) -> tuple[np.ndarray, float]:
        if self.phase == "snap":
            lane = self.start[i][1] * 0.75
            return np.array([here[0] + 10.0, lane]), 1.0
        return self._cover(i, here)

    def _cover(self, i: int, here: np.ndarray) -> tuple[np.ndarray, float]:
        """Run to the ball in lanes, then squeeze on the returner."""
        if self.phase == "air" and self.ball is not None:
            land = self.ball.land
            r = self.pos[self.returner]
            spread = float(np.clip(self.start[i][1] * 0.35, -9, 9))
            near = _dist(here, land)
            lane = spread * min(1.0, near / 25)
            aim = np.array([land[0] - 2.0, land[1] + lane])
            if self.fielding and _dist(here, r) < 12:
                aim = r + np.array([-1.0, 0.0])
            return aim, 1.0
        return here, 0.5

    def _set_wall(self, i: int, here: np.ndarray) -> tuple[np.ndarray, float]:
        """The front six turn and run to their spots in the return wall."""
        spot = self.wall_spots.get(i)
        if spot is None or self.ball is None or self.phase not in ("air", "loose"):
            return here, 0.5
        return spot, 1.0

    def _plan_return(self) -> None:
        """Pick the return (wall left, wall right or middle) and lay out the
        wall: a line of blockers 6 to 16 yards in front of the catch, a few
        yards inside the lane the returner will run."""
        land = self.ball.land
        self.scheme = ("left", "right", "middle")[int(self.rng.integers(3))]
        if self.scheme == "middle":
            lane = float(np.clip(land[1], -6, 6))
            ys = [lane - 4.5, lane + 4.5] * 3
        else:
            side = -1.0 if self.scheme == "left" else 1.0
            lane = side * (SIDELINE - 7.0)
            ys = [lane - side * 5.0] * 6
        self.lane_y = lane
        front = [
            j for j in self.unit(DEFENSE) if j != self.returner and j not in self.vices
        ]
        self.wall_spots = {}
        for k, j in enumerate(front):
            x = land[0] - 6.0 - 2.0 * k
            self.wall_spots[j] = np.array([x, ys[k % len(ys)]])

    def _decide_carrier(self, i: int) -> tuple[np.ndarray, float]:
        """A returner takes it to his wall's lane first, then upfield."""
        if (
            i == self.returner
            and self.body[i] != Body.TACKLING
            and self.t < self.catch_t_ret + 1.2
            and abs(self.pos[i][1] - self.lane_y) > 2.0
        ):
            return np.array([self.pos[i][0] - 4.0, self.lane_y]), 1.0
        return super()._decide_carrier(i)

    def _decide_returner(self, here: np.ndarray) -> tuple[np.ndarray, float]:
        if self.phase in ("snap",) or self.ball is None:
            return here, 0.0
        if self.phase == "loose":
            # A ball let go: get away from it.
            bx, by, _ = self.ball.position(self.t)
            return np.array([bx + 6.0, by]), 0.4
        if self.t < self.kick_t + self.players[self.returner].reaction_delay + 0.25:
            return here, 0.0
        land = self.read_land
        if not self.fielding:
            return land + np.array([5.0, 0.0]), 0.6
        return land, 1.0

    # ---------------------------------------------------------- contests

    def contests(self) -> None:
        if self._fake_contests():
            return
        self._release_blocks()
        if self.phase == "snap":
            self._line_contacts(self.rushers + self.holdup, self.protectors, self.HOLD)
            self._jams()
            if self.t >= self.kick_t:
                self._punt()
        elif self.phase in ("air", "run"):
            self._jams()
        if self.phase == "air":
            self._coverage_contacts()
            if self.t < self.kick_t + 0.25:
                r = self._hand_on_it(self.rushers + self.holdup)
                if r is not None:
                    self._blocked(r)
                    return
            self._returner_read()
            if self.t >= self.field_t:
                self._arrives()
        elif self.phase == "loose":
            if self.blocked:
                self._scramble()
            else:
                self._rolling()
        elif self.phase == "run":
            self._run_contests()

    def _jams(self) -> None:
        """Vices jam the gunners at the line, and catch them again if they
        get back in front of them."""
        for v, g in self.vices.items():
            if v in self.run_blocks or g in self.run_blocks:
                continue
            if self.body[v] != Body.RUNNING or self.body[g] != Body.RUNNING:
                continue
            if self.t < self.rejam.get(v, 0.0):
                continue
            if _dist(self.pos[v], self.pos[g]) < 0.95:
                edge = (
                    self.skill(v, Skill.STRENGTH) - self.skill(g, Skill.AGILITY)
                ) / 25
                hold = 0.45 if self.t < 1.0 else 0.3  # the jam, then running with him
                until = self.t + self.rng.exponential(hold * math.exp(edge))
                self.rejam[v] = until + 0.8
                self.run_blocks[v] = (g, until)
                self.run_blocks[g] = (v, until)
                self.body[v] = self.body[g] = Body.ENGAGED
                self.shed.setdefault(v, set()).add(g)

    def _coverage_contacts(self) -> None:
        """Downfield, a blocker who gets to a cover man holds him up."""
        for i in self.unit(DEFENSE):
            if (
                i == self.returner
                or i in self.run_blocks
                or self.body[i] != Body.RUNNING
            ):
                continue
            if self.t < self.kick_t + 0.3 and i not in self.vices:
                continue
            for j in self.unit(OFFENSE):
                if (
                    j == self.punter
                    or j in self.run_blocks
                    or self.body[j] != Body.RUNNING
                ):
                    continue
                if j in self.shed.get(i, ()):
                    continue  # he's already beaten this block
                if _dist(self.pos[i], self.pos[j]) < 0.95:
                    self.shed.setdefault(i, set()).add(j)
                    until = self.t + self.rng.uniform(0.3, 1.1)
                    self.run_blocks[i] = (j, until)
                    self.run_blocks[j] = (i, until)
                    self.body[i] = self.body[j] = Body.ENGAGED
                    break

    def _punt(self) -> None:
        p = self.punter
        power = self.skill(p, Skill.PUNT_POWER)
        acc = self.skill(p, Skill.PUNT_ACCURACY)
        speed = punt_speed(power) * self.conditions.kick_factor
        speed *= self.rng.normal(1.0, 0.035)
        angle = self.rng.normal(57.0, 2.5)
        aim = 0.0
        kick_x = float(self.pos[p][0]) + 0.8
        natural = self._carry(speed, angle, kick_x)
        pin_spot = self.yards_to_goal - self.PIN_LINE
        if natural > self.yards_to_goal - 6:
            # Too much leg for the field: a pooch, high, to die near the 10.
            angle = self.rng.normal(62.0, 2.0)
            speed = self._speed_for(pin_spot - kick_x, angle)
            speed *= self.rng.normal(1.0, 0.03 + (100 - acc) * 0.0004)
            self.event("Pooch punt")
        spread = 2.2 + (100 - acc) * 0.05
        miss = self.rng.normal(aim, spread)
        if self.rng.random() < 0.01 + (100 - acc) * 0.0003:
            speed *= self.rng.uniform(0.6, 0.85)
            miss = self.rng.normal(0.0, 18.0)
            self.event("Shanked")
        a, h = math.radians(angle), math.radians(miss)
        v = (
            speed * math.cos(a) * math.cos(h),
            speed * math.cos(a) * math.sin(h),
            speed * math.sin(a),
        )
        start = (kick_x, float(self.pos[p][1]), 1.0)
        self.ball = Flight(
            start, v, self.t, PUNT_DRAG, self.rng, bounce=True, wind=self.wind
        )
        self.phase = "air"
        self.event("Punt away")
        self.field_t = self.ball.land_t
        # The returner's first read of where it will come down.
        err = self.rng.normal(0, 2.5, 2)
        self.read_land = self.ball.land + err
        self.read_err = err
        self._returner_decides()
        self._plan_return()

    def _carry(self, speed: float, angle: float, kick_x: float) -> float:
        a = math.radians(angle)
        f = Flight(
            (kick_x, 0.0, 1.0),
            (speed * math.cos(a), 0.0, speed * math.sin(a)),
            0.0,
            PUNT_DRAG,
            wind=self.wind,
        )
        return float(f.land[0])

    def _speed_for(self, carry: float, angle: float) -> float:
        lo, hi = 10.0, 40.0
        for _ in range(18):
            mid = (lo + hi) / 2
            if self._carry(mid, angle, 0.0) < carry:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def _record(self) -> None:
        super()._record()
        # From the catch to the kick the ball is in the punter's hands, held
        # out in front of him as he steps into the punt.
        if (
            self.phase == "snap"
            and not self.fake
            and self.t >= getattr(self, "catch_t", 99.0)
        ):
            x, y = self.pos[self.punter]
            f = self.replay.frames[-1]
            f.ball = (round(float(x) + 0.5, 2), round(float(y), 2), 1.0)

    def _returner_decides(self) -> None:
        """Field it or let it go: a ball coming down inside his 10, or one he
        can't get under in time, he lets bounce."""
        land = self.read_land
        inside_ten = land[0] > self.yards_to_goal - 10
        r = self.returner
        reach = _dist(self.pos[r], land)
        time = self.field_t - self.t - self.players[r].reaction_delay - 0.25
        can_get_there = reach <= max(time, 0) * self.top_speed[r] * 0.95 + 1.0
        self.fielding = not inside_ten and can_get_there and abs(land[1]) < SIDELINE - 1

    def _returner_read(self) -> None:
        """His read of the landing spot sharpens as the ball comes down."""
        left = max(self.field_t - self.t, 0.0)
        total = max(self.field_t - self.kick_t, 0.1)
        self.read_land = self.ball.land + self.read_err * (left / total)
        if self.t > self.kick_t + 0.8:
            self._returner_decides()

    def _arrives(self) -> None:
        """The ball comes down: caught, fair caught, muffed, or let go."""
        out = self.ball.leaves_field()
        if out is not None and out[0] <= self.ball.land_t + 0.01:
            self._out_of_bounds(out[1])
            return
        r = self.returner
        land = self.ball.land
        if land[0] >= self.yards_to_goal + 0.0:
            # In the end zone on the fly.
            self.touchback = True
            self.event("Into the end zone. Touchback")
            self._end_play("touchback")
            return
        close = _dist(self.pos[r], land) <= 1.3 and self.body[r] == Body.RUNNING
        if not (self.fielding and close):
            self.event("Let it bounce" if not self.fielding else "Over his head")
            self.phase = "loose"
            return
        hands = self.skill(r, Skill.HANDS)
        cov = min(
            _dist(self.pos[j], land) for j in self.unit(OFFENSE) if j != self.punter
        )
        # Fair catch with the coverage on him; the threshold is Awareness.
        aware = self.skill(r, Skill.AWARENESS)
        fc_at = 2.2 + (aware - 50) * 0.02 + self.rng.normal(0, 1.2)
        fair = cov < fc_at
        muff = 0.006 * (60 / max(hands, 1)) ** 2 * (1.6 if cov < 3 else 1.0)
        muff *= self.conditions.ball_security
        if self.rng.random() < muff:
            self.muffed = True
            self.event("Muffed!")
            x, y, _ = self.ball.position(self.t)
            heading = self.rng.uniform(0, 2 * math.pi)
            speed = self.rng.uniform(1, 4)
            self.ball = Flight(
                (x, y, 0.8),
                (speed * math.cos(heading), speed * math.sin(heading), 1.5),
                self.t,
                (0.0, 0.0),
                self.rng,
                bounce=True,
            )
            self.blocked = False
            self.phase = "muff"
            return
        self.catch_x = float(land[0])
        self.pos[r] = land
        if fair:
            # He keeps it: the ball is dead in his hands, not dropped.
            self.fair_catch = True
            self.carrier = r
            self.ball = None
            self.event("Fair catch")
            self._end_play("fair catch")
            return
        self.event(f"Caught by {self.slots[r]}")
        self.catch_t_ret = self.t
        self.carrier = r
        self.ball = None
        self.phase = "run"
        self.vel[r] *= 0.4

    def tick(self) -> None:
        if self.phase == "muff":
            self._muff_scramble()
        super().tick()

    def _muff_scramble(self) -> None:
        """A muffed punt is a free ball for both sides; only the receiving
        team can advance it, so a recovery ends the play."""
        if self.t < self.ball.land_t:
            return
        bx, by, _ = self.ball.position(self.t)
        best = None
        for i in range(self.n):
            if self.body[i] != Body.RUNNING:
                continue
            d = _dist(self.pos[i], (bx, by))
            if d < 0.9 and (best is None or d < best[0]):
                best = (d, i)
        if best is None:
            return
        i = best[1]
        self.event(f"Recovered by {self.slots[i]}")
        self._loose_ball_dead(self.team[i], bx)

    def decide(self, i: int) -> tuple[np.ndarray, float]:
        if self.phase == "muff":
            if self.body[i] != Body.RUNNING:
                return self.pos[i], 0.0
            return self._chase_ball(i)
        return super().decide(i)

    def _rolling(self) -> None:
        """A ball let go: it rolls into the end zone, out of bounds, or the
        coverage downs it."""
        bx, by, bz = self.ball.position(self.t)
        if abs(by) >= SIDELINE:
            self._out_of_bounds(bx)
            return
        if bx >= self.yards_to_goal:
            self.touchback = True
            self.event("Into the end zone. Touchback")
            self._end_play("touchback")
            return
        rolling = self.t < self.ball.rest_t
        for j in self.unit(OFFENSE):
            if j == self.punter or self.body[j] != Body.RUNNING:
                continue
            if _dist(self.pos[j], (bx, by)) < 0.9 and bz < 1.0:
                self.downed_at = bx
                self.event(f"Downed by {self.slots[j]}")
                self._end_play("downed")
                return
        if not rolling and self.t > self.ball.rest_t + 2.5:
            self.downed_at = bx
            self.event("Dead ball")
            self._end_play("downed")

    def _out_of_bounds(self, x: float) -> None:
        self.out_of_bounds = True
        self.downed_at = x
        if x >= self.yards_to_goal:
            self.touchback = True
        self.event("Out of bounds")
        self._end_play("out of bounds")

    def _result(self) -> PlayResult:
        if self.fake and self.carrier >= 0:
            return self._fake_result()
        self.replay.events = self.events
        t = round(self.t, 1)
        kw: dict = dict(play_time=t, blocked=self.blocked)
        if self.blocked or self.muffed:
            spot = self.recovered_at if self.recovered_at is not None else 0.0
            kick = round(spot)
            ret = 0
            if self.carrier >= 0:
                end = float(self.pos[self.carrier][0])
                ret = round(spot - end)
                if self.end_reason == "touchdown":
                    ret = kick + self.ball_on
                if self.fumble:
                    kw["kicking_team_ball"] = True
                    kick, ret = round(end), 0
            else:
                kw["kicking_team_ball"] = self.kicking_team_ball
            kw.update(kick_yards=kick, return_yards=ret)
        elif self.touchback:
            kw.update(kick_yards=max(self.yards_to_goal, round(self.ball.land[0])))
        elif self.downed_at is not None:
            kw.update(
                kick_yards=round(self.downed_at),
                out_of_bounds=self.out_of_bounds,
                downed=True,
            )
        elif self.fair_catch:
            kw.update(kick_yards=round(self.catch_x), fair_catch=True)
        else:
            end = float(self.pos[self.returner][0])
            kick = round(self.catch_x)
            ret = round(self.catch_x - end)
            if self.end_reason == "touchdown":
                ret = kick + self.ball_on
            if self.fumble:
                kw.update(kick_yards=round(end), kicking_team_ball=True)
            else:
                kw.update(
                    kick_yards=kick, return_yards=ret, out_of_bounds=self.out_of_bounds
                )
        result = PlayResult(Outcome.PUNT, replay=self.replay, **kw)
        self.replay.summary = f"punt, {result.kick_yards} yards"
        return result
