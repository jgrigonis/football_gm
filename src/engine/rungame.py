"""The run game: handoffs, run blocking by scheme, gap fits and runner vision.

A run play uses the same tick loop as a pass play (perceive, decide, move,
contests, record); this module swaps in the run-specific jobs.

- Offense: the line and any attached tight ends and fullback get a block
  from the scheme's rules (zone steps play side, power and counter block
  down and pull, duo doubles and climbs). Receivers stalk the nearest
  defensive back. The back meets the QB at the mesh point and takes it.
- Defense: front defenders attack their gap and fight to shed whoever
  blocks them; linebackers read run, then fill toward the ball; the
  secondary reads it later and comes down to pursue.
- The runner re-scores the open lanes several times a second. Vision sets
  how far ahead he sees and how accurately he reads the lanes.
"""

import math

import numpy as np

from src.engine.defense import FRONTS, DefenseCall
from src.engine.engine import DT, OFFENSE, Ball, PassPlaySim, _dist, _unit
from src.engine.formations import OL
from src.engine.players import Lineup, Skill
from src.engine.replay import Body
from src.game.calls import Outcome, PlayResult
from src.engine.plays import RunPlay

ENGAGE = 1.15  # yards: a blocker this close to his man has him
# How fast an even defender works off a run block (meter units a second).
SHED_DRIFT = 0.15
# A lineman picks up a defender who comes within CATCH_BLOCK yards of him,
# unless his own man is within CATCH_OWN.
CATCH_BLOCK = 0.6
CATCH_OWN = 2.5
LANE_EVERY = 0.12  # seconds between reads for the sharpest runner
# How far each scheme's blockers step toward the play side when they pick a
# man: zone steps play side, power and counter block down (inside).
_SHIFT = {
    "inside_zone": 0.8,
    "outside_zone": 1.6,
    "toss": 1.6,
    "jet": 1.6,
    "duo": 0.0,
    "draw": 0.0,
    "sneak": 0.0,
    "power": -1.0,
    "counter": -1.0,
}


class RunPlaySim(PassPlaySim):
    """Runs one designed run. Build it, call run(), read result and replay."""

    # A back running downhill falls forward for a yard or two when he's hit.
    FALL = (0.65, 0.5)
    # Backs running downhill in traffic break more first hits.
    TACKLE_BASE = 1.8

    def __init__(
        self,
        play: RunPlay,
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
        self.side = -1.0 if mirror else 1.0  # the play side
        super().__init__(
            play,
            call,
            offense,
            defense,
            ball_on,
            rng,
            mirror,
            motion,
            qb_read,
            recognition,
        )
        self.phase = "mesh"  # mesh -> (pitch) -> run -> dead
        self.outcome = Outcome.RUN
        self.handed_at: float | None = None

    # ------------------------------------------------------------- setup

    def _setup_routes(self) -> None:
        self.route_points = {}
        self.route_step = {}
        self.route_sits = {}
        self.break_time = {}
        self.receivers = []

    def _setup_concepts(self) -> None:
        pass  # pass-play concepts don't apply

    def _setup_protection(self) -> None:
        play: RunPlay = self.play
        d = self.side
        self.scheme = play.scheme
        self.aim_y = d * play.aim
        self.back = self.index.get(play.carrier) if play.carrier != "QB" else None
        if self.back is None and play.carrier != "QB":
            self.back = self.index.get("RB")
        self.engaged: dict[int, int] = {}  # defender -> blocker
        self.meter: dict[int, float] = {}
        self.run_blocks = {}
        self.free_rushers = set()
        self.rushers = []
        self.helpers: dict[int, int] = {}  # helper -> defender he doubles
        self.assign: dict[int, int] = {}  # blocker -> defender
        self.pullers: dict[int, float] = {}  # puller -> lateral spot of the hole
        self.shed_by: dict[int, tuple[int, float]] = {}  # defender -> (blocker, t)
        self.lane_y = self.aim_y
        self.lane_at = -9.0
        self.pace = self.rng.normal(1.0, 0.03, self.n).clip(0.92, 1.05)
        self.zones = {}
        self.man = {}
        self.reads = []
        self.zone_jitter = {}
        self._setup_defense_roles()
        self._blow_fits()
        self._assign_run_blocks()
        self._setup_stunt(protect=False)

    def _setup_defense_roles(self) -> None:
        """Front defenders attack, box defenders read and fill, the rest are
        the secondary. Each reads run after his own delay."""
        front = FRONTS[self.call.front]
        rushers = set(self.setup.rushers)
        self.attackers: set[int] = set()
        self.blitzers: set[int] = set()  # attackers off the line: a blitz
        self.fillers: set[int] = set()
        self.secondary: set[int] = set()
        self.read_at: dict[int, float] = {}
        draw = self.scheme == "draw"
        for i in range(11, 22):
            slot = self.slots[i]
            x, y = self.pos[i]
            aw = self.skill(i, Skill.AWARENESS)
            delay = self.reaction(i)
            if slot in front.linemen or slot in rushers:
                self.attackers.add(i)
                if slot not in front.linemen and x >= 2.5:
                    self.blitzers.add(i)  # off the ball: an edge rusher isn't
                self.read_at[i] = delay
            elif slot in front.linebackers or (x < 6.5 and abs(y) < 6.5):
                self.fillers.add(i)
                self.read_at[i] = delay + 0.25 + (100 - aw) * 0.003
            else:
                self.secondary.add(i)
                self.read_at[i] = delay + 0.48 + (100 - aw) * 0.005
            if draw and i not in self.attackers:
                self.read_at[i] += 0.5  # a draw looks like a pass at first
        self.zone_spot = {
            self.index[s]: np.array(z.landmark, dtype=float)
            for s, z in self.setup.zones.items()
        }
        self.man_of = {
            self.index[dd]: self.index[r] for dd, r in self.setup.man.items()
        }
        self._setup_false_steps(sorted(self.fillers), self.back)

    def _assign_run_blocks(self) -> None:
        d = self.side
        scheme = self.scheme
        line = [self.index[s] for s in OL]
        for s in ("Y", "Y2"):
            if s in self.index and abs(self.pos[self.index[s]][1]) < 6.5:
                line.append(self.index[s])
        line.sort(key=lambda b: -self.pos[b][1] * d)  # play side first
        fb = self.index.get("FB")
        if fb is not None and fb == self.back:
            fb = None
        box = [
            j
            for j in range(11, 22)
            if self.pos[j][0] < 7.0 and abs(self.pos[j][1]) < 7.5
        ]
        down = [j for j in box if self.pos[j][0] < 2.5]
        second = [j for j in box if j not in down]
        taken: set[int] = set()

        def emol() -> int | None:
            """The end man on the line, play side."""
            cands = [j for j in down if j not in taken]
            return max(cands, key=lambda j: self.pos[j][1] * d) if cands else None

        def lb_for(b: int, toward: float) -> int | None:
            cands = [j for j in second if j not in taken]
            if not cands:
                return None
            return min(cands, key=lambda j: abs(self.pos[j][1] - toward))

        blockers = list(line)
        kicker = None
        if scheme in ("power", "counter"):
            bg, bt = [b for b in line if self.slots[b] in OL][-2:]  # guard, tackle
            end = emol()
            # The hole is just inside the end man, who gets kicked out.
            if end is not None:
                end_y = float(self.pos[end][1])
                self.aim_y = end_y - d * 1.7
                taken.add(end)
            if scheme == "power":
                kicker, lead = (fb, bg) if fb is not None else (bg, None)
            else:
                kicker, lead = bg, bt
            if end is not None and kicker is not None:
                self.assign[kicker] = end
                if kicker in line:
                    blockers.remove(kicker)
                    self.pullers[kicker] = end_y - d * 0.9
            if lead is not None:
                blockers.remove(lead)
                target = lb_for(lead, self.aim_y)
                if target is not None:
                    self.assign[lead] = target
                    taken.add(target)
                self.pullers[lead] = self.aim_y
            if kicker == fb:
                fb = None
        shift = _SHIFT[scheme]
        # Closest fits first, across the whole line, so a man who isn't the
        # first choice of the blocker nearest him still gets blocked.
        fits = sorted(
            (abs((self.pos[j][1] - self.pos[b][1]) * d - shift), b, j)
            for b in blockers
            for j in down
        )
        for miss, b, j in fits:
            if miss > 2.2 or b in self.assign or j in taken:
                continue
            self.assign[b] = j
            taken.add(j)
        # Spare linemen double the nearest down lineman, then climb to a
        # linebacker when one comes; with nobody near, they climb at once.
        for b in blockers:
            if b in self.assign:
                continue
            near = [
                j
                for b2, j in self.assign.items()
                if j in down
                and b2 not in self.pullers
                and b2 != kicker
                and abs(self.pos[j][1] - self.pos[b][1]) < 2.2
            ]
            if near and scheme != "sneak":
                self.helpers[b] = min(
                    near, key=lambda j: abs(self.pos[j][1] - self.pos[b][1])
                )
                continue
            target = lb_for(b, self.pos[b][1] + d * 1.0)
            if target is not None:
                self.assign[b] = target
                taken.add(target)
        if fb is not None:
            target = lb_for(fb, self.aim_y) or emol()
            if target is not None:
                self.assign[fb] = target
                taken.add(target)
        # Receivers stalk the nearest defensive back left.
        for s in ("X", "Z", "H", "W", "Y", "Y2"):
            r = self.index.get(s)
            if r is None or r in self.assign or r in self.helpers or r == self.back:
                continue
            if r in line:
                continue
            cands = [j for j in self.secondary if j not in taken]
            if not cands:
                continue
            j = min(cands, key=lambda j: _dist(self.pos[j], self.pos[r]))
            if _dist(self.pos[j], self.pos[r]) < 12:
                self.assign[r] = j
                taken.add(j)
        self.blockers = [b for b in range(11) if b in self.assign or b in self.helpers]
        # From the gun, an unblocked end on the back side has to respect the
        # QB keeping it, so he's slower to chase the back.
        self.keep_respect: dict[int, float] = {}
        if not self.play.form.under_center:
            for j in down:
                if j not in taken and j not in self.helpers.values():
                    if self.pos[j][1] * d < -2.5:
                        self.keep_respect[j] = 0.45
        self.stalkers = {
            self.index[s]
            for s in ("X", "Z", "H", "W")
            if s in self.index and self.index[s] in self.assign
        }

    # ------------------------------------------------------------ decide

    def decide(self, i: int) -> tuple[np.ndarray, float]:
        here = self.pos[i]
        if self.body[i] == Body.DOWN:
            return here, 0.0
        if self.phase == "run" and i == self.carrier:
            return self._decide_runner(i)
        if self.team[i] == OFFENSE:
            if i == self.qb:
                return self._decide_run_qb()
            if i == self.back:
                return self._decide_back()
            if i in self.engaged.values():
                return here, 0.0
            if i in self.helpers:
                return self._decide_helper(i)
            if i in self.assign:
                return self._decide_run_blocker(i)
            if self.phase == "run":
                return self._decide_run_phase(i)
            return here, 0.0
        if i in self.engaged:
            return here, 0.0
        if i in self.run_blocks:
            return super()._decide_run_phase(i)
        return self._decide_run_defender(i)

    def _mesh_point(self) -> np.ndarray:
        d = self.side
        qx = self.history[0][self.qb][0]
        if self.scheme == "draw":
            return np.array([qx - 1.0, d * 0.5])
        if self.play.form.under_center:
            return np.array([-3.6, d * 0.9])
        if self.back is not None and abs(self.history[0][self.back][1]) < 0.5:
            return np.array([qx - 0.4, d * 0.7])  # pistol: the back is behind him
        return np.array([qx + 0.4, d * 0.6])

    def _decide_run_qb(self) -> tuple[np.ndarray, float]:
        here = self.pos[self.qb]
        d = self.side
        if self.carrier != self.qb:
            # Carry out the fake away from the play.
            return here + np.array([-0.6, -d * 2.0]), 0.45
        if self.scheme == "toss":
            return here + np.array([-0.5, d * 0.5]), 0.5
        if self.scheme == "jet":
            return here + np.array([0.4, 0.0]), 0.4  # step up to hand it on
        spot = self._mesh_point() - np.array([0.0, d * 0.55])
        if self.scheme == "draw" and self.t < 0.7:
            spot = np.array([self.history[0][self.qb][0] - 1.5, 0.0])
        return spot, 0.8

    def _decide_back(self) -> tuple[np.ndarray, float]:
        b = self.back
        d = self.side
        here = self.pos[b]
        if self.phase == "pitch" and self.ball is not None:
            return np.array([-4.0, d * 7.0]), 1.0
        if self.carrier == b:
            return self._decide_runner(b)
        if self.phase == "run":
            return super()._decide_run_phase(b)
        if self.scheme == "jet":
            # Flat across at speed, taking it from the QB on the way by.
            return np.array([here[0], d * 9.0]), 1.0
        if self.scheme == "toss":
            return np.array([-4.0, d * 7.0]), 1.0  # sprint for the edge
        if self.scheme == "draw" and self.t < self.play.handoff - 0.6:
            return np.array([self.history[0][b][0], here[1]]), 0.3
        mesh = self._mesh_point()
        if self.scheme == "draw":
            return mesh, 0.7  # step up beside the QB for it
        # Through the mesh toward the hole, not just to it.
        through = mesh + _unit(np.array([2.0, self.aim_y]) - mesh) * 1.5
        return through, 0.9

    def _goal(self, j: int) -> np.ndarray:
        """Where defender ``j`` is fighting to get: the ball."""
        if self._fooled(j):
            return self._rush_lane(j)
        if self.carrier >= 0:
            c = self.carrier
            return self.pos[c] + self.vel[c] * 0.3
        return self.ball.end if self.ball is not None else self._mesh_point()

    def _fooled(self, j: int) -> bool:
        """On a draw the rush keeps after the QB until it sees the handoff."""
        if self.scheme != "draw" or j not in self.attackers:
            return False
        if self.handed_at is None:
            return True
        return self.t < self.handed_at + self.reaction(j) + 0.2

    def _rush_lane(self, j: int) -> np.ndarray:
        """Upfield in his pass-rush lane: ends wide, tackles through a gap."""
        y0 = self.history[0][j][1]
        y = y0 + (1.5 if y0 > 0 else -1.5) * (abs(y0) > 3.5)
        return np.array([self.pos[j][0] - 3.0, y])

    def _hole(self) -> np.ndarray:
        if self.carrier >= 0 and self.carrier != self.qb:
            return self.pos[self.carrier]
        return np.array([0.0, self.aim_y])

    def _decide_run_blocker(self, b: int) -> tuple[np.ndarray, float]:
        j = self.assign[b]
        here = self.pos[b]
        if self.body[j] == Body.DOWN or (j in self.engaged and self.engaged[j] != b):
            del self.assign[b]
            return self.decide(b)
        if _dist(self.pos[j], here) > 14 and self.phase == "run":
            del self.assign[b]
            return self.decide(b)
        d = self.side
        if b in self.pullers:
            hole_y = self.pullers[b]
            # Pull flat down the line, and turn up into the hole a couple of
            # yards early: he can't turn on a dime at full speed.
            if abs(here[1] - hole_y) > 2.2 and (hole_y - here[1]) * d > 0:
                return np.array([-1.0, hole_y]), 1.0
            del self.pullers[b]
        jp = self.perceived(b, j) + self.perceived_vel(b, j) * 0.25
        if self.scheme == "draw" and self.t < 0.9 and b not in self.stalkers:
            # Show pass: set back and let him come.
            spot = np.array([min(jp[0] - 0.9, -1.0), jp[1]])
            return spot, 0.6
        if b in self.stalkers:
            # Stay between him and the ball; don't chase him downfield.
            between = jp + _unit(self._hole() - jp) * 1.2
            return between, (0.8 if _dist(here, jp) > 4 else 0.5)
        # Meet him on the side the ball is going.
        return jp + _unit(self._hole() - jp) * 0.6, 1.0

    def _decide_helper(self, h: int) -> tuple[np.ndarray, float]:
        r = self.helpers[h]
        here = self.pos[h]
        # Climb to a linebacker who comes into the double team, or come off
        # it at once for a blitzer shooting a gap next to him: a man coming
        # free at the mesh is the first thing the line has to stop.
        for j in (*self.fillers, *self.blitzers):
            if j in self.engaged or self.body[j] != Body.RUNNING:
                continue
            if any(v == j for v in self.assign.values()):
                continue
            near = _dist(self.pos[j], here) < 3.5
            if j in self.blitzers:
                if near and self.t > self.reaction(h):
                    del self.helpers[h]
                    self.assign[h] = j
                    return self._decide_run_blocker(h)
                continue
            if (near and self.t > 0.3) or (self.t > 0.8 and self.pos[j][0] > 1.5):
                del self.helpers[h]
                self.assign[h] = j
                return self._decide_run_blocker(h)
        if r not in self.engaged and (r in self.shed_by or self.t > 0.6):
            del self.helpers[h]
            if self.body[r] == Body.RUNNING and r not in self.assign.values():
                self.assign[h] = r
                return self._decide_run_blocker(h)
            return self.decide(h)
        if r not in self.engaged:
            return self.pos[r] + np.array([-0.9, 0.0]), 1.0
        side = -0.8 if self.pos[r][1] < here[1] else 0.8
        side = side if abs(self.pos[r][1] - here[1]) > 0.3 else self.side * 0.8
        return self.pos[r] + np.array([-0.3, -side]), 1.0

    def _decide_run_defender(self, j: int) -> tuple[np.ndarray, float]:
        here = self.pos[j]
        read = self.t >= self.read_at[j]
        if j in self.attackers:
            if self._fooled(j):
                return self._rush_lane(j), 1.0
            stunt = self._stunt_spot(j) if self.phase != "run" else None
            if stunt is not None and not self._wrong_way(j):
                return stunt
            if self._wrong_way(j) and _dist(self._goal(j), here) > 2.5:
                return self._wrong_spot(j), 1.0
            if self.phase == "run":
                # Play the gap until the ball declares itself, then chase.
                c = self.carrier
                wait = 0.5 + self.reaction(j) + self.keep_respect.get(j, 0.0)
                late = self.t > self.handed_at + wait
                if late or _dist(self.perceived(j, c), here) < 3.0:
                    return super()._decide_run_phase(j)
            # Attack the gap: straight upfield, bending toward the ball.
            goal = self._goal(j)
            y = here[1] + 0.35 * (goal[1] - here[1])
            if not read:
                y = self.history[0][j][1]
            # Get a step into the backfield, then squeeze toward the ball.
            return np.array([max(here[0] - 3.0, -1.8), y]), 1.0
        if j in self.fillers:
            fake = self._false_step_spot(j)  # biting on a jet or orbit
            if fake is not None and self.phase != "run":
                return fake, 0.8
            if self._wrong_way(j) and self.phase != "run":
                return self._wrong_spot(j), 0.9  # his first step is the wrong way
            if not read:
                return here, 0.0
            if self.phase == "run" and self.carrier >= 0:
                c = self.carrier
                cp = self.perceived(j, c)
                if cp[0] > -1.0 or _dist(cp, here) < 3.5:
                    return super()._decide_run_phase(j)
            if self._wrong_way(j):
                return self._wrong_spot(j), 0.9
            # Scrape: shuffle with the ball at linebacker depth, inside-out on
            # it, and fill downhill only once he commits to a hole.
            goal = self._goal(j)
            gy = goal[1] + self.side * 0.6
            y0 = self.history[0][j][1]
            gy = float(np.clip(gy, y0 - 4.5, y0 + 4.5))
            depth = max(3.0, self.history[0][j][0] - 1.5)
            return np.array([depth, gy]), 0.9
        # Secondary: play the pass until the read, then come down.
        if not read:
            if j in self.zone_spot:
                return self.zone_spot[j], 0.45
            m = self.man_of.get(j)
            if m is not None:
                return self.pos[m] + np.array([5.0, 0.0]), 0.6
            return here + np.array([0.5, 0.0]), 0.3
        if self.phase in ("run", "pitch"):
            return super()._decide_run_phase(j)
        return np.array([here[0] - 2.0, self._goal(j)[1]]), 0.6

    def _decide_runner(self, c: int) -> tuple[np.ndarray, float]:
        here = self.pos[c]
        if self.body[c] == Body.TACKLING:
            return here + self.vel[c] * 0.3, 0.5
        if here[0] > 0.8 or self.t - self.handed_at > 3.0:
            return self._decide_carrier(c)
        lead = self._lead_blocker()
        if lead is not None:
            # Follow the lead blocker's hip until he gets his man.
            if lead in self.pullers:
                self.lane_y = self.pullers[lead]  # where he's pulling to
            else:
                self.lane_y = float(self.pos[lead][1]) - self.side * 0.4
        elif (
            self.t - self.handed_at >= 0.15
            and self.t - self.lane_at >= self._read_every(c)
        ):
            self.lane_y = self._pick_lane(c)
            self.lane_at = self.t
        # Run through the lane, not to it, so he doesn't ease up at the line.
        lane = np.array([max(here[0] + 1.0, 1.5), self.lane_y])
        # Gap schemes: be patient and let the pullers get there first.
        patient = self.scheme in ("power", "counter") and self.t - self.handed_at < 0.5
        return here + _unit(lane - here) * 9.0, (0.7 if patient else 1.0)

    def _lead_blocker(self) -> int | None:
        """A puller or fullback still on his way to his man ahead of the ball."""
        c = self.carrier
        for b in (*self.pullers, self.index.get("FB")):
            if b is None or b == c or b not in self.assign:
                continue
            if b in self.engaged.values() or self.body[b] != Body.RUNNING:
                continue
            if self.pos[b][0] > self.pos[c][0] + 0.5 and self.pos[b][0] < 2.0:
                return b
            if b in self.pullers:
                return b
        return None

    def _read_every(self, c: int) -> float:
        """Low Vision re-reads the lanes less often."""
        return LANE_EVERY + (100 - self.skill(c, Skill.VISION)) * 0.003

    def _pick_lane(self, c: int) -> float:
        """Score the lanes from tackle to tackle and the bounce outside; take
        the most open, seen as well as his Vision lets him."""
        here = self.pos[c]
        vision = self.skill(c, Skill.VISION)
        noise = (100 - vision) * 0.05
        horizon = 7.0
        d = self.side
        lanes = list(self.aim_y + np.arange(-5.0, 5.01, 1.0))
        lanes.append(self.aim_y + d * 8.0)  # bounce it
        lanes.append(self.aim_y - d * 6.0)  # cut it back
        speed = 0.85 * self.top_speed[c]
        seen = []
        for j in range(11, 22):
            if self.body[j] == Body.DOWN:
                continue
            p = self.perceived(c, j)
            if p[0] - here[0] > horizon:
                continue
            # A blocked man only takes away the ground his body is on; one
            # getting back up is a beat late.
            blocked = self.body[j] == Body.ENGAGED
            late = 0.3 if self.body[j] == Body.STUMBLING else 0.0
            seen.append((p, self.top_speed[j], late, blocked))
        best = None
        for y in lanes:
            y = float(np.clip(y, -24.0, 24.0))
            # Through the line at that spot and on upfield: can he get to
            # each point of it before the defense does?
            room = 1.0
            line = np.array([2.0, y])
            # Beating a linebacker to the second level is a bonus, not the bar:
            # getting to him a few yards downfield is still a good run.
            for a, b, grace in ((here, line, 0.0), (line, line + [4.0, 0.0], 0.5)):
                seg = b - a
                span = float(seg @ seg) or 1e-6
                t0 = 0.0 if a is here else _dist(here, a) / speed
                for p, v, late, blocked in seen:
                    s = min(1.0, max(0.0, float((p - a) @ seg) / span))
                    point = a + seg * s
                    if blocked:
                        room = min(room, (_dist(p, point) - 1.1) * 0.5 + grace)
                        continue
                    t_me = t0 + _dist(a, point) / speed
                    t_him = max(0.0, _dist(p, point) - 0.9) / v + late
                    room = min(room, t_him - t_me + grace)
            score = 4.0 * room - 0.12 * abs(y - self.aim_y) - 0.05 * abs(y - here[1])
            if abs(y - self.lane_y) < 0.5:
                score += 0.4  # don't dance: keep the lane he's in
            score += self.rng.normal(0, noise)
            if best is None or score > best[0]:
                best = (score, y)
        return best[1]

    # ---------------------------------------------------------- contests

    def contests(self) -> None:
        self._run_block_contests()
        if self.phase == "mesh":
            self._mesh()
        elif self.phase == "pitch" and self.t >= self.ball.arrive_t:
            self.ball = None
            self._take_handoff(self.back)
        if self.phase == "run":
            self._arm_tackles()
            if self.phase == "run":
                self._run_contests()

    def _mesh(self) -> None:
        b = self.back
        if self.play.carrier == "QB" or b is None:
            self._take_handoff(self.qb)
            return
        if self.scheme == "toss":
            if self.t >= self.play.handoff:
                qb = self.pos[self.qb]
                end = self.pos[b] + self.vel[b] * 0.45
                self.ball = Ball(
                    start=qb.copy(),
                    end=end,
                    launch_t=self.t,
                    arrive_t=self.t + 0.4,
                    target=b,
                )
                self.phase = "pitch"
                self.carrier = -1
                self.event(f"Pitch to {self.slots[b]}")
            return
        gap = _dist(self.pos[b], self.pos[self.qb])
        if self.scheme == "jet":
            # The ball goes to him as he passes; mistimed, he's still too
            # far off, and it's a pitch.
            if gap < 1.4 or self.t >= self.play.handoff + 0.3:
                self._take_handoff(b)
            return
        if (self.t >= self.play.handoff * 0.7 and gap < 1.4) or (
            self.t >= self.play.handoff + 0.6 and gap < 2.0
        ):
            self._take_handoff(b)

    def _take_handoff(self, c: int) -> None:
        self.carrier = c
        self.phase = "run"
        self.handed_at = self.t
        if c != self.qb:
            self.event(f"Handoff to {self.slots[c]}")
        else:
            self.event("QB keeps it")

    def _catch_blocks(self) -> None:
        """A lineman whose own man isn't near blocks a defender who runs
        into him: the double-team partner the man slipped past, or a
        stunting lineman crossing his face. Nobody walks past a blocker."""
        line = {self.index[s] for s in OL if s in self.index}
        for b in range(11):
            if b not in line and b not in self.helpers:
                continue
            if self.body[b] != Body.RUNNING or b in self.engaged.values():
                continue
            if b in self.pullers:
                continue
            mine = self.assign.get(b)
            if mine is not None and _dist(self.pos[mine], self.pos[b]) < CATCH_OWN:
                continue
            for j in self.attackers:
                if j in self.engaged or self.body[j] != Body.RUNNING:
                    continue
                if _dist(self.pos[b], self.pos[j]) >= CATCH_BLOCK:
                    continue
                last = self.shed_by.get(j)
                if last and last[0] == b and self.t - last[1] < 1.0:
                    continue
                self.helpers.pop(b, None)
                for b2, j2 in list(self.assign.items()):
                    if j2 == j and b2 != b:
                        del self.assign[b2]
                self.assign[b] = j
                self.engaged[j] = b
                self.meter[j] = self._run_slant_start(j)
                self.body[j] = self.body[b] = Body.ENGAGED
                break

    def _run_block_contests(self) -> None:
        for b, j in list(self.assign.items()):
            if j in self.engaged or b in self.engaged.values():
                continue
            if self.body[b] != Body.RUNNING or self.body[j] != Body.RUNNING:
                continue
            if b in self.pullers:
                continue
            last = self.shed_by.get(j)
            if last and last[0] == b and self.t - last[1] < 1.0:
                continue
            if _dist(self.pos[b], self.pos[j]) < ENGAGE:
                self.engaged[j] = b
                self.meter[j] = self._run_slant_start(j)
                self.body[j] = self.body[b] = Body.ENGAGED
        self._catch_blocks()
        for j, b in list(self.engaged.items()):
            goal = self._goal(j)
            shed = (
                0.6 * self.skill(j, Skill.BLOCK_SHEDDING)
                + 0.25 * self.skill(j, Skill.STRENGTH)
                + 0.15 * self.skill(j, Skill.AGILITY)
            )
            block = (
                0.6 * self.skill(b, Skill.RUN_BLOCKING)
                + 0.3 * self.skill(b, Skill.STRENGTH)
                + 0.1 * self.skill(b, Skill.AGILITY)
            )
            shed += 0.08 * (self.mass[j] - self.mass[b])
            if any(
                r == j and _dist(self.pos[h], self.pos[j]) < 2.2
                for h, r in self.helpers.items()
            ):
                block *= 1.3
            drift = SHED_DRIFT + (shed - block) * 0.025
            if self._wrong_way(j):
                drift -= 0.5  # fighting into the wrong gap: easy to wall off
            if self.carrier >= 0 and _dist(self.pos[j], goal) < 2.0:
                drift += 0.4  # the ball is right there: he reaches for it
            m = self.meter[j] + drift * DT + 0.35 * math.sqrt(DT) * self.rng.normal()
            m = max(m, -1.0)
            self.meter[j] = m
            if m >= 1.0:
                del self.engaged[j]
                self.assign.pop(b, None)
                self.shed_by[j] = (b, self.t)
                self.body[j] = Body.RUNNING
                self.vel[j] = _unit(goal - self.pos[j]) * self.top_speed[j] * 0.6
                self.body[b] = Body.STUMBLING
                self.body_until[b] = self.t + 0.5
                self.event(f"{self.slots[j]} sheds {self.slots[b]}")
                continue
            # Winning, the blocker drives him off the ball; losing, the
            # defender works toward the ball with the blocker on him.
            toward = _unit(goal - self.pos[j])
            if m < 0:
                drive = _unit(self.pos[j] - self.pos[b])
                self.vel[j] = drive * 1.3 * min(-m, 1.0)
            else:
                self.vel[j] = toward * (0.3 + 1.0 * m)
            self.pos[j] += self.vel[j] * DT
            spot = self.pos[j] + toward * 0.95
            step = spot - self.pos[b]
            n = math.hypot(step[0], step[1])
            limit = self.top_speed[b] * DT
            if n > limit:
                step *= limit / n
            self.vel[b] = step / DT
            self.pos[b] += step

    def _convoy(self) -> set[int]:
        return set()  # a run play's blockers have assignments of their own

    def _may_block(self, i: int) -> bool:
        # Players with a block of their own to make leave the others alone.
        if i in self.assign or i in self.helpers or i in self.assign.values():
            return False
        return super()._may_block(i)

    def _arm_tackles(self) -> None:
        """A blocked defender can still reach out for a runner going by."""
        c = self.carrier
        if self.tackled_at is not None or c < 0:
            return
        for j, b in list(self.engaged.items()):
            if self.t - self.last_tackle_try[j] < 0.7:
                continue
            if self._closest_approach(j, c) > 1.0:
                continue
            self.last_tackle_try[j] = self.t
            # Winning his block, he has a hand free.
            free = 0.15 + 0.4 * min(max(self.meter[j], 0.0), 1.0)
            if self.rng.random() >= free * self._tackle_probability(j, c):
                self.vel[c] *= 0.85  # he gets a hand on him
            else:
                del self.engaged[j]
                self.body[b] = Body.RUNNING
                self.tackled_at = self.t
                self.body[c] = self.body[j] = Body.TACKLING
                self.vel[c] *= self.FALL[0]
                self.event(f"Tackled by {self.slots[j]} off the block")
                self._fumble_check(j, c)
                return

    # ------------------------------------------------------------ result

    def _end_play(self, why: str) -> None:
        self.phase = "dead"
        self.end_reason = why

    def _result(self) -> PlayResult:
        self.replay.events = self.events
        t = round(self.t, 1)
        c = self.carrier if self.carrier >= 0 else self.qb
        end_x = float(self.pos[c][0])
        yards = min(round(end_x), self.yards_to_goal)
        if self.end_reason == "touchdown":
            yards = self.yards_to_goal
        yards = max(yards, -self.ball_on)
        outcome = Outcome.FUMBLE_LOST if self.fumble else Outcome.RUN
        self.replay.summary = f"{outcome.value}, {yards} yards"
        return PlayResult(
            outcome=outcome,
            yards=yards,
            play_time=t,
            out_of_bounds=self.out_of_bounds,
            replay=self.replay,
        )
