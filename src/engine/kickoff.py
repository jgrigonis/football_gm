"""Free kicks in the play engine: kickoffs, onside kicks and safety kicks.

Kickoffs follow the current NFL dynamic kickoff (design doc, special teams):

- The kicker kicks from his own 35. The other ten line up on the receiving
  team's 40; the receiving team puts nine in the setup zone (its 30 to 35)
  and up to two returners deep. Nobody but the kicker and the returners
  moves until the ball hits the ground or a returner touches it.
- The landing zone runs from the receiving team's 20 to the goal line. A
  kick that lands short of it, or goes out of bounds, gives the receiving
  team the ball at its 40. A kick into the end zone in the air is a
  touchback to the 35. A kick that lands in the zone and rolls into the end
  zone can be downed there for a touchback to the 20, or returned.
- Kickers aim for the zone, inside the 10, with hang time; a big leg puts
  some into the end zone.

An onside kick uses the traditional alignment: the kicking team on the
ball, the hands team ten yards away, and a ball skipped along the turf that
the kicking team may recover only after it has gone ten yards.

A safety kick is a punt from the 20 with the old alignment: the kicking team
runs on the kick, the return team drops back to set a wall.
"""

import math

import numpy as np

from src.engine.engine import DEFENSE, OFFENSE, SIDELINE, _dist
from src.engine.kicking import (
    FG_DRAG,
    PUNT_DRAG,
    Flight,
    KickPlaySim,
    kick_speed,
    punt_speed,
)
from src.engine.players import Lineup, Skill
from src.engine.replay import Body
from src.game.calls import Outcome, PlayResult

# Kicking team (the kicker plus ten from the defense) and receiving team
# (two returners deep, nine in the setup zone), as (x, y) from the kick spot
# with x0 standing for the setup line, filled in when the play is built.
COVERAGE = ("OLB_L", "LB_L", "CB_L", "NB", "SS", "FS", "CB_R", "MLB", "LB_R", "OLB_R")
SETUP = ("X", "DE_L", "Y", "FB", "DT_L", "Y2", "DE_R", "W", "Z")
RETURNERS = ("RB", "H")


def free_kick_lineup(team_offense: Lineup, team_defense: Lineup) -> Lineup:
    """One team's whole roster as a single lineup (the offense and defense
    slot names don't overlap), for units that mix the two."""
    return Lineup({**team_offense.players, **team_defense.players})


# Yards from where an onside hop comes down that a hands-team man reads
# it and goes to meet it.
HANDS_READ = 7.0


class KickoffSim(KickPlaySim):
    """A kickoff, onside kick or safety kick. Build it, call run(), read the
    result."""

    PLAY_NAME = "Kickoff"
    FIRST_EVENT = "Kickoff"
    TACKLE_BASE = 0.6
    HOLD = 1.5  # a setup-zone block on a cover man, mean seconds
    SHED_NEAR = 2.5  # yards: a blocked cover man reaches for a passing returner
    REACH = 1.4  # open-field blocks: a cover man running past gets picked up
    MAX_BLOCKS = 2  # blocks a man can make, or take, on one return
    ONSIDE_SPEED = 12.0  # yards a second off the tee, into the turf
    ONSIDE_SECURE = 0.3  # base chance to come up with a hopping ball

    def __init__(
        self,
        kicking: Lineup,
        receiving: Lineup,
        ball_on: int,
        rng: np.random.Generator,
        mirror: bool = False,
        kind: str = "kickoff",  # or "onside", "safety"
        landing_zone: int = 20,
        setup_line: int = 40,
    ):
        if kind not in ("kickoff", "onside", "safety"):
            raise ValueError(kind)
        self.kind = kind
        self.PLAY_NAME = {
            "kickoff": "Kickoff",
            "onside": "Onside Kick",
            "safety": "Safety Kick",
        }[kind]
        to_goal = 100 - ball_on
        self.goal_x = float(to_goal)
        self.zone_x = float(to_goal - landing_zone)
        unit, ret = self._alignment(to_goal, setup_line)
        super().__init__(kicking, receiving, ball_on, rng, mirror, unit, ret)
        self.kicker = self.i(OFFENSE, "P" if kind == "safety" else "K")
        self.returners = [self.i(DEFENSE, s) for s in RETURNERS]
        self.cover = [i for i in self.unit(OFFENSE) if i != self.kicker]
        self.blockers = [i for i in self.unit(DEFENSE) if i not in self.returners]
        self.released = False
        self.returner: int | None = None
        self.kick_t = 0.9 if kind != "safety" else 2.0
        self.touchback = False
        self.downed_in_end_zone = False
        self.short = False
        self.recovered_by: int | None = None
        self.wall_spots: dict[int, np.ndarray] = {}
        self.lane_y = 0.0
        self.catch_t_ret = 99.0
        self.dead_spot: float | None = None
        self.rushers: list[int] = []
        self.blocks_on = [0] * self.n
        self.assigned: dict[int, int] = {}
        self.blocks_by = [0] * self.n

    def _alignment(self, to_goal: int, setup_line: int):
        self.line_x = 0.0
        if self.kind == "onside":
            # Traditional: everyone on the ball, the hands team ten yards
            # off, two more deep.
            unit = {"K": (-6.0, 0.0)}
            for k, s in enumerate(COVERAGE):
                y = (-1) ** k * (3.0 + 4.6 * (k // 2))
                unit[s] = (-6.0, y)  # a running start
            ret = {}
            for k, s in enumerate(SETUP):
                y = (-1) ** k * (2.0 + 4.0 * (k // 2)) if k else 0.0
                ret[s] = (11.0 if k < 7 else 16.0, y)
            ret["RB"], ret["H"] = (24.0, -6.0), (24.0, 6.0)
            return unit, ret
        if self.kind == "safety":
            unit = {"P": (-1.0, 0.0)}
            for k, s in enumerate(COVERAGE):
                y = (-1) ** k * (3.0 + 4.6 * (k // 2))
                unit[s] = (-1.0, y)
            ret = {}
            for k, s in enumerate(SETUP):
                y = (-1) ** k * (3.0 + 5.0 * (k // 2)) if k else 0.0
                ret[s] = (12.0 if k < 5 else 20.0, y)
            ret["RB"], ret["H"] = (50.0, -5.0), (44.0, 5.0)
            return unit, ret
        x0 = float(to_goal - setup_line)  # the receiving team's 40
        self.line_x = x0
        unit = {"K": (-6.0, -1.5)}
        for k, s in enumerate(COVERAGE):
            side = -1 if k < 5 else 1
            unit[s] = (x0, side * (4.0 + 5.0 * (k % 5)))
        ret = {}
        for k, s in enumerate(SETUP):
            front = k % 4 != 3
            y = (k - 4) * 5.6
            ret[s] = (x0 + (5.0 if front else 9.5), y)
        ret["RB"] = (to_goal - 3.0, -6.5)
        ret["H"] = (to_goal - 8.0, 6.5)
        return unit, ret

    # ---------------------------------------------------------------- run

    def _snap(self) -> None:
        self.phase = "approach"

    def decide_kick(self, i: int) -> tuple[np.ndarray, float]:
        here = self.pos[i]
        if i == self.kicker:
            if self.phase == "approach":
                return np.array([0.0, 0.0]), 0.75
            return self._safety_man(i, here)
        if self.phase == "approach":
            if self.kind == "onside" and self.team[i] == OFFENSE:
                # Timed to hit the line as the ball is kicked.
                return np.array([0.0, here[1]]), 1.0
            if self.kind == "safety":
                return here + np.array([0.4, 0.0]), 0.3
            return here, 0.0
        if self.kind == "onside" and self.team[i] == DEFENSE:
            # The hands team holds its ground and lets the ball come to it,
            # but the men nearest where the hop comes down go up for it.
            bx, by, _ = self.ball.position(self.t)
            near_land = _dist(here, self.ball.land) < HANDS_READ
            if _dist(here, (bx, by)) > 4.0 and bx < 10.0 and not near_land:
                return here, 0.3
            return self._chase_ball(i)
        if self.kind == "onside" or self.phase == "muff":
            return self._chase_ball(i)
        if i in self.returners:
            return self._decide_returner(i, here)
        if not self.released and self.kind == "kickoff":
            return here, 0.0
        if self.team[i] == OFFENSE:
            return self._cover(i, here)
        return self._block(i, here)

    def _cover(self, i: int, here: np.ndarray) -> tuple[np.ndarray, float]:
        """Run to the ball in lanes, then squeeze on the returner."""
        if self.ball is None:
            return here, 0.5
        target = (
            self.pos[self.returner] if self.returner is not None else self.ball.land
        )
        lane = float(np.clip(self.start[i][1] * 0.3, -8, 8))
        near = _dist(here, target)
        aim = np.array([target[0], target[1] + lane * min(1.0, near / 20)])
        return aim, 1.0

    def _block(self, i: int, here: np.ndarray) -> tuple[np.ndarray, float]:
        """Setup-zone players take the nearest cover man coming at them, or
        drop to their spot in the wall."""
        spot = self.wall_spots.get(i)
        best = None
        j = self.assigned.get(i)
        if (
            j is not None
            and j not in self.run_blocks
            and i not in self.shed.get(j, ())
            and self.blocks_on[j] < self.MAX_BLOCKS
            and self.blocks_by[i] < self.MAX_BLOCKS
            and _dist(self.pos[j], here) < 15
        ):
            best = (0.0, j)
        for j in self.cover if best is None else ():
            if j in self.run_blocks or i in self.shed.get(j, ()):
                continue
            if (
                self.blocks_on[j] >= self.MAX_BLOCKS
                or self.blocks_by[i] >= self.MAX_BLOCKS
            ):
                continue
            d = _dist(self.pos[j], here)
            if d < 10 and (best is None or d < best[0]):
                best = (d, j)
        if best is not None:
            j = best[1]
            r = self.pos[self.returner] if self.returner is not None else self.ball.land
            to_r = r - self.pos[j]
            n = math.hypot(*to_r)
            # Cut him off: where he'll be a moment from now, on the
            # returner's side of him.
            lead = min(0.5, _dist(self.pos[j], here) / 12)
            return self.pos[j] + self.vel[j] * lead + (
                to_r / n if n > 1e-6 else 0
            ) * 0.8, 1.0
        if spot is not None:
            return spot, 0.9
        return here, 0.5

    def _decide_returner(self, i: int, here: np.ndarray) -> tuple[np.ndarray, float]:
        if self.ball is None:
            return here, 0.5
        if i == self.returner:
            if self.phase == "loose":
                bx, by, _ = self.ball.position(self.t + 0.2)
                return np.array([bx, by]), 1.0
            # Settle a couple of yards behind it, then step up into the
            # catch so he's moving when he has it.
            land = np.asarray(self.ball.land, dtype=float)
            if self.t < self.ball.land_t - 0.8:
                return land + np.array([2.0, 0.0]), 1.0
            return land + np.array([-3.0, 0.0]), 0.6
        # The other returner leads the way.
        if self.returner is not None:
            return self.pos[self.returner] + np.array([-4.0, 0.0]), 0.9
        return here, 0.5

    # ---------------------------------------------------------- contests

    def contests(self) -> None:
        self._release_blocks()
        if self.phase == "approach":
            if self.t >= self.kick_t:
                self._kick()
            return
        if self.kind == "onside":
            self._onside_scramble()
            return
        self._contacts()
        if self.phase == "air":
            if self.t >= self.ball.land_t:
                self._lands()
            else:
                self._try_catch(in_air=True)
        elif self.phase == "loose":
            self._loose()
        elif self.phase == "run":
            self._shed_to_tackle()
            self._run_contests()

    def _contacts(self) -> None:
        if not self.released:
            return
        # A blocker gets a couple of blocks in; a cover man who beats two
        # blocks is free.
        cover = [j for j in self.cover if self.blocks_on[j] < self.MAX_BLOCKS]
        lead = [r for r in self.returners if r != self.carrier and self.carrier >= 0]
        blockers = [
            b for b in self.blockers + lead if self.blocks_by[b] < self.MAX_BLOCKS
        ]
        before = set(self.run_blocks)
        self._line_contacts(cover, blockers, self.HOLD, self.REACH)
        for j in cover:
            if j in self.run_blocks and j not in before:
                self.blocks_on[j] += 1
                self.blocks_by[self.run_blocks[j][0]] += 1

    def _downfield_blocks(self) -> None:
        """Blocks on a return all come from _contacts, a couple per man."""

    def _shed_to_tackle(self) -> None:
        """A cover man in a block who sees the returner coming by gets off it
        to make the play: more often for a better shedder."""
        c = self.carrier
        for j in self.cover:
            if (
                j not in self.run_blocks
                or _dist(self.pos[j], self.pos[c]) > self.SHED_NEAR
            ):
                continue
            p = 0.15 + self.skill(j, Skill.BLOCK_SHEDDING) * 0.002
            if self.rng.random() < p:
                b = self.run_blocks.pop(j)[0]
                self.body[j] = Body.RUNNING
                if b in self.run_blocks and self.run_blocks[b][0] == j:
                    del self.run_blocks[b]
                    if self.body[b] == Body.ENGAGED:
                        self.body[b] = Body.RUNNING

    def _kick(self) -> None:
        k = self.kicker
        if self.kind == "onside":
            return self._onside_kick()
        if self.kind == "safety":
            power, acc = (
                self.skill(k, Skill.PUNT_POWER),
                self.skill(k, Skill.PUNT_ACCURACY),
            )
            speed = punt_speed(power) * self.conditions.kick_factor
            speed *= self.rng.normal(1.0, 0.035)
            angle, drag, z0 = self.rng.normal(55.0, 2.5), PUNT_DRAG, 1.0
            miss = self.rng.normal(0, 3.0 + (100 - acc) * 0.05)
        else:
            power, acc = (
                self.skill(k, Skill.KICK_POWER),
                self.skill(k, Skill.KICK_ACCURACY),
            )
            angle, drag, z0 = self.rng.normal(52.0, 2.0), FG_DRAG, 0.1
            # Aim inside the 10 with hang time; a big leg can't help putting
            # some into the end zone.
            target = self.goal_x + self.rng.normal(-1.0, 3.0)
            # Off a tee with a run-up he has more leg than on a field goal;
            # he plays the wind to land it where he wants.
            most = kick_speed(power) * 1.12 * self.conditions.kick_factor
            speed = min(self._speed_for(target, angle), most)
            speed *= self.rng.normal(1.0, 0.035 + (100 - acc) * 0.0003)
            miss = self.rng.normal(0, 3.0 + (100 - acc) * 0.04)
        a, h = math.radians(angle), math.radians(miss)
        v = (
            speed * math.cos(a) * math.cos(h),
            speed * math.cos(a) * math.sin(h),
            speed * math.sin(a),
        )
        start = (0.0, 0.0, z0)
        self.ball = Flight(
            start, v, self.t, drag, self.rng, bounce=True, wind=self.wind
        )
        self.phase = "air"
        self.event("Kick away")
        if self.kind == "safety":
            self.released = True
        # The nearer returner takes it.
        land = self.ball.land
        self.returner = min(self.returners, key=lambda r: _dist(self.pos[r], land))
        self._plan_wall()

    def _speed_for(self, carry: float, angle: float) -> float:
        a = math.radians(angle)
        lo, hi = 15.0, 40.0
        for _ in range(16):
            mid = (lo + hi) / 2
            f = Flight(
                (0.0, 0.0, 0.1),
                (mid * math.cos(a), 0.0, mid * math.sin(a)),
                0.0,
                FG_DRAG,
                wind=self.wind,
            )
            if f.land[0] < carry:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def _plan_wall(self) -> None:
        """The return's lane through the setup zone (middle, or a seam to
        one side), and spots to fall back to for blockers with nobody to
        block."""
        land = self.ball.land
        side = (-1.0, 1.0)[int(self.rng.integers(2))]
        self.lane_y = side * float(self.rng.choice((0.0, 6.0, 12.0)))
        # Man for man across the field, leaving the cover man farthest from
        # the return lane for the returner to beat.
        cover = sorted(self.cover, key=lambda j: self.pos[j][1])
        cover.remove(max(cover, key=lambda j: abs(self.pos[j][1] - self.lane_y)))
        blockers = sorted(self.blockers, key=lambda b: self.pos[b][1])
        self.assigned = dict(zip(blockers, cover))
        for k, j in enumerate(self.blockers):
            x = min(land[0], self.goal_x) - 8.0 - 2.5 * (k % 5)
            y = self.lane_y - side * (4.0 + 3.0 * (k // 5))
            self.wall_spots[j] = np.array([x, y])

    def _release(self) -> None:
        if not self.released:
            self.released = True

    def _try_catch(self, in_air: bool) -> None:
        """The returner gets to the ball: a catch on the fly, or picking up a
        bouncing ball. Muffs come from Hands."""
        r = self.returner
        x, y, z = self.ball.position(self.t)
        if z > 2.2 or _dist(self.pos[r], (x, y)) > 1.1 or self.body[r] != Body.RUNNING:
            return
        self._release()
        hands = self.skill(r, Skill.HANDS)
        muff = (0.004 if in_air else 0.012) * (60 / max(hands, 1)) ** 2
        muff *= self.conditions.ball_security
        if self.rng.random() < muff:
            self.event("Muffed!")
            heading = self.rng.uniform(0, 2 * math.pi)
            sp = self.rng.uniform(1, 4)
            self.ball = Flight(
                (x, y, 0.6),
                (sp * math.cos(heading), sp * math.sin(heading), 1.2),
                self.t,
                (0.0, 0.0),
                self.rng,
                bounce=True,
            )
            self.phase = "muff"
            return
        self.pos[r] = (x, y)
        self.catch_x = x
        if x >= self.goal_x:
            # In the end zone. Caught on the fly, a knee is a touchback to the
            # 35, so he takes it unless he's at the front of the end zone. A
            # ball that landed in the zone and rolled in comes out only to
            # the 20 if he downs it, so he brings that out unless he's deep.
            cov = min(_dist(self.pos[j], self.pos[r]) for j in self.cover)
            deep = x - self.goal_x
            if in_air:
                down = deep > 3.0 or cov < 10 or self.rng.random() < 0.4
            else:
                down = deep > 7.0 or cov < 6
            if down:
                if in_air:
                    self.touchback = True
                else:
                    self.downed_in_end_zone = True
                self.event("Downed in the end zone")
                self._end_play("touchback")
                return
        self.event(f"Fielded by {self.slots[r]}")
        self.carrier = r
        self.catch_t_ret = self.t
        self.ball = None
        self.phase = "run"
        self.vel[r] *= 0.5

    def _lands(self) -> None:
        """The ball comes down untouched."""
        land = self.ball.land
        out = self.ball.leaves_field()
        if out is not None and out[0] <= self.ball.land_t + 0.01:
            self.out_of_bounds = True
            self.event("Out of bounds")
            self._end_play("out of bounds")
            return
        if self.kind == "kickoff":
            if land[0] >= self.goal_x:
                self.touchback = True
                self.event("Into the end zone. Touchback")
                self._end_play("touchback")
                return
            if land[0] < self.zone_x:
                self.short = True
                self.event("Short of the landing zone")
                self._end_play("short")
                return
        self._release()
        self.event("It's down")
        self.phase = "loose"

    def _loose(self) -> None:
        x, y, _ = self.ball.position(self.t)
        if abs(y) >= SIDELINE:
            self.out_of_bounds = True
            self.event("Out of bounds")
            self._end_play("out of bounds")
            return
        if x >= self.goal_x + 10:
            self.touchback = True
            self._end_play("touchback")
            return
        self._try_catch(in_air=False)
        if self.phase != "loose":
            return
        # A kicking-team man may not recover a kickoff that a returner
        # hasn't touched (it's dead where he downs it, receiving team's
        # ball); only a muff is anybody's.
        for j in self.cover:
            if _dist(self.pos[j], (x, y)) < 0.8 and self.body[j] == Body.RUNNING:
                self.dead_spot = x
                self.event(f"Downed by {self.slots[j]}")
                self._end_play("downed")
                return

    def tick(self) -> None:
        if self.phase == "muff":
            self._muff_scramble()
        super().tick()

    def _muff_scramble(self) -> None:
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
        self.recovered_by = self.team[i]
        self.dead_spot = bx
        self._end_play("recovered")

    # ------------------------------------------------------------- onside

    def _onside_kick(self) -> None:
        """The high hop: the ball driven down into the turf a few yards out
        so it kicks up high and comes down ten to fifteen yards on, toward
        one side, where both teams meet it."""
        side = (-1.0, 1.0)[int(self.rng.integers(2))]
        acc = self.skill(self.kicker, Skill.KICK_ACCURACY)
        heading = math.radians(side * self.rng.normal(12.0, 4.0 + (100 - acc) * 0.05))
        # Into the turf at three or four yards, then one big hop.
        first = self.rng.uniform(2.5, 4.0)
        t1 = first / 14.0
        hop_v = self.rng.normal(self.ONSIDE_SPEED * 0.45, 1.0)  # forward, yd/s
        up = max(2.0, self.rng.normal(8.5, 1.5) - (100 - acc) * 0.02)  # vz
        pts = []
        for k in range(int(t1 / 0.01) + 1):
            s = k * 0.01
            pts.append((self.t + s, first * s / t1, 0.0, 0.3 * (1 - s / t1)))
        hop = 2 * up / 9.8
        for k in range(1, int(hop / 0.01) + 1):
            s = k * 0.01
            pts.append((self.t + t1 + s, first + hop_v * s, 0.0, up * s - 4.9 * s * s))
        x, t = first + hop_v * hop, self.t + t1 + hop
        land_t = t
        v = hop_v * self.rng.uniform(0.3, 0.6)  # skips on and slows
        while v > 0.05:
            v = max(0.0, v - 3.0 * 0.01)
            x += v * 0.01
            t += 0.01
            pts.append((t, x, 0.0, 0.0))
        arr = np.array(pts)
        c, sn = math.cos(heading), math.sin(heading)
        xs, ys = arr[:, 1] * c, arr[:, 1] * sn
        ball = Flight((0.0, 0.0, 0.1), (1.0, 0.0, 1.0), self.t, (0.0, 0.0))
        ball.ts = arr[:, 0]
        ball.xyz = np.column_stack([xs, ys, arr[:, 3]])
        ball.land_t = land_t
        ball.land = np.array(ball.position(land_t)[:2])
        ball.rest_t = float(ball.ts[-1])
        ball.rest = ball.xyz[-1, :2].copy()
        self.ball = ball
        self.phase = "loose"
        self.released = True
        self.event("Onside kick")

    def _onside_scramble(self) -> None:
        x, y, z = self.ball.position(self.t)
        if abs(y) >= SIDELINE:
            self.out_of_bounds = True
            self.recovered_by = DEFENSE
            self.dead_spot = x
            self.event("Out of bounds")
            self._end_play("out of bounds")
            return
        if z > 1.6:
            return
        for i in sorted(range(self.n), key=lambda i: _dist(self.pos[i], (x, y))):
            if _dist(self.pos[i], (x, y)) > 0.8 or self.body[i] != Body.RUNNING:
                break
            if self.team[i] == OFFENSE and (x < 10.0 or i == self.kicker):
                continue  # not until it's gone ten yards
            # A bouncing ball is hard to hold: Hands, and a crowd around it.
            crowd = sum(
                1
                for j in range(self.n)
                if j != i
                and _dist(self.pos[j], (x, y)) < 1.5
                and self.body[j] == Body.RUNNING
            )
            secure = (
                self.ONSIDE_SECURE + self.skill(i, Skill.HANDS) * 0.004 - 0.07 * crowd
            )
            if self.rng.random() < secure:
                self.recovered_by = self.team[i]
                self.dead_spot = x
                self.event(f"Recovered by {self.slots[i]}")
                self._end_play("recovered")
                return
            self.body[i] = Body.STUMBLING
            self.body_until[i] = self.t + 0.5
            self.event(f"Off the hands of {self.slots[i]}")
        if self.t > self.ball.rest_t + 1.5:
            self.recovered_by = DEFENSE
            self.dead_spot = x
            self._end_play("recovered")

    # ------------------------------------------------------------- return

    def _safety_man(self, i: int, here: np.ndarray) -> tuple[np.ndarray, float]:
        """The kicker hangs back as the last line: a dozen yards in front of
        the ball, then he comes up once the returner is close."""
        if self.ball is None and self.carrier < 0:
            return here, 0.5
        r = self.pos[self.carrier] if self.carrier >= 0 else self.ball.land
        if self.carrier >= 0 and _dist(here, r) < 9.0:
            return super()._decide_run_phase(i)
        x = r[0] - 15.0
        if not self.released:
            x = min(x, self.line_x - 3.0)  # he may not pass the line yet
        return np.array([x, r[1] * 0.6]), 0.9

    def _decide_run_phase(self, i: int) -> tuple[np.ndarray, float]:
        """Setup-zone blockers keep taking cover men on, the kicker plays
        safety; the rest is an ordinary carry."""
        if i == self.kicker and self.body[i] == Body.RUNNING:
            return self._safety_man(i, self.pos[i])
        if i in self.blockers and i != self.carrier and i not in self.run_blocks:
            if self.body[i] in (Body.DOWN, Body.TACKLING):
                return self.pos[i], 0.0
            return self._block(i, self.pos[i])
        return super()._decide_run_phase(i)

    def _decide_carrier(self, i: int) -> tuple[np.ndarray, float]:
        if (
            self.body[i] != Body.TACKLING
            and self.t < self.catch_t_ret + 1.0
            and abs(self.pos[i][1] - self.lane_y) > 3.0
        ):
            return np.array([self.pos[i][0] - 9.0, self.lane_y]), 1.0
        return super()._decide_carrier(i)

    # ------------------------------------------------------------- result

    def _spot_for_receiver(self, x: float) -> int:
        """A spot (kick coordinates) as yards from the receiving team's own
        goal line."""
        return round(self.goal_x - x)

    def _result(self) -> PlayResult:
        self.replay.events = self.events
        t = round(self.t, 1)
        if self.kind == "onside":
            if self.recovered_by == OFFENSE:
                result = PlayResult(
                    Outcome.ONSIDE_RECOVERED,
                    return_spot=round(self.ball_on + self.dead_spot),
                    play_time=t,
                )
            else:
                spot = self._spot_for_receiver(self.dead_spot or 10.0)
                result = PlayResult(Outcome.KICK_RETURN, return_spot=spot, play_time=t)
        elif self.touchback or self.downed_in_end_zone:
            result = PlayResult(Outcome.KICK_TOUCHBACK, downed=self.downed_in_end_zone)
        elif self.short:
            result = PlayResult(Outcome.KICK_SHORT, play_time=t)
        elif self.out_of_bounds and self.carrier < 0:
            result = PlayResult(Outcome.KICK_OUT_OF_BOUNDS, play_time=t)
        elif self.recovered_by is not None:
            mine = self.recovered_by == OFFENSE
            spot = (
                round(self.ball_on + self.dead_spot)
                if mine
                else self._spot_for_receiver(self.dead_spot)
            )
            result = PlayResult(
                Outcome.KICK_RETURN,
                return_spot=spot,
                play_time=t,
                kicking_team_ball=mine,
            )
        elif self.dead_spot is not None:
            spot = self._spot_for_receiver(self.dead_spot)
            result = PlayResult(
                Outcome.KICK_RETURN, return_spot=max(spot, 1), play_time=t
            )
        else:
            end = float(self.pos[self.returner][0])
            spot = self._spot_for_receiver(end)
            if self.end_reason == "touchdown":
                spot = 100
            if self.fumble:  # the kicking team has it where he went down
                spot = round(self.ball_on + end)
            result = PlayResult(
                Outcome.KICK_RETURN,
                return_spot=spot,
                return_yards=round(self.catch_x - end),
                play_time=t,
                kicking_team_ball=self.fumble,
                out_of_bounds=self.out_of_bounds,
            )
        self.replay.summary = result.outcome.value
        return PlayResult(**{**result.__dict__, "replay": self.replay})
