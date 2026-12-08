"""Coverage-reading route adjustments.

A mixin for the pass engine. A route can carry a rule (see ADJUST_RULES in
plays.py). The receiver reads man or zone as he runs it and adjusts; the
QB reads the same coverage once at the snap. Awareness (and Route running,
for the receiver) sets how often each gets it right. When the two read it
differently the QB throws to the route he expected, not the one being run,
which ends in an incompletion or worse.
"""

import numpy as np

from src.engine.players import Skill

SIT_AFTER = 3.0  # yards along the crossing leg before he looks for a window
WINDOW_LOOK = 6.0  # how far ahead along the leg he looks for one
CHOICE_BREAK = 7.0  # yards a choice route works away from a man defender


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-9 else np.zeros(2)


def misread_chance(skill: float) -> float:
    """How often a player reads man for zone or the other way round."""
    return 0.01 + max(0.0, 100.0 - skill) * 0.001


class RouteReads:
    def _setup_reads(self) -> None:
        rules = getattr(self.play, "adjust", {}) or {}
        self.adjust_rule = {
            self.index[s]: rule
            for s, rule in rules.items()
            if self.index[s] in self.route_points
        }
        # Receiver -> what he read and did ("man" / "zone"); filled in when
        # he makes his read.
        self.read_as: dict[int, str] = {}
        # What the QB expects each receiver to do, and that receiver's
        # other version of the route: (start, start time, points, sits).
        self.qb_expects: dict[int, str] = {}
        self.other_route: dict[int, tuple[np.ndarray, float, list, bool]] = {}
        # Pre-snap motion can tell him man or zone before the snap.
        self.qb_misread = bool(
            self.adjust_rule
            and self._qb_motion_misread(
                misread_chance(self.skill(self.qb, Skill.AWARENESS)), self.rng
            )
        )

    def _coverage_on(self, r: int) -> str:
        return "man" if r in self.man.values() else "zone"

    def _check_adjust(self, i: int) -> None:
        """Make the read once the route reaches its decision point."""
        rule = self.adjust_rule.get(i)
        if rule is None or i in self.read_as:
            return
        pts = self.route_points[i]
        step = self.route_step[i]
        if step != len(pts) - 1 or len(pts) < 2:
            return
        here = self.pos[i]
        leg = _unit(pts[-1] - pts[-2])
        if rule == "sit_vs_zone" and float((here - pts[-2]) @ leg) < SIT_AFTER:
            return
        truth = self._coverage_on(i)
        skill = (
            self.skill(i, Skill.AWARENESS) + self.skill(i, Skill.ROUTE_RUNNING)
        ) / 2
        read = truth
        if self.rng.random() < misread_chance(skill):
            read = "zone" if truth == "man" else "man"
            self.event(f"{self.slots[i]} misreads the coverage")
        qb_read = (
            truth if not self.qb_misread else ("zone" if truth == "man" else "man")
        )
        variants = {
            "zone": self._zone_version(i, rule, leg),
            "man": self._man_version(i, rule, leg),
        }
        pts_run, sits = variants[read]
        self.route_points[i] = pts_run
        self.route_sits[i] = sits
        self.route_step[i] = len(pts_run) - 1
        self.read_as[i] = read
        self.qb_expects[i] = qb_read
        if qb_read != read:
            other_pts, other_sits = variants[qb_read]
            self.other_route[i] = (here.copy(), self.t, other_pts, other_sits)
        if rule == "sit_vs_zone" and read == "zone":
            self.event(f"{self.slots[i]} sits down against zone")
        elif rule == "choice" and read == "man":
            self.event(f"{self.slots[i]} breaks away from man coverage")

    def _zone_version(self, i: int, rule: str, leg: np.ndarray):
        pts = self.route_points[i]
        if rule == "choice":
            return list(pts), True
        # Sit in the open window: the point just ahead along the leg that is
        # farthest from the defenders he can see.
        here = self.pos[i]
        defenders = [
            self.perceived(i, j) for j in range(11, 22) if j not in self.rushers
        ]
        best, spot = -1.0, here + leg
        for ahead in np.arange(1.0, WINDOW_LOOK + 0.01, 1.0):
            p = here + leg * ahead
            room = min((float(np.hypot(*(d - p))) for d in defenders), default=9.0)
            room -= 0.15 * ahead  # sooner is better, all else equal
            if room > best:
                best, spot = room, p
        return [*pts[:-1], spot], True

    def _man_version(self, i: int, rule: str, leg: np.ndarray):
        pts = self.route_points[i]
        if rule == "sit_vs_zone":
            return list(pts), False
        # Choice against man: break away from his leverage.
        here = self.pos[i]
        d = next((d for d, r in self.man.items() if r == i), None)
        if d is not None:
            away = 1.0 if self.perceived(i, d)[1] < here[1] else -1.0
        else:
            away = 1.0 if here[1] >= 0 else -1.0
        spot = here + np.array([0.8, away * CHOICE_BREAK])
        return [*pts[:-1], spot], False

    def _expected_spot(self, r: int):
        """Where the QB thinks receiver ``r`` is going, if the two of them
        read the coverage differently: (position, velocity, sit spot)."""
        other = self.other_route.get(r)
        if other is None:
            return None
        start, t0, pts, sits = other
        if sits:
            spot = pts[-1]
            return spot.copy(), np.zeros(2), spot
        leg = _unit(pts[-1] - (pts[-2] if len(pts) > 1 else start))
        v = leg * 0.85 * self.top_speed[r]
        return start + v * (self.t - t0), v, None
