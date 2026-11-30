"""Blown assignments from low Awareness.

A mixin for the play engine. Before the snap each player with an
assignment that can go wrong rolls against his Awareness:

- Pass protection: a blocker misses his blitz pickup and the rusher comes
  free. The QB didn't see it coming, so he doesn't throw hot.
- Coverage: a man defender loses his man and drifts to the middle; a deep
  defender sits shallow; an under defender drops to the wrong side.
- Run fits: a front defender or linebacker steps into the wrong gap and is
  late to the ball.

These are rare for an average player and rarer still for a sharp one, but
they are where most big plays come from.
"""

import numpy as np

from src.engine.defense import FRONTS, Zone
from src.engine.players import Skill

# Chance of a blown assignment per player per play at Awareness 60; it
# scales with the square of (100 - Awareness).
BLOW_PICKUP = 0.03  # a blocker on a blitzing linebacker or back
BLOW_PICKUP_DL = 0.004  # a blocker on a down lineman
BLOW_COVERAGE = 0.008
BLOW_FIT = 0.012
WRONG_WAY_FOR = 0.5  # seconds after the handoff before he recovers


def blown_chance(awareness: float, base: float) -> float:
    return base * (max(0.0, 100.0 - awareness) / 40.0) ** 2


class Mistakes:
    blunders = True  # clock plays turn this off

    def _roll(self, i: int, base: float) -> bool:
        if not self.blunders:
            return False
        return self.rng.random() < blown_chance(self.skill(i, Skill.AWARENESS), base)

    def _blow_protection(self) -> list[int]:
        """Blockers who miss their man; returns the rushers who come free."""
        linemen = set(FRONTS[self.call.front].linemen)
        free = []
        for r, b in list(self.blocker_of.items()):
            base = BLOW_PICKUP_DL if self.slots[r] in linemen else BLOW_PICKUP
            if self._roll(b, base):
                del self.blocker_of[r]
                del self.rusher_of[b]
                free.append(r)
                self.event(f"{self.slots[b]} misses the pickup on {self.slots[r]}")
        return free

    def _blow_coverage(self) -> None:
        for d in sorted({*self.man, *self.zones}):
            if d in self.rushers or not self._roll(d, BLOW_COVERAGE):
                continue
            slot = self.slots[d]
            if d in self.man:
                r = self.man.pop(d)
                self.zones[d] = Zone((10.0, 0.0), 6.0)
                self.zone_jitter[d] = self.rng.normal(0, 0.8, 2)
                self.event(f"{slot} busts the coverage and loses {self.slots[r]}")
                continue
            z = self.zones[d]
            x, y = z.landmark
            if z.deep:
                self.zones[d] = Zone((8.0, y * 0.6), z.width * 0.6)
                self.event(f"{slot} busts the coverage and sits shallow")
            else:
                self.zones[d] = Zone((x, -y if abs(y) > 2 else y + 8.0), z.width)
                self.event(f"{slot} busts the coverage and drops to the wrong side")

    def _blow_fits(self) -> None:
        """Run game: defenders who step into the wrong gap."""
        self.wrong_gap: set[int] = set()
        for j in sorted(self.attackers | self.fillers):
            if self._roll(j, BLOW_FIT):
                self.wrong_gap.add(j)
                self.event(f"{self.slots[j]} is in the wrong gap")

    def _wrong_way(self, j: int) -> bool:
        if j not in getattr(self, "wrong_gap", ()):
            return False
        if self.handed_at is None:
            return True
        return self.t < self.handed_at + WRONG_WAY_FOR + self.players[j].reaction_delay

    def _wrong_spot(self, j: int) -> np.ndarray:
        """Where a man in the wrong gap goes: away from the play side."""
        x0, y0 = self.history[0][j]
        return np.array([max(self.pos[j][0] - 2.0, 0.5), y0 - self.side * 3.0])
