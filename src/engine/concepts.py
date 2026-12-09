"""Pass concepts beyond routes: play-action, screens and stalk blocks.

A mixin for the pass engine. Each piece only switches on when the play
asks for it, so a plain dropback runs exactly as before.

- Play-action: the QB and back show a handoff. Linebackers and box safeties
  read run and step up before they see the ball is still in the QB's hands;
  Awareness sets how long they bite. A boot rolls the QB out away from the
  fake.
- Screens: the line sets, lets its rushers go, and releases downfield to
  lead for the screen man, who catches it behind the line.
- Stalk blocks: a receiver blocks the nearest defender in front of him
  instead of running a route.
"""

import numpy as np

from src.engine.defense import FRONTS
from src.engine.formations import OL
from src.engine.plays import STALK
from src.engine.players import Skill
from src.engine.replay import Body

FAKE_TIME = 0.6  # seconds the QB and back spend selling the handoff

# Seconds a linebacker (or a box safety) sells out to a play fake beyond his
# reaction time, before an awareness penalty.
PA_BITE = 0.15


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-9 else np.zeros(2)


class Concepts:
    def _setup_concepts(self) -> None:
        play = self.play
        self.stalkers = {self.index[s] for s, r in play.routes.items() if r == STALK}
        # Play-action. Plays are written with the fake going right.
        self.fake_side = -1.0 if self.mirror else 1.0
        self.fake_until = FAKE_TIME if play.action else 0.0
        self.bite_until: dict[int, float] = {}
        if play.action:
            front = FRONTS[self.call.front]
            for i in range(11, 22):
                slot = self.slots[i]
                box_safety = slot in ("SS", "FS") and self.pos[i][0] < 9.0
                if slot in front.linebackers or box_safety:
                    aw = self.skill(i, Skill.AWARENESS)
                    self.bite_until[i] = PA_BITE + self.reaction(i) + (100 - aw) * 0.006
        # Screens.
        self.screen = self.index.get(play.screen) if play.screen else None
        self.escorts: dict[int, np.ndarray] = {}  # lineman -> spot to lead at
        self.screen_read = dict(play.reads).get(play.screen, 1.5)
        self.screen_release = max(0.2, self.screen_read - 0.6)

    # ------------------------------------------------------------ decide

    def _fake_spot(self, i: int) -> np.ndarray | None:
        """Where the QB or back stands while selling the handoff."""
        if self.t >= self.fake_until:
            return None
        fs = self.fake_side
        if self.play.form.under_center:
            mesh = np.array([-3.2, fs * 0.6])
        else:
            mesh = np.array([self.history[0][self.qb][0], fs * 0.4])
        if i == self.qb:
            return mesh - np.array([0.0, fs * 0.5])
        if i == self.index.get("RB"):
            return mesh + np.array([0.4, fs * 0.3])
        return None

    def _qb_spot(self) -> np.ndarray:
        if self.play.action == "boot":
            return np.array([-6.0, -self.fake_side * 6.5])
        return np.array([-self.play.drop_depth, 0.0])

    def _bitten(self, j: int) -> bool:
        return self.phase == "pocket" and self.t < self.bite_until.get(j, 0.0)

    def _decide_bite(self, j: int) -> tuple[np.ndarray, float]:
        """He reads run: downhill toward the line of scrimmage."""
        x0, y0 = self.history[0][j]
        return np.array([max(x0 - 2.5, 2.0), y0 + self.fake_side * 0.8]), 0.8

    def _ball_spot(self) -> np.ndarray:
        if self.phase == "run" and self.carrier >= 0:
            return self.pos[self.carrier]
        if self.ball is not None:
            return self.ball.end
        if self.screen is not None:
            return self.route_points[self.screen][-1]
        return self.pos[self.qb]

    def _stalk_targets(self) -> dict[int, int]:
        """Who each stalk blocker takes: the defenders nearest the ball,
        shared out so two blockers don't take the same man."""
        if getattr(self, "_stalk_at", None) == self.t:
            return self._stalk_cache
        ball = self._ball_spot()
        free = [
            j
            for j in range(11, 22)
            if j not in self.rushers
            and self.body[j] == Body.RUNNING
            and j not in self.run_blocks
            and float(np.hypot(*(self.pos[j] - ball))) < 15
        ]
        pairs = sorted(
            (
                float(np.hypot(*(self.pos[j] - ball)))
                + float(np.hypot(*(self.pos[j] - self.pos[i]))),
                i,
                j,
            )
            for i in self.stalkers
            if i not in self.run_blocks
            for j in free
        )
        claim: dict[int, int] = {}
        for _, i, j in pairs:
            if i not in claim and j not in claim.values():
                claim[i] = j
        self._stalk_at, self._stalk_cache = self.t, claim
        return claim

    def _decide_stalker(self, i: int) -> tuple[np.ndarray, float]:
        here = self.pos[i]
        j = self._stalk_targets().get(i)
        if j is None:
            return here + np.array([1.0, 0.0]), 0.4
        p = self.perceived(i, j)
        # Stay between him and the ball.
        return p + _unit(self._ball_spot() - p) * 0.9, 1.0

    def _decide_escort(self, i: int) -> tuple[np.ndarray, float]:
        if self.t < self.screen_release:
            return self._decide_blocker(i)
        spot = self.escorts[i]
        # Pick up anyone who comes at the spot.
        for j in range(11, 22):
            if self.body[j] != Body.RUNNING or j in self.run_blocks:
                continue
            if j in self.rushers:
                continue
            p = self.perceived(i, j)
            if float(np.hypot(*(p - spot))) < 3.0:
                return p + _unit(self._ball_spot() - p) * 0.9, 1.0
        return spot, 0.9

    # ---------------------------------------------------------- contests

    def _concept_contests(self) -> None:
        if self.screen is not None and not self.escorts:
            if self.t >= self.screen_release:
                self._release_screen()
        # Stalk blocks and escorts meet defenders: a block of a second or two.
        for i in (*self.stalkers, *self.escorts):
            if i in self.run_blocks or self.body[i] != Body.RUNNING:
                continue
            if i in self.escorts and self.t < self.screen_release:
                continue
            for j in range(11, 22):
                if self.body[j] != Body.RUNNING or j in self.run_blocks:
                    continue
                if j in self.engaged:
                    continue
                if j in self.rushers:
                    continue  # the line's men, or ones he let go on purpose
                if float(np.hypot(*(self.pos[i] - self.pos[j]))) < 0.95:
                    until = self.t + self.rng.uniform(1.0, 2.2)
                    self.run_blocks[i] = (j, until)
                    self.run_blocks[j] = (i, until)
                    self.body[i] = self.body[j] = Body.ENGAGED
                    break
        for i in list(self.run_blocks):
            if self.t >= self.run_blocks[i][1]:
                del self.run_blocks[i]
                if self.body[i] == Body.ENGAGED:
                    self.body[i] = Body.RUNNING

    def _release_screen(self) -> None:
        """The line lets its men go and heads out in front of the screen."""
        catch = self.route_points[self.screen][-1]
        side = 1.0 if catch[1] >= 0 else -1.0
        # Out in front of the catch, a convoy wider than the man it leads.
        offsets = [(3.5, -2.5), (3.5, 2.5), (6.5, 0.0), (5.5, -5.0), (5.5, 5.0)]
        linemen = sorted(
            (self.index[s] for s in OL), key=lambda b: -self.pos[b][1] * side
        )
        for b, (dx, dy) in zip(linemen, offsets):
            self.escorts[b] = catch + np.array([dx, dy * side])
        for r, b in list(self.engaged.items()):
            if b in self.escorts:
                del self.engaged[r]
                self.body[r] = self.body[b] = Body.RUNNING
        for b in self.escorts:
            r = self.rusher_of.pop(b, None)
            if r is not None:
                self.blocker_of.pop(r, None)
                self.free_rushers.add(r)
            self.helpers.pop(b, None)
        self.event("Screen: the line releases")

    def _screen_decision(self) -> bool:
        """Throw the screen when it's there; True once the QB has decided."""
        s = self.screen
        if s is None or self.t < self.screen_read:
            return False
        if self._cushion(s) >= -2.0:
            self._decide_throw(s)
        elif self.t > self.screen_read + 0.5:
            self._throw_away()
        return True
