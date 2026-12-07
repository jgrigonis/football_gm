"""Line games: two rushers cross so the blockers have to trade men.

A mixin for the play engine. A defensive call with a stunt names two
rushers (``set_defense`` picks them): the penetrator crashes into the gap
of the man beside him, and the looper sells his own rush for a beat, then
wraps around behind the penetrator into the gap he left.

Against the pass the two blockers across from them have to see it and
pass the men off. At the snap their Awareness, against the rushers' Pass
Rush, decides how it goes:

- Clean: they trade men. The looper took the long way round, so he's late,
  and the rush gets home slower than a straight one.
- Late: the blocker who should take the looper follows the penetrator
  first, so the looper meets him with a head start on the block.
- Bust: both blockers go with the penetrator and the looper comes free.

Against the run the crash is a gamble: a penetrator slanting toward the
play gets across his blocker's face (a loss is likely); one slanting away
is easy to wash down, and the looper is out of his gap while he loops.
"""

import math
from dataclasses import dataclass

import numpy as np

from src.engine.formations import OL
from src.engine.players import Skill

LOOP_HOLD = 0.25  # seconds the looper sells his rush before he loops
LOOP_MAX = 1.2  # seconds after that he gives up on the loop and just rushes
CRASH_FOR = 0.8  # seconds the penetrator runs his crash if nobody meets him
# Chances, for an average pair of blockers against an average pair of
# rushers, that the pass-off goes late or busts; they scale with the square
# of (100 - Awareness) like the other blown assignments.
STUNT_LATE = 0.25
STUNT_BUST = 0.10
LATE_UNTIL = 0.9  # seconds a late blocker follows the penetrator
LATE_START = 0.6  # the looper's head start on the block when it's late
# The penetrator hits his new blocker at an angle, half a man to the side.
CRASH_START = 0.2
# The penetrator's start on a run block he meets mid-crash: slanting toward
# the play he gets across the blocker's face; slanting away, he's easy to
# wash down.
RUN_SLANT_WITH = 0.0
RUN_SLANT_AWAY = -0.3


@dataclass
class Stunt:
    pen: int
    loop: int
    crash: np.ndarray  # where the penetrator is going
    jab: np.ndarray  # the looper's first step
    wrap: np.ndarray  # the looper's turn upfield, in the penetrator's gap
    toward: float  # which way the penetrator crashes (+1 or -1 in y)
    result: str = ""  # clean / late / bust on a pass; "" when not rolled
    crashed: bool = False
    looped: bool = False


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def pass_off_chances(awareness: float, rush: float) -> tuple[float, float]:
    """(late, bust) for blockers of this Awareness and rushers of this
    Pass Rush, both averaged over the pair."""
    f = (max(0.0, 100.0 - awareness) / 40.0) ** 2
    f *= min(max(1.0 + (rush - 60.0) / 50.0, 0.5), 1.8)
    return min(STUNT_LATE * f, 0.5), min(STUNT_BUST * f, 0.35)


class Stunts:
    # Defaults for sims that never set a stunt up (kicks).
    stunt: Stunt | None = None
    meter_start: dict[int, float] = {}

    def _setup_stunt(self, protect: bool) -> None:
        """Roles for the line game; on a pass (``protect``) also how the
        blockers handle it. Call after protection is assigned."""
        self.stunt: Stunt | None = None
        self.stunt_wait: dict[int, tuple[str, float]] = {}  # blocker -> job, until
        self.meter_start: dict[int, float] = {}
        pair = self.setup.stunt
        if not pair or not self.blunders:  # no line games on a kneel or spike
            return
        pen, loop = self.index[pair[0]], self.index[pair[1]]
        p0, l0 = self.pos[pen].copy(), self.pos[loop].copy()
        toward = 1.0 if l0[1] > p0[1] else -1.0
        # The penetrator crashes into the near shoulder of the lineman across
        # from the looper.
        line = [self.index[s] for s in OL if s in self.index]
        across = min(line, key=lambda b: abs(self.pos[b][1] - l0[1]))
        self.stunt = st = Stunt(
            pen,
            loop,
            crash=np.array([-0.9, self.pos[across][1] - toward * 0.3]),
            jab=np.array([l0[0] - 1.0, l0[1]]),
            # Tight behind the penetrator, just inside the gap he left.
            wrap=np.array([-0.4, p0[1] + toward * 0.6]),
            toward=toward,
        )
        names = f"{self.slots[pen]} and {self.slots[loop]}"
        self.event(f"{names} run a {self.call.stunt} stunt")
        if not protect:
            return
        b_pen, b_loop = self.blocker_of.get(pen), self.blocker_of.get(loop)
        if b_pen is None or b_loop is None or b_pen == b_loop:
            return  # one of them is already free: nothing to trade
        aw = (
            self.skill(b_pen, Skill.AWARENESS) + self.skill(b_loop, Skill.AWARENESS)
        ) / 2
        rush = (
            self.skill(pen, Skill.PASS_RUSH) + self.skill(loop, Skill.PASS_RUSH)
        ) / 2
        late, bust = pass_off_chances(aw, rush)
        u = self.rng.random()
        blockers = f"{self.slots[b_pen]} and {self.slots[b_loop]}"
        # Whatever happens, the looper's blocker meets the penetrator.
        self.blocker_of[pen] = b_loop
        self.rusher_of[b_loop] = pen
        self.meter_start[pen] = CRASH_START
        if u < bust:
            st.result = "bust"
            del self.blocker_of[loop]
            del self.rusher_of[b_pen]
            self.helpers[b_pen] = pen
            self.free_rushers.add(loop)
            self.event(f"{blockers} both take {self.slots[pen]}: the stunt busts")
            return
        self.blocker_of[loop] = b_pen
        self.rusher_of[b_pen] = loop
        if u < bust + late:
            st.result = "late"
            self.stunt_wait[b_pen] = ("chase", LATE_UNTIL)
            self.meter_start[loop] = LATE_START
            self.event(f"{self.slots[b_pen]} is late passing off the stunt")
        else:
            st.result = "clean"
            self.stunt_wait[b_pen] = ("set", LOOP_HOLD + LOOP_MAX)
            self.event(f"{blockers} pass off the stunt")

    def _stunt_spot(self, i: int) -> tuple[np.ndarray, float] | None:
        """Where a stunting rusher is going while he runs the game, or None
        once he's done with it (then he rushes as usual)."""
        st = self.stunt
        if st is None or i in self.engaged:
            return None
        if i == st.pen:
            if st.crashed or self.t >= CRASH_FOR or _dist(self.pos[i], st.crash) < 0.5:
                st.crashed = True
                return None
            return st.crash, 1.0
        if i == st.loop:
            if st.looped:
                return None
            if self.t < LOOP_HOLD:
                return st.jab, 0.7
            if _dist(self.pos[i], st.wrap) < 0.9 or self.t > LOOP_HOLD + LOOP_MAX:
                st.looped = True
                return None
            return st.wrap, 1.0
        return None

    def _stunt_blocker(self, b: int) -> tuple[np.ndarray, float] | None:
        """A blocker reacting to the stunt: sitting in his gap waiting for
        the looper, or (late) following the penetrator first."""
        job = self.stunt_wait.get(b)
        if job is None:
            return None
        st = self.stunt
        if job[0] == "set":
            # Sit on the looper's path from the gap to the QB and let him
            # come; chasing him only opens the gap.
            if self.t >= job[1]:
                return None
            x = self.history[0][b][0] - 1.4
            qb = self.pos[self.qb]
            w = st.wrap
            k = (w[0] - x) / max(w[0] - qb[0], 1.0)
            return np.array([x, w[1] + (qb[1] - w[1]) * k]), 0.7
        if self.t >= job[1]:
            return None
        x0 = self.history[0][b][0]
        pen = self.pos[st.pen]
        return np.array([min(pen[0] - 0.8, x0 - 1.2), pen[1]]), 0.9

    def _run_slant_start(self, j: int) -> float:
        """The penetrator's start on a run block he meets mid-crash."""
        st = self.stunt
        if st is None or j != st.pen or st.crashed:
            return 0.0
        return RUN_SLANT_WITH if st.toward == self.side else RUN_SLANT_AWAY
