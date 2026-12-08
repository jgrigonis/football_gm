"""Pre-snap motion: who moves before the snap, where to, and whether it's legal.

Two kinds of motion:

- A *set* motion finishes before the snap. A shift moves two or more men at
  once; an across motion sends one man across the formation to set on the
  other side. Everyone is then set for a full second, so the defense gets a
  look at the new formation (and the offense at how the defense reacted).
- A *snap* motion is still moving when the ball is snapped: a jet across
  the formation, an orbit looping behind the QB, or a short motion of a few
  steps in toward the ball. Only one man can be moving at the snap.

A call can carry one of each: a shift or across motion, then a snap motion.
Motions are generated from a formation's spots, so they work for every
formation (and mirror with it). Coordinates as in ``formations``: x
downfield (the line at 0), y across, positive to the offense's right.

NFL rules the catalogue keeps (each checked by ``plan``):

- Only a man off the line may be in motion at the snap, and he can't be
  moving toward the line (his velocity at the snap has no downfield part).
- After a shift, all eleven are set for a full second before the snap or
  before a snap motion starts.
- Nobody on the line moves, and movers end off the line, so the men on the
  line stay the same.
"""

from dataclasses import dataclass
from enum import StrEnum

from src.engine.formations import ELIGIBLE

OFF_LINE = -1.1  # x at or behind this: off the line of scrimmage
SET_TIME = 1.0  # seconds everyone holds still after a shift
SIDELINE = 26.6  # yards from the middle of the field to each sideline
ROOM = 0.9  # yards a mover must end clear of everyone else
MOTION_PACE = 8.0  # yards a second a man covers in a set motion
SNAP_PACE = 8.5  # yards a second at full speed, for timing a snap motion
WIDE = 3.0  # how far from the ball (y) a man must start for across, jet, orbit


class MotionKind(StrEnum):
    SHIFT = "shift"  # two or more men move and set
    ACROSS = "across"  # one man motions across and sets
    JET = "jet"  # flat across at speed, passing the QB at the snap
    ORBIT = "orbit"  # loops back around behind the QB
    SHORT = "short"  # a few steps in toward the ball

    @property
    def at_snap(self) -> bool:
        return self in SNAP_KINDS


SET_KINDS = (MotionKind.SHIFT, MotionKind.ACROSS)
SNAP_KINDS = (MotionKind.JET, MotionKind.ORBIT, MotionKind.SHORT)

# A snap motion's man at the snap: share of his top speed.
SNAP_SPEED = {MotionKind.JET: 0.75, MotionKind.ORBIT: 0.5, MotionKind.SHORT: 0.3}


class IllegalMotion(ValueError):
    """A motion the rules don't allow (or that doesn't fit the formation)."""


Spots = dict[str, tuple[float, float]]


@dataclass(frozen=True)
class Motion:
    name: str
    kind: MotionKind
    # Where each mover ends up: set for a set motion, at the snap for a
    # snap motion.
    moves: dict[str, tuple[float, float]]
    # Snap motions: the mover's direction at the snap (a unit vector) and
    # his speed then, as a share of his top speed.
    heading: tuple[float, float] = (0.0, 0.0)
    speed: float = 0.0

    @property
    def at_snap(self) -> bool:
        return self.kind.at_snap

    @property
    def movers(self) -> tuple[str, ...]:
        return tuple(self.moves)


def _sign(y: float) -> float:
    return 1.0 if y >= 0 else -1.0


def _movable(spots: Spots) -> list[str]:
    """Eligibles off the line: the men who may move before the snap."""
    return [s for s in ELIGIBLE if s in spots and spots[s][0] <= OFF_LINE]


def _qb_x(spots: Spots) -> float:
    return spots["QB"][0] if "QB" in spots else -5.0


def set_motions(spots: Spots) -> dict[str, Motion]:
    """The set motions this alignment allows, by name."""
    out: dict[str, Motion] = {}
    movable = _movable(spots)
    wide = [s for s in movable if abs(spots[s][1]) >= WIDE and spots[s][0] > -2.5]
    for slot in wide:
        x, y = spots[slot]
        m = Motion(f"{slot} across", MotionKind.ACROSS, {slot: (x, -y)})
        if _fits(spots, m):
            out[m.name] = m
    # Shifts: the slot receiver to the other side to make trips, with the
    # back flipping to keep his side of the QB away from the trips.
    backs = [s for s in ("RB", "FB") if s in movable and spots[s][0] <= -2.5]
    for slot in wide:
        x, y = spots[slot]
        if abs(y) < 6:
            continue
        for back in backs:
            bx, by = spots[back]
            if abs(by) < 0.5:
                continue  # behind the QB already: nowhere to flip to
            moves = {slot: (x, -_sign(y) * 8.0), back: (bx, -by)}
            m = Motion(f"Trips shift ({slot})", MotionKind.SHIFT, moves)
            if _fits(spots, m):
                out[m.name] = m
    # A tight end in tight flexes out to a wing and the back offsets to him.
    for te in ("Y", "Y2"):
        if te not in movable or abs(spots[te][1]) > 6:
            continue
        x, y = spots[te]
        moves = {te: (x - 0.8, y + _sign(y) * 1.5)}
        for back in backs:
            bx, by = spots[back]
            moves[back] = (bx, _sign(y) * max(abs(by), 1.4))
            break
        if len(moves) == 2:
            m = Motion(f"{te} wing shift", MotionKind.SHIFT, moves)
            if _fits(spots, m):
                out[m.name] = m
    return out


# Routes a man can run out of jet or orbit motion: on to the flat or up the
# far sideline. In-breaking and vertical routes from where he lined up don't
# go with it (he'd have to come back across, or run up the middle).
MOTION_ROUTES = {"flat", "arrow", "wheel", "quick_out", "out", "checkdown"}


def snap_motions(
    spots: Spots, routes: dict[str, str] | None = None
) -> dict[str, Motion]:
    """The snap motions this alignment allows, by name. With a pass play's
    routes, jet and orbit only for a man whose route goes with them."""
    out: dict[str, Motion] = {}
    qx = _qb_x(spots)
    for slot in _movable(spots):
        x, y = spots[slot]
        if abs(y) < WIDE or x <= -2.5:
            continue  # backs and tight ends in tight don't jet or orbit here
        tight_end = slot in ("Y", "Y2")
        s = _sign(y)
        jet = Motion(
            f"Jet {slot}",
            MotionKind.JET,
            # Passing the QB at the snap: a yard in front of a shotgun QB,
            # just behind one under center.
            {slot: (qx + 1.0 if qx < -3 else qx - 1.3, s * 1.0)},
            heading=(0.0, -s),
            speed=SNAP_SPEED[MotionKind.JET],
        )
        orbit = Motion(
            f"Orbit {slot}",
            MotionKind.ORBIT,
            # Looping behind the QB, still coming across.
            {slot: (qx - 2.0, s * 2.0)},
            heading=(-0.3, -s * 0.954),
            speed=SNAP_SPEED[MotionKind.ORBIT],
        )
        short = Motion(
            f"Short {slot}",
            MotionKind.SHORT,
            {slot: (x, y - s * 1.2)},
            heading=(0.0, -s),
            speed=SNAP_SPEED[MotionKind.SHORT],
        )
        fits = routes is None or routes.get(slot) in MOTION_ROUTES | {"stalk", None}
        across = not tight_end and fits
        for m in (jet, orbit, short) if across else (short,):
            if _fits(spots, m):
                out[m.name] = m
    return out


def _fits(spots: Spots, m: Motion) -> bool:
    try:
        _check(spots, m)
    except IllegalMotion:
        return False
    return True


def _check(spots: Spots, m: Motion) -> Spots:
    """The spots after ``m``, or IllegalMotion if it breaks a rule."""
    if not m.moves:
        raise IllegalMotion(f"{m.name}: nobody moves")
    if m.kind == MotionKind.SHIFT and len(m.moves) < 2:
        raise IllegalMotion(f"{m.name}: a shift moves two or more men")
    if m.kind != MotionKind.SHIFT and len(m.moves) != 1:
        raise IllegalMotion(f"{m.name}: one man in motion")
    after = dict(spots)
    for slot, (x, y) in m.moves.items():
        if slot not in spots:
            raise IllegalMotion(f"{m.name}: {slot} isn't on the field")
        if slot not in ELIGIBLE:
            raise IllegalMotion(f"{m.name}: {slot} can't go in motion")
        if spots[slot][0] > OFF_LINE:
            raise IllegalMotion(f"{m.name}: {slot} is on the line")
        if x > OFF_LINE:
            raise IllegalMotion(f"{m.name}: {slot} would end on the line")
        if abs(y) > SIDELINE - 1.0:
            raise IllegalMotion(f"{m.name}: {slot} would end out of bounds")
        after[slot] = (x, y)
    if m.at_snap:
        hx, hy = m.heading
        if hx > 0:
            raise IllegalMotion(f"{m.name}: moving toward the line at the snap")
        if abs((hx * hx + hy * hy) ** 0.5 - 1.0) > 0.01 or not 0 < m.speed <= 1:
            raise IllegalMotion(f"{m.name}: bad heading or speed")
    for slot in m.moves:
        x, y = after[slot]
        for other, (ox, oy) in after.items():
            if other != slot and ((x - ox) ** 2 + (y - oy) ** 2) ** 0.5 < ROOM:
                raise IllegalMotion(f"{m.name}: {slot} ends on top of {other}")
    return after


@dataclass(frozen=True)
class MotionPlan:
    """A call's motion, worked out against its formation."""

    before: Spots  # as the offense lines up
    after_set: Spots  # after the set motion, everyone set
    at_snap: Spots  # where the 11 are when the ball is snapped
    set_motion: Motion | None = None
    snap_motion: Motion | None = None

    @property
    def snap_mover(self) -> str | None:
        return self.snap_motion.movers[0] if self.snap_motion else None

    def snap_velocity(self, top_speed: float) -> tuple[float, float]:
        """The snap mover's velocity at the snap, in yards a second."""
        m = self.snap_motion
        if m is None:
            return (0.0, 0.0)
        return (m.heading[0] * m.speed * top_speed, m.heading[1] * m.speed * top_speed)

    @property
    def any(self) -> bool:
        return self.set_motion is not None or self.snap_motion is not None

    @property
    def set_seconds(self) -> float:
        """How long the set motion takes, the one-second set included: the
        time it runs off the play clock (0 without one)."""
        if self.set_motion is None:
            return 0.0
        far = max(
            ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
            for s in self.set_motion.movers
            for (ax, ay), (bx, by) in [(self.before[s], self.after_set[s])]
        )
        return min(max(far / MOTION_PACE, 1.0), 3.0) + SET_TIME

    @property
    def snap_seconds(self) -> float:
        """How long the man in motion has been moving at the snap."""
        m = self.snap_motion
        if m is None:
            return 0.0
        s = m.movers[0]
        (ax, ay), (bx, by) = self.after_set[s], self.at_snap[s]
        far = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
        return min(max(far / (m.speed * SNAP_PACE), 0.4), 2.5)


NO_MOTION = ""


def plan(
    spots: Spots,
    set_name: str = "",
    snap_name: str = "",
    routes: dict[str, str] | None = None,
) -> MotionPlan:
    """Work out a call's motion. Raises IllegalMotion for one the formation
    doesn't offer (the snap motion is looked up after the set motion)."""
    set_m = snap_m = None
    after = dict(spots)
    if set_name:
        set_m = set_motions(spots).get(set_name)
        if set_m is None:
            raise IllegalMotion(f"no set motion {set_name!r} from here")
        after = _check(spots, set_m)
    at_snap = dict(after)
    if snap_name:
        snap_m = snap_motions(after, routes).get(snap_name)
        if snap_m is None:
            raise IllegalMotion(f"no snap motion {snap_name!r} from here")
        at_snap = _check(after, snap_m)
    return MotionPlan(spots, after, at_snap, set_m, snap_m)


def legal_motions(play) -> tuple[list[str], list[str]]:
    """The set and snap motions a play can be called with (snap motions as
    if there were no set motion first)."""
    spots = play.form.spots
    routes = getattr(play, "routes", None)
    return list(set_motions(spots)), list(snap_motions(spots, routes))


def legal_call(play, set_name: str, snap_name: str) -> tuple[str, str]:
    """The motions a call for ``play`` really gets: each one it can't run
    is dropped (the snap motion first, when only the pair doesn't fit)."""
    sets, _ = legal_motions(play)
    set_name = set_name if set_name in sets else ""
    routes = getattr(play, "routes", None)
    try:
        plan(play.form.spots, set_name, snap_name, routes=routes)
    except IllegalMotion:
        snap_name = ""
    return set_name, snap_name
