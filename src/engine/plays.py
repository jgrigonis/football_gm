"""Offensive plays as data: a formation, an assignment per slot, the QB's reads.

Coordinates are yards relative to the ball at the snap: x downfield (the
offense's direction, the line of scrimmage at 0), y across the field
(positive to the offense's right). Route points use ``out`` instead of y:
positive is toward the receiver's sideline, so one route works on either side.
Every play can be run mirrored, which flips the formation left for right.
"""

from dataclasses import dataclass, field

from src.engine.formations import FORMATIONS, Formation

# Route tree: points (downfield, out) from the receiver's alignment.
# "sit" routes settle at their last point; the others keep going.
ROUTES = {
    "go": [(3, 0.5), (45, 1.0)],
    "seam": [(3, 0), (45, 0)],
    "slant": [(2.5, 0), (14, -11)],
    "hitch": [(5.5, 0), (4.5, 0.3)],
    "curl": [(11, 0), (9.5, -1.0)],
    "out": [(10, 0), (10.5, 20)],
    "dig": [(12, 0), (12.5, -25)],
    "corner": [(11, 0), (24, 13)],
    "post": [(11, 0), (30, -14)],
    "flat": [(1, 2), (3.5, 8), (5, 12), (7, 13)],
    "stick": [(6, 0), (6, -0.5)],
    "checkdown": [(2, 0.5), (5, 3)],
}
SIT_ROUTES = {"hitch", "curl", "stick", "checkdown"}


@dataclass(frozen=True)
class PassPlay:
    name: str
    formation: str
    routes: dict[str, str]  # slot -> route
    # Read order with the earliest time (seconds after the snap) for each.
    reads: list[tuple[str, float]]
    drop_depth: float = 7.0
    # The RB checks for a blitz before releasing.
    rb_release_time: float = 0.9
    # Receivers who stay in to pass block (the line always does).
    protect: tuple[str, ...] = ()
    tags: tuple[str, ...] = field(default=())

    @property
    def form(self) -> Formation:
        return FORMATIONS[self.formation]


PASS_PLAYS = [
    PassPlay(
        name="Slant-Flat",
        formation="Shotgun Doubles",
        routes={"X": "slant", "H": "flat", "Z": "go", "Y": "stick", "RB": "checkdown"},
        reads=[("X", 0.85), ("H", 1.1), ("Y", 1.5), ("RB", 2.0)],
        drop_depth=6.0,
    ),
    PassPlay(
        name="Smash",
        formation="Shotgun Doubles",
        routes={
            "X": "hitch",
            "H": "corner",
            "Z": "hitch",
            "Y": "corner",
            "RB": "checkdown",
        },
        reads=[("H", 1.7), ("X", 1.0), ("Y", 2.0), ("Z", 1.2), ("RB", 2.4)],
    ),
    PassPlay(
        name="Four Verticals",
        formation="Shotgun Doubles",
        routes={"X": "go", "H": "seam", "Y": "seam", "Z": "go", "RB": "checkdown"},
        reads=[("H", 1.9), ("Y", 2.1), ("X", 2.4), ("Z", 2.4), ("RB", 2.8)],
        drop_depth=7.5,
    ),
    PassPlay(
        name="Curl-Flat",
        formation="Shotgun Doubles",
        routes={"X": "curl", "H": "flat", "Z": "curl", "Y": "flat", "RB": "checkdown"},
        reads=[("X", 1.6), ("H", 1.3), ("Z", 1.9), ("Y", 1.6), ("RB", 2.4)],
    ),
    PassPlay(
        name="Dig-Post",
        formation="Shotgun Doubles",
        routes={"X": "post", "H": "dig", "Z": "out", "Y": "stick", "RB": "checkdown"},
        reads=[("H", 2.0), ("X", 2.3), ("Z", 1.8), ("Y", 1.4), ("RB", 2.6)],
        drop_depth=7.5,
    ),
]
PASS_PLAYS_BY_NAME = {p.name: p for p in PASS_PLAYS}


# ------------------------------------------------------------------- runs

# Run schemes give the blockers their rules (see rungame.py). The aiming
# point is the lateral spot, toward the play side, the back first heads for.
SCHEMES = (
    "inside_zone",
    "outside_zone",
    "power",
    "counter",
    "duo",
    "toss",
    "draw",
    "sneak",
)


@dataclass(frozen=True)
class RunPlay:
    name: str
    formation: str
    scheme: str
    aim: float  # yards toward the play side from the ball
    carrier: str = "RB"
    handoff: float = 0.55  # seconds after the snap
    # Plays are written going right; mirroring sends them left.
    tags: tuple[str, ...] = field(default=())

    @property
    def form(self) -> Formation:
        return FORMATIONS[self.formation]

    def __post_init__(self):
        if self.scheme not in SCHEMES:
            raise ValueError(f"unknown scheme {self.scheme}")


RUN_PLAYS = [
    RunPlay("Inside Zone", "Shotgun Doubles", "inside_zone", aim=1.5),
    RunPlay("Outside Zone", "Singleback Ace", "outside_zone", aim=5.0, handoff=0.6),
    RunPlay("Power", "I-Form", "power", aim=3.0, handoff=0.7),
    RunPlay("Counter", "Pistol", "counter", aim=3.3, handoff=0.8),
    RunPlay("Duo", "Singleback Ace", "duo", aim=0.8, handoff=0.6),
    RunPlay("Toss", "I-Form", "toss", aim=7.0, handoff=0.3),
    RunPlay("Draw", "Shotgun Doubles", "draw", aim=1.0, handoff=0.95),
    RunPlay(
        "QB Sneak",
        "Goal Line",
        "sneak",
        aim=0.5,
        carrier="QB",
        handoff=0.0,
        tags=("short",),
    ),
]
RUN_PLAYS_BY_NAME = {p.name: p for p in RUN_PLAYS}
