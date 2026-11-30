"""Plays as data: a formation, an assignment per slot, and the QB's reads.

Coordinates are yards relative to the ball at the snap: x downfield (the
offense's direction, the line of scrimmage at 0), y across the field
(positive to the offense's right). Route points use ``out`` instead of y:
positive is toward the receiver's sideline, so one route works on either side.
"""

from dataclasses import dataclass, field

# Shotgun Doubles, 11 personnel: two receivers each side, TE on the right.
SHOTGUN_DOUBLES = {
    "QB": (-5.0, 0.0),
    "RB": (-5.0, -1.4),
    "LT": (-1.0, -2.7),
    "LG": (-1.0, -1.35),
    "C": (-0.7, 0.0),
    "RG": (-1.0, 1.35),
    "RT": (-1.0, 2.7),
    "Y": (-1.2, 4.3),
    "X": (-1.0, -21.0),
    "H": (-1.2, -12.0),
    "Z": (-1.0, 20.0),
}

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
    formation: dict[str, tuple[float, float]]
    routes: dict[str, str]  # slot -> route
    # Read order with the earliest time (seconds after the snap) for each.
    reads: list[tuple[str, float]]
    drop_depth: float = 7.0
    # The RB checks for a blitz before releasing.
    rb_release_time: float = 0.9
    tags: tuple[str, ...] = field(default=())


PASS_PLAYS = [
    PassPlay(
        name="Slant-Flat",
        formation=SHOTGUN_DOUBLES,
        routes={"X": "slant", "H": "flat", "Z": "go", "Y": "stick", "RB": "checkdown"},
        reads=[("X", 0.85), ("H", 1.1), ("Y", 1.5), ("RB", 2.0)],
        drop_depth=6.0,
    ),
    PassPlay(
        name="Smash",
        formation=SHOTGUN_DOUBLES,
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
        formation=SHOTGUN_DOUBLES,
        routes={"X": "go", "H": "seam", "Y": "seam", "Z": "go", "RB": "checkdown"},
        reads=[("H", 1.9), ("Y", 2.1), ("X", 2.4), ("Z", 2.4), ("RB", 2.8)],
        drop_depth=7.5,
    ),
    PassPlay(
        name="Curl-Flat",
        formation=SHOTGUN_DOUBLES,
        routes={"X": "curl", "H": "flat", "Z": "curl", "Y": "flat", "RB": "checkdown"},
        reads=[("X", 1.6), ("H", 1.3), ("Z", 1.9), ("Y", 1.6), ("RB", 2.4)],
    ),
    PassPlay(
        name="Dig-Post",
        formation=SHOTGUN_DOUBLES,
        routes={"X": "post", "H": "dig", "Z": "out", "Y": "stick", "RB": "checkdown"},
        reads=[("H", 2.0), ("X", 2.3), ("Z", 1.8), ("Y", 1.4), ("RB", 2.6)],
        drop_depth=7.5,
    ),
]
PASS_PLAYS_BY_NAME = {p.name: p for p in PASS_PLAYS}


# --------------------------------------------------------------- defense

# Nickel (4-2-5) alignment against Doubles.
NICKEL = {
    "DE_L": (1.0, -4.0),
    "DT_L": (1.0, -1.0),
    "DT_R": (1.0, 1.4),
    "DE_R": (1.0, 4.6),
    "LB_L": (5.0, -2.5),
    "LB_R": (5.0, 2.5),
    "CB_L": (7.0, -21.0),
    "CB_R": (7.0, 20.0),
    "NB": (6.0, -12.0),
    "SS": (11.0, 8.0),
    "FS": (13.0, -6.0),
}
RUSHERS = ["DE_L", "DT_L", "DT_R", "DE_R"]


@dataclass(frozen=True)
class Zone:
    landmark: tuple[float, float]
    width: float  # half-width in yards: how far it matches receivers
    deep: bool = False


@dataclass(frozen=True)
class Coverage:
    name: str
    man: dict[str, str]  # defender slot -> receiver slot
    zones: dict[str, Zone]
    # Where defenders line up before the snap, if not the base alignment.
    shift: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def is_man(self) -> bool:
        return bool(self.man)


COVERAGES = [
    Coverage(
        name="Cover 1",
        man={"CB_L": "X", "CB_R": "Z", "NB": "H", "SS": "Y", "LB_L": "RB"},
        zones={
            "FS": Zone((16, 0), 22, deep=True),
            "LB_R": Zone((8, 0), 6),  # robber / hole
        },
        shift={"FS": (14, 0), "SS": (7, 5.5), "CB_L": (5, -21), "CB_R": (5, 20)},
    ),
    Coverage(
        name="Cover 2",
        man={},
        zones={
            "CB_L": Zone((5, -19), 7),
            "CB_R": Zone((5, 18), 7),
            "NB": Zone((9, -11), 6),
            "LB_L": Zone((10, -4), 5),
            "LB_R": Zone((10, 5), 6),
            "FS": Zone((18, -12), 12, deep=True),
            "SS": Zone((18, 12), 12, deep=True),
        },
        shift={"FS": (13, -11), "SS": (13, 11), "CB_L": (5, -20), "CB_R": (5, 19)},
    ),
    Coverage(
        name="Cover 3",
        man={},
        zones={
            "CB_L": Zone((17, -18), 9, deep=True),
            "CB_R": Zone((17, 17), 9, deep=True),
            "FS": Zone((19, 0), 10, deep=True),
            "NB": Zone((7, -14), 6),
            "SS": Zone((7, 13), 6),
            "LB_L": Zone((9, -5), 5),
            "LB_R": Zone((9, 4), 5),
        },
        shift={"FS": (14, 0), "SS": (7, 9), "CB_L": (8, -20), "CB_R": (8, 19)},
    ),
]
COVERAGES_BY_NAME = {c.name: c for c in COVERAGES}
